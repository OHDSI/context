from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Integral
import os
from pathlib import Path
import re
import tempfile

from filelock import FileLock
import numpy as np
import polars as pl
import torch

_LABEL_BREAK_RE = re.compile(r"[\t\r\n\v\f\x1c-\x1e\x85\u2028\u2029]")

from context.eval import _check_points, collision_rate, effective_rank, to_linear_features
from context.methods import normalize_geometry
from context.model import SUPPORTED_GEOMETRIES, _ScaledL2Norm, _mul_by_log_scale_safe, _mul_by_pos_float_safe, create_embedding, lorentz_logmap0, poincare_logmap0, validate_product_spec

_COORDINATE_MODELS = {
    "euclidean": "euclidean",
    "hyperbolic": "poincare_ball",
    "lorentz": "lorentz_hyperboloid",
    "product": "product_manifold",
}


def metadata(model):
    info = {
        "geometry": model.geometry,
        "curvature": None if model.curvature is None else model.curvature.item(),
        "distance_scale": getattr(model, "distance_scale", 1.0),
        "embedding_dim": model.embedding_dim,
        "root_index": model.root_concept_index,
        "has_radius_column": bool(getattr(model, "has_radius_column", False)),
    }
    if model.geometry == "product":
        info["block_slices"] = [list(s) for s in model.block_slices]
        info["block_geoms"] = list(model.block_geoms)
        info["block_curvatures"] = [float(c) for c in model.block_curvatures]
        info["block_weights"] = [float(w) for w in model.block_weights]
    return info


def save_checkpoint(path, model, args, epoch, losses):
    if (
        isinstance(epoch, (bool, np.bool_, np.datetime64, np.timedelta64))
        or str(getattr(epoch, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(epoch, (int, np.integer))
        or int(epoch) < 0
    ):
        raise ValueError(f"Checkpoint epoch must be a non-negative integer, got {epoch!r}")
    epoch = int(epoch)
    if isinstance(losses, (str, bytes, bytearray, memoryview, Mapping)) or not hasattr(losses, "__iter__"):
        raise ValueError(f"Checkpoint losses must be an iterable of finite floats, got {type(losses).__name__}")
    if hasattr(losses, "ndim") and losses.ndim != 1:
        raise ValueError(f"Checkpoint losses must be a 1-D sequence of finite floats, got {losses.ndim}-D {type(losses).__name__}")
    try:
        losses_seq = list(losses)
    except TypeError as error:
        raise ValueError(f"Checkpoint losses must be an iterable of finite floats, got {type(losses).__name__}") from error
    clean_losses = []
    for item in losses_seq[:epoch]:
        for _ in range(8):
            if hasattr(item, "ndim"):
                if item.ndim != 0:
                    raise ValueError(f"Checkpoint loss entries must be scalar floats, got {item!r}")
                dt_s = str(getattr(item, "dtype", "")).lower()
                if "bool" in dt_s or "complex" in dt_s or "datetime" in dt_s or "timedelta" in dt_s:
                    raise ValueError(f"Checkpoint loss entries must be numeric, got {item!r}")
                item = item.item()
            else:
                break
        if hasattr(item, "ndim") or isinstance(item, (bool, np.bool_, complex, np.complexfloating, np.datetime64, np.timedelta64, str, bytes, bytearray, memoryview)):
            raise ValueError(f"Checkpoint loss entries must be numeric, got {item!r}")
        try:
            lv = float(item)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Checkpoint loss entries must be finite floats, got {item!r}") from error
        if not math.isfinite(lv):
            raise ValueError(f"Checkpoint loss entries must be finite floats, got {item!r}")
        clean_losses.append(lv)
    state = {k: getattr(v, "tensor", v).detach().cpu() for k, v in model.state_dict().items()}
    atomic_save({"state_dict": state, "args": {k: str(v) if isinstance(v, Path) else v
                                               for k, v in vars(args).items()},
                "epoch": epoch, "losses": torch.tensor(clean_losses, dtype=torch.float64),
                **metadata(model)}, path)


def load_model(path, device="cpu"):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Model checkpoint is not a regular file: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict) or "weight" not in checkpoint["state_dict"]:
            raise ValueError(f"Malformed model checkpoint {path}")
        weight = checkpoint["state_dict"]["weight"]
        with torch.random.fork_rng(devices=[]):
            model = create_embedding(
                len(weight), checkpoint["embedding_dim"], checkpoint["geometry"],
                checkpoint["curvature"], checkpoint["root_index"], checkpoint.get("distance_scale", 1.0),
                block_slices=[tuple(s) for s in checkpoint["block_slices"]] if "block_slices" in checkpoint else None,
                block_geoms=checkpoint.get("block_geoms"),
                block_curvatures=checkpoint.get("block_curvatures"),
                block_weights=checkpoint.get("block_weights"),
                has_radius_column=bool(checkpoint.get("has_radius_column", False)),
                dtype=weight.dtype,
            )
        model.load_state_dict(checkpoint["state_dict"])
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Corrupt or invalid model checkpoint {path}: {error}") from error
    return model.to(device=device).eval()


def _strict_json_equal(a, b) -> bool:
    """Recursive JSON equality requiring exact primitive types (bool != int != float) and typed dict keys."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if len(a) != len(b):
            return False
        a_typed = {(type(k), k): v for k, v in a.items()}
        b_typed = {(type(k), k): v for k, v in b.items()}
        return a_typed.keys() == b_typed.keys() and all(_strict_json_equal(a_typed[k], b_typed[k]) for k in a_typed)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _unwrap_1d_concept_ids(concept_ids):
    if isinstance(concept_ids, (str, bytes, bytearray, memoryview, Mapping)):
        raise ValueError(f"concept_ids must be a 1-D sequence of concept IDs, not {type(concept_ids).__name__}")
    if isinstance(concept_ids, torch.Tensor):
        if concept_ids.ndim != 1:
            raise ValueError(f"concept_ids must be 1-D, got {concept_ids.ndim}-D Tensor")
        return concept_ids.detach().cpu().tolist()
    if isinstance(concept_ids, np.ndarray):
        if concept_ids.ndim != 1:
            raise ValueError(f"concept_ids must be 1-D, got {concept_ids.ndim}-D ndarray")
        if concept_ids.dtype.kind in ("M", "m"):
            return [concept_ids[i] for i in range(len(concept_ids))]
        if concept_ids.dtype.kind != "O":
            return concept_ids.tolist()
        items = [concept_ids[i] for i in range(len(concept_ids))]
    else:
        try:
            items = list(concept_ids)
        except TypeError as error:
            raise ValueError(f"concept_ids must be an iterable, got {type(concept_ids).__name__}") from error
    out = []
    for x in items:
        for _ in range(8):
            if isinstance(x, torch.Tensor):
                if x.ndim != 0:
                    raise ValueError(f"concept_ids elements must be scalars, got {x.ndim}-D element")
                x = x.item()
            elif isinstance(x, np.ndarray):
                if x.ndim != 0:
                    raise ValueError(f"concept_ids elements must be scalars, got {x.ndim}-D element")
                x = x[()] if x.dtype.kind in ("M", "m") else x.item()
            else:
                break
        if isinstance(x, (torch.Tensor, np.ndarray)):
            raise ValueError("concept_ids elements must be scalars")
        out.append(x)
    return out


def concept_labels(concept_ids, concept_map):
    ids_list = _unwrap_1d_concept_ids(concept_ids)
    if concept_map is None:
        return list(ids_list)
    map_path = Path(concept_map)
    if not map_path.is_file():
        raise ValueError(f"concept_map is not a regular file: {concept_map}")
    wanted = [str(i) for i in ids_list]
    try:
        table = pl.scan_csv(concept_map, separator="\t", quote_char=None, infer_schema_length=0)
        cols = set(table.collect_schema().names())
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"Could not read concept_map {concept_map}: {error}") from error
    if "concept_name" not in cols or "concept_id" not in cols:
        return wanted
    try:
        names = table.select("concept_id", "concept_name").filter(pl.col("concept_id").is_in(wanted)).collect()
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"Could not read concept_map {concept_map}: {error}") from error
    lookup = {}
    for cid, cname in names.iter_rows():
        if cname:
            lookup[cid] = cname
        elif cid not in lookup:
            lookup[cid] = cname
    return [lookup.get(w) or w for w in wanted]


def file_sha(path):
    p = Path(path)
    if p.exists() and not p.is_file():
        raise ValueError(f"Expected a regular file for checksum, got {path}")
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_save(payload, path):
    path = Path(path)
    if path.is_symlink() or path.is_dir():
        raise ValueError(f"Refusing to overwrite symlink or directory: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = None
    try:
        temporary = Path(tmp_name)
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            torch.save(payload, stream)
        temporary.replace(path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        (temporary or Path(tmp_name)).unlink(missing_ok=True)
        raise


def _atomic_write_text(path, content):
    path = Path(path)
    if path.is_symlink() or path.is_dir():
        raise ValueError(f"Refusing to overwrite symlink or directory: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = None
    try:
        temporary = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            fd = -1
            stream.write(content)
        temporary.replace(path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        (temporary or Path(tmp_name)).unlink(missing_ok=True)
        raise


def _validate_export(ids, values, info):
    if not isinstance(info, dict):
        raise ValueError("Malformed embedding metadata: expected dict")
    for req_k in ("geometry", "effective_curvature_magnitude", "nodes", "dimensions"):
        if req_k not in info:
            raise ValueError(f"Malformed embedding metadata: missing {req_k!r}")
    geom = info["geometry"]
    if not isinstance(values, torch.Tensor) or geom not in SUPPORTED_GEOMETRIES or values.ndim != 2 or not values.is_floating_point():
        raise ValueError("Invalid embedding geometry or coordinates")
    if isinstance(ids, torch.Tensor):
        if ids.ndim != 1 or ids.dtype != torch.int64 or len(ids.unique()) != len(ids):
            raise ValueError("Expected unique integer concept IDs")
    elif not isinstance(ids, list) or not all(isinstance(label, str) for label in ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique string labels")
    if (
        type(info["nodes"]) is not int or type(info["dimensions"]) is not int
        or tuple(values.shape) != (len(ids), info["dimensions"]) or info["nodes"] != len(ids)
    ):
        raise ValueError("Embedding dimensions and concept IDs disagree")
    curvature = info["effective_curvature_magnitude"]
    expects_curvature = geom in ("hyperbolic", "lorentz")
    if (curvature is not None) != expects_curvature:
        raise ValueError("Curvature and embedding geometry disagree")
    if expects_curvature:
        if isinstance(curvature, (bool, np.bool_, np.datetime64, np.timedelta64)) or not isinstance(curvature, (int, float, np.integer, np.floating)):
            raise ValueError("Curvature magnitude must be finite and positive")
        try:
            curv_f = float(curvature)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Curvature magnitude must be finite and positive") from error
        if not math.isfinite(curv_f) or curv_f <= 0:
            raise ValueError("Curvature magnitude must be finite and positive")
    if "distance_scale" in info:
        ds = info["distance_scale"]
        if isinstance(ds, (bool, np.bool_, np.datetime64, np.timedelta64)) or not isinstance(ds, (int, float, np.integer, np.floating)):
            raise ValueError("distance_scale must be finite and positive")
        try:
            ds_f = float(ds)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("distance_scale must be finite and positive") from error
        if not math.isfinite(ds_f) or ds_f <= 0:
            raise ValueError("distance_scale must be finite and positive")
    for key in ("root_index", "graph_root_index"):
        row = info.get(key)
        if row is not None and (isinstance(row, (bool, np.bool_)) or not isinstance(row, int) or not 0 <= row < len(ids)):
            raise ValueError("Root row outside the embedding table")
    has_radius = info.get("representation_format") == "disk_center_plus_radius"
    if info.get("root_index") is not None:
        root_row = values[info["root_index"], :-1] if has_radius else values[info["root_index"]]
        if torch.count_nonzero(root_row):
            raise ValueError("The anchored root moved")
    prod_validated = None
    if geom == "product":
        coord_width = values.shape[1] - (1 if has_radius else 0)
        prod_validated = validate_product_spec(
            info.get("block_slices"), info.get("block_geoms"),
            info.get("block_curvatures"), info.get("block_weights"), coord_width,
        )
    for block in values.split(32768):
        _check_points(block.double(), curvature, geometry=geom, has_radius_column=has_radius)
        if geom == "product" and prod_validated is not None:
            blk_coords = block[:, :-1] if has_radius else block
            for (s, e), bg_n, bc in zip(prod_validated[0], prod_validated[1], prod_validated[2]):
                if bg_n in ("hyperbolic", "lorentz"):
                    _check_points(blk_coords[:, s:e].double(), float(bc), geometry=bg_n)


def load_embedding(path, *, geometry=None, curvature=None):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Embedding payload is not a regular file: {path}")
    sidecar = path.with_suffix(".json")
    expected = None
    if sidecar.exists() or sidecar.is_symlink():
        if not sidecar.is_file():
            raise ValueError(f"Invalid embedding metadata sidecar (not a regular file): {sidecar}")
        try:
            expected = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid embedding metadata sidecar: {error}") from error
        if not isinstance(expected, dict) or "payload_sha256" not in expected:
            raise ValueError("Invalid embedding metadata sidecar")
    with path.open("rb") as stream:
        if expected is not None:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected.pop("payload_sha256"):
                raise ValueError("Embedding checksum mismatch")
            stream.seek(0)
        try:
            result = torch.load(stream, weights_only=True, map_location="cpu")
        except Exception as error:
            raise ValueError(f"Corrupt embedding payload {path}: {error}") from error
    if not isinstance(result, dict) or "concept_ids" not in result or "embeddings" not in result:
        raise ValueError("Malformed embedding payload: expected dict with concept_ids and embeddings")
    info = result.get("metadata")
    req_geom = normalize_geometry(geometry) if geometry is not None else None
    if info is None and expected is None and "format_version" not in result:
        if req_geom not in ("euclidean", "hyperbolic", "lorentz") or (req_geom in ("hyperbolic", "lorentz")) != (curvature is not None):
            raise ValueError("Declare geometry and effective curvature for an unlabelled legacy embedding")
        ids, points = result["concept_ids"], result["embeddings"]
        if not isinstance(points, torch.Tensor) or points.ndim != 2:
            raise ValueError("Invalid legacy embedding coordinates")
        if isinstance(ids, torch.Tensor):
            if ids.ndim == 0:
                raise ValueError("Invalid legacy concept_ids tensor")
            if ids.ndim == 2 and ids.shape[1] == 1:
                result["concept_ids"] = ids[:, 0]
                ids = result["concept_ids"]
        elif not isinstance(ids, list):
            raise ValueError("Invalid legacy concept_ids")
        info = {"geometry": req_geom, "effective_curvature_magnitude": curvature,
                "nodes": len(ids), "dimensions": points.shape[1], "provenance": "caller-supplied geometry"}
        result["metadata"] = info
    elif info is None:
        fmt_ver = result.get("format_version")
        if expected is not None or type(fmt_ver) is not int or fmt_ver != 1:
            raise ValueError("Unknown embedding format")
        for req_k in ("geometry", "curvature", "embedding_dim", "epoch"):
            if req_k not in result:
                raise ValueError(f"Malformed legacy v1 embedding: missing {req_k!r}")
        ids_v1 = result["concept_ids"]
        if isinstance(ids_v1, torch.Tensor):
            if ids_v1.ndim != 1:
                raise ValueError("Invalid concept_ids tensor")
        elif not isinstance(ids_v1, list):
            raise ValueError("Invalid concept_ids in legacy v1 embedding")
        info = {"geometry": result["geometry"], "effective_curvature_magnitude": result["curvature"],
                "root_index": result.get("root_index"), "graph_root_index": result.get("graph_root_index"),
                "distance_scale": result.get("distance_scale", 1.0),
                "dimensions": result["embedding_dim"], "nodes": len(ids_v1),
                "selected_epoch": result["epoch"]}
        for bkey in ("block_slices", "block_geoms", "block_curvatures", "block_weights"):
            if bkey in result:
                info[bkey] = result[bkey]
        if result.get("has_radius_column"):
            info["representation_format"] = "disk_center_plus_radius"
        result["metadata"] = info
    elif not isinstance(info, dict) or not _strict_json_equal(info, expected):
        raise ValueError("Missing or mismatched embedding metadata sidecar")
    for req_k in ("geometry", "effective_curvature_magnitude", "nodes", "dimensions"):
        if req_k not in info:
            raise ValueError(f"Malformed embedding metadata: missing {req_k!r}")
    if req_geom is not None and info["geometry"] != req_geom:
        raise ValueError("Embedding geometry differs from the requested geometry")
    if curvature is not None:
        if isinstance(curvature, (bool, np.bool_, np.datetime64, np.timedelta64)) or not isinstance(curvature, (int, float, np.integer, np.floating)):
            raise ValueError("Requested curvature must be finite and positive")
        try:
            req_f64 = float(curvature)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Requested curvature must be finite and positive") from error
        if not math.isfinite(req_f64) or req_f64 <= 0:
            raise ValueError("Requested curvature must be finite and positive")
        saved_c = info["effective_curvature_magnitude"]
        if (
            saved_c is None or isinstance(saved_c, (bool, np.bool_, np.datetime64, np.timedelta64))
            or not isinstance(saved_c, (int, float, np.integer, np.floating))
        ):
            raise ValueError("Embedding curvature differs from the requested curvature")
        try:
            saved_f64 = float(saved_c)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Embedding curvature differs from the requested curvature") from error
        if not math.isfinite(saved_f64) or saved_f64 <= 0:
            raise ValueError("Embedding curvature differs from the requested curvature")
        req_f32 = torch.tensor(req_f64, dtype=torch.float32).item()
        matches = (
            math.isclose(saved_f64, req_f64, rel_tol=1e-6, abs_tol=0.0)
            or (req_f32 > 0 and math.isclose(saved_f64, req_f32, rel_tol=1e-6, abs_tol=0.0))
        )
        if not matches and isinstance(result["embeddings"], torch.Tensor) and result["embeddings"].dtype in (torch.float16, torch.bfloat16):
            lp = result["embeddings"].dtype
            req_lp64 = torch.tensor(req_f64, dtype=lp).item()
            req_lp32 = torch.tensor(req_f32, dtype=lp).item()
            matches = (
                (req_lp64 > 0 and math.isclose(saved_f64, req_lp64, rel_tol=1e-6, abs_tol=0.0))
                or (req_lp32 > 0 and math.isclose(saved_f64, req_lp32, rel_tol=1e-6, abs_tol=0.0))
            )
        if not matches:
            raise ValueError("Embedding curvature differs from the requested curvature")
    _validate_export(result["concept_ids"], result["embeddings"], info)
    return result


def export_embedding(folder, model, concept_ids, labels, epoch, *, graph_root_index=None, provenance=None, write_tsv=True):
    folder = Path(folder)
    if provenance is not None:
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be a dict")
        if "payload_sha256" in provenance:
            raise ValueError("provenance cannot override reserved key 'payload_sha256'")
    concept_ids = _unwrap_1d_concept_ids(concept_ids)
    if isinstance(labels, (str, bytes, bytearray, memoryview, Mapping)) or not hasattr(labels, "__iter__"):
        raise ValueError(f"labels must be a 1-D sequence of display labels, not {type(labels).__name__}")
    if hasattr(labels, "ndim") and labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got {labels.ndim}-D {type(labels).__name__}")
    try:
        labels = list(labels)
    except TypeError as error:
        raise ValueError(f"labels must be an iterable of display labels, got {type(labels).__name__}") from error
    values = model.coordinates().detach().cpu().contiguous()
    info = metadata(model)
    root = model.root_concept_index
    model_has_radius = bool(getattr(model, "has_radius_column", False))
    prov_fmt = (provenance or {}).get("representation_format")
    if model_has_radius and prov_fmt is not None and prov_fmt != "disk_center_plus_radius":
        raise ValueError(f"Disk model with has_radius_column=True conflicts with representation_format={prov_fmt!r}")
    has_radius = model_has_radius or prov_fmt == "disk_center_plus_radius"
    if root is not None:
        root_row = values[root, :-1] if has_radius else values[root]
        if torch.count_nonzero(root_row):
            raise ValueError("The anchored root moved")
    if all(isinstance(i, Integral) and not isinstance(i, (bool, np.bool_, np.timedelta64, np.datetime64)) for i in concept_ids):
        if any(not (-(1 << 63) <= int(i) <= (1 << 63) - 1) for i in concept_ids):
            raise ValueError("Integer concept IDs must fit in signed 64-bit range")
        ids = torch.tensor([int(i) for i in concept_ids], dtype=torch.long)
    elif all(isinstance(i, str) for i in concept_ids):
        ids = list(concept_ids)
    else:
        raise ValueError("Concept labels must be integer IDs or a list of string labels")
    if len(labels) != len(ids):
        raise ValueError("Expected a display label for each concept")
    graph_root_index = root if graph_root_index is None else graph_root_index
    manifest = {
        **(provenance or {}),
        "schema": "ohdsi-context-embedding/1",
        "geometry": model.geometry,
        "coordinate_model": _COORDINATE_MODELS[model.geometry],
        "effective_curvature_magnitude": info["curvature"],
        "distance_scale": info["distance_scale"],
        "dimensions": info["embedding_dim"],
        "nodes": len(ids),
        "dtype": str(values.dtype),
        "selected_epoch": epoch,
        "graph_root_index": graph_root_index,
        "root_index": root,
    }
    if has_radius:
        manifest["representation_format"] = "disk_center_plus_radius"
        info["has_radius_column"] = True
    if model.geometry == "product":
        manifest["block_slices"] = info["block_slices"]
        manifest["block_geoms"] = info["block_geoms"]
        manifest["block_curvatures"] = info["block_curvatures"]
        manifest["block_weights"] = info["block_weights"]
    if model.geometry == "hyperbolic" and info["curvature"] is not None:
        pts_ball = values[:, :-1] if manifest.get("representation_format") == "disk_center_plus_radius" else values
        scaled_r = _mul_by_pos_float_safe(_ScaledL2Norm.apply(pts_ball.double()), math.sqrt(float(info["curvature"])))
        manifest["max_scaled_radius"] = round(float(scaled_r.max().item()), 6) if len(scaled_r) else 0.0
        manifest["boundary_saturated_gt_0_99_frac"] = round(float((scaled_r > 0.99).double().mean().item()), 6) if len(scaled_r) else 0.0
    # Downstream representation health diagnostics (scale-invariant across extreme float64 scales)
    if len(values) >= 2:
        vals_d = values.double()
        if model.geometry == "euclidean":
            if has_radius and vals_d.shape[1] >= 2:
                c_d, r_d = vals_d[:, :-1], vals_d[:, -1:]
                c_max = float(c_d.abs().max().item()) if c_d.numel() else 0.0
                r_max = float(r_d.abs().max().item()) if r_d.numel() else 0.0
                log_ds = math.log(float(info["distance_scale"]))
                log_peaks = []
                if c_max > 0.0 and math.isfinite(c_max):
                    log_peaks.append(math.log(c_max) + log_ds)
                if r_max > 0.0 and math.isfinite(r_max):
                    log_peaks.append(math.log(r_max))
                if log_peaks:
                    lp = max(log_peaks)
                    lin = torch.cat([
                        _mul_by_log_scale_safe(c_d, log_ds - lp),
                        _mul_by_log_scale_safe(r_d, -lp),
                    ], dim=-1)
                else:
                    lin = vals_d
            else:
                lin = vals_d
        elif model.geometry == "product":
            c_d = vals_d[:, :-1] if has_radius else vals_d
            r_d = vals_d[:, -1:] if has_radius else None
            raw_parts = []
            part_logs = []
            log_peaks = []
            for (s_b, e_b), bg_n, bc_f, bw_f in zip(
                info["block_slices"], info["block_geoms"], info["block_curvatures"], info["block_weights"]
            ):
                blk = c_d[:, s_b:e_b]
                if bg_n == "hyperbolic":
                    part = poincare_logmap0(blk, curvature=float(bc_f))
                elif bg_n == "lorentz":
                    part = lorentz_logmap0(blk, curvature=float(bc_f))
                else:
                    part = blk
                lw = 0.5 * math.log(float(bw_f))
                raw_parts.append(part)
                part_logs.append(lw)
                p_max = float(part.abs().max().item()) if part.numel() else 0.0
                if p_max > 0.0 and math.isfinite(p_max):
                    log_peaks.append(math.log(p_max) + lw)
            if r_d is not None:
                r_max = float(r_d.abs().max().item()) if r_d.numel() else 0.0
                if r_max > 0.0 and math.isfinite(r_max):
                    log_peaks.append(math.log(r_max))
            if log_peaks:
                lp = max(log_peaks)
                scaled_parts = [_mul_by_log_scale_safe(p, lw - lp) for p, lw in zip(raw_parts, part_logs)]
                if r_d is not None:
                    scaled_parts.append(_mul_by_log_scale_safe(r_d, -lp))
                lin = torch.cat(scaled_parts, dim=-1)
            else:
                lin = torch.cat(raw_parts + ([r_d] if r_d is not None else []), dim=-1)
        else:
            lin = to_linear_features(vals_d, model.geometry, info["curvature"], manifest)
        erank, erank_ratio = effective_rank(lin)
        manifest["effective_rank"] = round(erank, 3)
        manifest["effective_rank_ratio"] = round(erank_ratio, 4)
        v_norm = values.detach().cpu().double().clone()
        if has_radius and v_norm.shape[1] >= 2:
            rad_col = v_norm[:, -1:]
            r_max = float(rad_col.abs().max().item()) if rad_col.numel() else 0.0
            if math.isfinite(r_max) and r_max > 0.0:
                rad_col.div_(r_max)
            c_view = v_norm[:, :-1]
        else:
            c_view = v_norm
        if model.geometry == "product":
            for s_b, e_b in info["block_slices"]:
                blk = c_view[:, s_b:e_b]
                b_max = float(blk.abs().max().item()) if blk.numel() else 0.0
                if math.isfinite(b_max) and b_max > 0.0:
                    blk.div_(b_max)
        else:
            c_max = float(c_view.abs().max().item()) if c_view.numel() else 0.0
            if math.isfinite(c_max) and c_max > 0.0:
                c_view.div_(c_max)
        manifest["exact_collision_frac"] = round(collision_rate(v_norm), 5)
    try:
        manifest = json.loads(json.dumps(manifest, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Embedding metadata is not JSON-serializable: {error}") from error
    _validate_export(ids, values, manifest)
    output = folder / "embedding.pt"
    payload = {"format_version": 1, **info, "graph_root_index": graph_root_index, "epoch": epoch,
               "concept_ids": ids, "embeddings": values, "metadata": manifest}
    lock_path = folder / ".embedding.lock"
    if lock_path.is_symlink() or (lock_path.exists() and not lock_path.is_file()):
        raise ValueError(f"Refusing to use non-regular file as lockfile: {lock_path}")
    with FileLock(lock_path):
        targets = [output, output.with_suffix(".json")]
        if write_tsv:
            targets.extend([folder / "vec.tsv", folder / "labels.tsv"])
        for tgt in targets:
            if tgt.is_symlink() or tgt.is_dir():
                raise ValueError(f"Refusing to overwrite symlink or directory: {tgt}")
        fd_pt, tmp_pt_name = tempfile.mkstemp(prefix=".embedding.pt.", suffix=".tmp", dir=folder)
        tmp_pt = None
        try:
            tmp_pt = Path(tmp_pt_name)
            with os.fdopen(fd_pt, "wb") as stream:
                fd_pt = -1
                torch.save(payload, stream)
            checksum = file_sha(tmp_pt)
            sidecar_json = json.dumps({**manifest, "payload_sha256": checksum}, indent=2, allow_nan=False) + "\n"
            tmp_pt.replace(output)
            tmp_pt = None
            _atomic_write_text(output.with_suffix(".json"), sidecar_json)
        except BaseException:
            if fd_pt >= 0:
                os.close(fd_pt)
            if tmp_pt is not None:
                tmp_pt.unlink(missing_ok=True)
            raise
        if write_tsv:
            vec_path = folder / "vec.tsv"
            fd_v, tmp_v = tempfile.mkstemp(prefix=f".{vec_path.name}.", suffix=".tmp", dir=folder)
            tmp_vec = None
            try:
                tmp_vec = Path(tmp_v)
                vec_np = values.float().numpy() if values.dtype == torch.bfloat16 else values.numpy()
                with os.fdopen(fd_v, "wb") as stream:
                    fd_v = -1
                    pl.DataFrame(vec_np, orient="row").write_csv(stream, separator="\t", include_header=False)
                tmp_vec.replace(vec_path)
            except BaseException:
                if fd_v >= 0:
                    os.close(fd_v)
                (tmp_vec or Path(tmp_v)).unlink(missing_ok=True)
                raise
            clean_labels = [_LABEL_BREAK_RE.sub(" ", str(lbl)) for lbl in labels]
            lbl_path = folder / "labels.tsv"
            _atomic_write_text(lbl_path, "".join(lbl + "\n" for lbl in clean_labels))
    return checksum
