import argparse
from collections.abc import Mapping
from decimal import Decimal
import json
import lzma
import math
from pathlib import Path
import shutil
import tempfile
import zipfile
import zlib

from filelock import FileLock
import numpy as np
import torch

from context.dataset import GraphEdges
from context.export import export_embedding, file_sha, load_embedding
from context.graph import Graph
from context.model import create_embedding


def _companion_file(source: Path, filename: str) -> Path:
    direct = source.parent / filename
    if direct.is_file():
        return direct
    try:
        resolved = source.resolve().parent / filename
    except (OSError, RuntimeError):
        return direct
    return resolved if resolved.is_file() else direct


def _unwrap_id(value):
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        value = value.item()
    elif isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer) and not isinstance(value, np.timedelta64):
        return int(value)
    if isinstance(value, np.str_):
        return str(value)
    if isinstance(value, np.bytes_):
        return bytes(value)
    return value


def _is_nan_value(value) -> bool:
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, Decimal):
        return value.is_nan()
    return False


def _degree_groups(source, graph_file, ids, metadata):
    if graph_file is None or file_sha(graph_file) != metadata.get("graph_sha256"):
        raise ValueError("Degree matching requires the same graph file that generated the source embedding")
    summary_path = _companion_file(source, "training.json")
    if not summary_path.is_file():
        raise ValueError(f"Degree matching requires a readable training.json alongside {source}")
    try:
        summary = json.loads(summary_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Degree matching requires a readable training.json alongside {source}: {error}") from error
    if not isinstance(summary, dict) or not isinstance(summary.get("settings"), dict):
        raise ValueError(f"Malformed training.json alongside {source}: missing settings object")
    name = summary["settings"].get("graph_id")
    if not isinstance(name, str) or not name:
        raise ValueError(f"Malformed training.json alongside {source}: missing graph_id")
    graph = Graph.load(graph_file)
    try:
        selected_graph = graph.select(name)
    except KeyError as error:
        raise ValueError(f"Graph {graph_file} does not contain graph_id {name!r}") from error
    dataset = GraphEdges(selected_graph, directed=True)
    if dataset.concept_ids != ids:
        raise ValueError("Graph and source embedding have different concept rows")
    edges = dataset.edges_list.numpy()
    if metadata.get("training_scope") == "held_out_edge_selection":
        path = _companion_file(source, "partitions.npz")
        if not path.is_file():
            raise ValueError(f"Invalid or unreadable edge partitions alongside {source}: {path} is not a regular file")
        try:
            if file_sha(path) != metadata.get("split_sha256"):
                raise ValueError("Source edge partition checksum mismatch")
            with np.load(path, allow_pickle=False) as saved:
                if not isinstance(saved, np.lib.npyio.NpzFile) or "train" not in saved:
                    raise ValueError(f"Malformed partitions.npz alongside {source}: missing 'train' array")
                edges = saved["train"]
        except (
            OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile,
            zlib.error, lzma.LZMAError, RuntimeError, NotImplementedError, EOFError,
        ) as error:
            raise ValueError(f"Invalid or unreadable edge partitions alongside {source}: {error}") from error
        if (
            not isinstance(edges, np.ndarray)
            or edges.ndim != 2
            or edges.shape[1] != 2
            or edges.dtype.kind not in ("i", "u")
            or (len(edges) and (int(edges.min()) < 0 or int(edges.max()) >= len(ids)))
        ):
            raise ValueError(f"Malformed 'train' edge array in partitions.npz alongside {source}")
        edges = np.asarray(edges, dtype=np.int64)
    incoming = np.bincount(edges[:, 1], minlength=len(ids))
    outgoing_bin = np.floor(np.log2(1 + np.bincount(edges[:, 0], minlength=len(ids)))).astype(np.int64)
    return incoming * (outgoing_bin.max() + 1) + outgoing_bin


def permute_embedding(source, destination, *, seed=1, matching="none", graph_file=None, observed_ids=None, strata=None, write_tsv=False):
    if (
        isinstance(seed, (bool, np.bool_, np.timedelta64, np.datetime64))
        or str(getattr(seed, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(seed, (int, np.integer))
        or not (0 <= int(seed) < (1 << 63))
    ):
        raise ValueError("Permutation seed must be a non-negative 64-bit integer")
    seed = int(seed)
    source, destination = Path(source), Path(destination)
    source_sha = file_sha(source)
    payload = load_embedding(source)
    meta = payload["metadata"]
    ids = payload["concept_ids"]
    ids = ids.tolist() if isinstance(ids, torch.Tensor) else ids
    if matching not in ("none", "degree"):
        raise ValueError("matching must be none or degree")
    groups = _degree_groups(source, graph_file, ids, meta) if matching == "degree" else np.zeros(len(ids), dtype=np.int64)
    if strata is not None:
        if not isinstance(strata, Mapping):
            raise ValueError("strata must be a mapping from concept ID to stratum label")
        norm_strata = {}
        for k_raw, v_raw in strata.items():
            if isinstance(k_raw, (torch.Tensor, np.ndarray)) and k_raw.ndim != 0:
                raise ValueError(f"strata keys must be scalar concept IDs, got {k_raw.ndim}-D key")
            ku = _unwrap_id(k_raw)
            try:
                norm_strata[(isinstance(ku, bool), ku)] = v_raw
            except TypeError as error:
                raise ValueError(f"strata keys must be hashable, got {type(ku).__name__}") from error
        raw_vals = [norm_strata.get((isinstance(cid, bool), cid), None) for cid in ids]
        codes, lookup = [], {}
        for val in raw_vals:
            if isinstance(val, (torch.Tensor, np.ndarray)) and val.ndim != 0:
                raise ValueError(f"strata values must be scalar hashable labels, got {val.ndim}-D array/tensor")
            val_u = _unwrap_id(val)
            if _is_nan_value(val_u):
                skey = ("nan",)
            else:
                skey = ("val", isinstance(val_u, bool), val_u)
            try:
                code = lookup.get(skey)
            except TypeError as error:
                raise ValueError(f"strata values must be hashable, got {type(val_u).__name__}") from error
            if code is None:
                code = len(lookup)
                lookup[skey] = code
            codes.append(code)
        ext = np.asarray(codes, dtype=np.int64)
        if len(groups):
            span = int(groups.max() - groups.min() + 2)
            groups = ext * span + (groups - groups.min())
    fixed = {row for row in (meta.get("root_index"), meta.get("graph_root_index")) if row is not None}
    if observed_ids is not None:
        if isinstance(observed_ids, (str, bytes, bytearray, memoryview, Mapping)):
            raise ValueError("observed_ids must be a 1-D sequence of concept IDs, not a string, bytes, or mapping")
        obs_ndim = getattr(observed_ids, "ndim", None)
        if obs_ndim is not None and obs_ndim != 1:
            raise ValueError(f"observed_ids must be a 1-D sequence, got {obs_ndim}-D input")
        if isinstance(observed_ids, torch.Tensor):
            raw_obs = observed_ids.detach().cpu().tolist()
        elif isinstance(observed_ids, np.ndarray):
            raw_obs = observed_ids.tolist()
        else:
            try:
                raw_obs = list(observed_ids)
            except TypeError as error:
                raise ValueError(f"observed_ids must be an iterable of concept IDs, got {type(observed_ids).__name__}") from error
        obs_set = set()
        for item in raw_obs:
            if isinstance(item, (torch.Tensor, np.ndarray)) and item.ndim != 0:
                raise ValueError(f"observed_ids elements must be scalars, got {item.ndim}-D element")
            u_item = _unwrap_id(item)
            try:
                obs_set.add((isinstance(u_item, bool), u_item))
            except TypeError as error:
                raise ValueError(f"observed_ids elements must be hashable, got {type(u_item).__name__}") from error
        eligible = np.array(
            [i for i, cid in enumerate(ids) if i not in fixed and (isinstance(cid, bool), cid) in obs_set],
            dtype=np.int64,
        )
    else:
        eligible = np.flatnonzero(~np.isin(np.arange(len(ids)), sorted(fixed)))
    order = eligible[np.argsort(groups[eligible], kind="stable")]
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    permutation = np.arange(len(ids), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for cluster in np.split(order, cuts):
        shuffled = rng.permutation(cluster)
        permutation[shuffled] = np.roll(shuffled, 1)
    points = payload["embeddings"]
    has_radius = meta.get("representation_format") == "disk_center_plus_radius"
    prod_kwargs = {}
    if meta["geometry"] == "product" and meta.get("block_slices"):
        prod_kwargs = dict(
            block_slices=[tuple(s) for s in meta["block_slices"]],
            block_geoms=meta.get("block_geoms"),
            block_curvatures=meta.get("block_curvatures"),
            block_weights=meta.get("block_weights"),
        )
    with torch.random.fork_rng(devices=[]):
        model = create_embedding(
            len(ids), points.shape[1], meta["geometry"], meta["effective_curvature_magnitude"],
            meta.get("root_index"), meta.get("distance_scale", 1.),
            has_radius_column=has_radius, dtype=points.dtype, **prod_kwargs,
        )
    different = 0
    with torch.no_grad():
        for start in range(0, len(ids), 32768):
            block = slice(start, start + 32768)
            shuffled = points[torch.from_numpy(permutation[block])]
            different += int(torch.any(points[block] != shuffled, dim=1).sum())
            model.coordinates()[block].copy_(shuffled)
    labels = ids
    labels_path = _companion_file(source, "labels.tsv")
    if write_tsv and labels_path.is_file():
        try:
            raw_labels = labels_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise ValueError(f"Could not read companion labels.tsv alongside {source}: {error}") from error
        labels = raw_labels.removesuffix("\n").split("\n") if raw_labels else []
    if not destination.name or destination.name in (".", ".."):
        raise ValueError(f"Choose a valid non-empty destination directory name for the permutation: {destination}")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new destination for the permutation: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / ("." + destination.name + ".lock")
    if lock_path.is_symlink() or (lock_path.exists() and not lock_path.is_file()):
        raise ValueError(f"Refusing to use non-regular file as lockfile: {lock_path}")
    with FileLock(lock_path):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Choose a new destination for the permutation: {destination}")
        stage = Path(tempfile.mkdtemp(prefix=".context-permutation-", dir=destination.parent))
        try:
            np.save(stage / "permutation.npy", permutation, allow_pickle=False)
            if file_sha(source) != source_sha:
                raise ValueError("Source embedding changed during permutation")
            info = {"training_method": "permutation_control", "source_method": meta.get("training_method"),
                    "source_sha256": source_sha, "graph_sha256": meta.get("graph_sha256"),
                    "source_training_scope": meta.get("training_scope"), "split_sha256": meta.get("split_sha256"),
                    "matching": matching, "seed": seed, "rows_reassigned": int(np.count_nonzero(permutation != np.arange(len(ids)))),
                    "rows_observed": int(len(eligible)), "rows_with_changed_vector": different,
                    "changed_vector_fraction": round(different / max(len(eligible), 1), 6),
                    "permutation_sha256": file_sha(stage / "permutation.npy")}
            for key in ("representation_format", "box_dim", "box_beta", "box_temp", "cone_aperture", "parent_method", "method_family"):
                if key in meta:
                    info[key] = meta[key]
            export_embedding(stage, model, ids, labels, meta.get("selected_epoch"), graph_root_index=meta.get("graph_root_index"),
                             provenance=info, write_tsv=write_tsv)
            stage.rename(destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return info


def main():
    parser = argparse.ArgumentParser(description="Create a control embedding by shuffling concept-to-vector assignments.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--matching", choices=("none", "degree"), default="none")
    parser.add_argument("--graph-file", type=Path)
    parser.add_argument("--write-tsv", action="store_true")
    print(json.dumps(permute_embedding(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
