import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp

import torch

from context.export import atomic_save, file_sha


def fit_identity(args, graph_digest, fixed_rates, selection_identity):
    from dataclasses import asdict
    from context.methods import normalize_geometry, resolve_method_config, resolve_method_spec, resolve_product_geometry

    locations = {"resume", "checkpoint_interval", "output_directory", "experiment_id", "graph_file", "concept_map",
                 "relationship_file_path", "hierarchy_file_path", "concept_id_file", "edges", "nodes", "init_embedding",
                 "extra_relationships", "synonyms_file", "list_methods"}
    spec, _ = resolve_method_spec(args.training_method)
    cfg = resolve_method_config(args)
    geom_norm = normalize_geometry(args.geometry)
    settings = {name: value for name, value in vars(args).items() if name not in locations}
    settings["geometry"] = geom_norm
    settings["parent_method"] = spec.name
    settings["method_family"] = spec.family
    settings["resolved_method_params"] = asdict(cfg)
    if geom_norm == "product":
        slices, geoms, curvs, weights = resolve_product_geometry(args)
        settings["resolved_product_geometry"] = {
            "block_slices": [list(s) for s in slices],
            "block_geoms": geoms,
            "block_curvatures": curvs,
            "block_weights": weights,
        }
    if settings["root_node_label"] is not None:
        settings["root_node_label"] = str(settings["root_node_label"])
    implementation = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        implementation.update(path.name.encode())
        implementation.update(path.read_bytes())
    payload = {"settings": settings, "graph_sha256": graph_digest, "fixed_rates": fixed_rates,
               "selection": selection_identity, "source_sha256": implementation.hexdigest(),
               "torch": str(torch.__version__), "threads": args.threads or torch.get_num_threads()}
    is_direct_contrastive = spec.name == "contrastive" and cfg.pairs == "direct"
    if not is_direct_contrastive:
        import numpy
        import scipy
        payload["numpy"] = numpy.__version__
        payload["scipy"] = scipy.__version__
    if spec.name == "walks":
        from importlib.metadata import version, PackageNotFoundError
        try:
            payload["gensim"] = version("gensim")
        except PackageNotFoundError as error:
            raise ImportError("Install the walks extra with uv sync --extra walks") from error
    try:
        serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Non-serializable or non-finite fit identity settings: {error}") from error
    return hashlib.sha256(serialized.encode()).hexdigest()


def matching_stage(destination, identity):
    candidates = []
    for stage in destination.glob(".context-fit-*"):
        ident_path = stage / "identity"
        if not ident_path.is_file():
            continue
        try:
            saved_ident = ident_path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        if saved_ident == identity:
            for name in ("training.json", "progress.pt", "walk.model"):
                record = stage / name
                if record.is_file():
                    candidates.append((record.stat().st_mtime_ns, stage))
                    break
    return max(candidates)[1] if candidates else None


def new_stage(destination, identity):
    stage = Path(mkdtemp(prefix=".context-fit-", dir=destination))
    (stage / "identity").write_text(identity)
    return stage


def save_progress(stage, model, optimizer, order, negatives, scheduler, stopper, state):
    payload = {"identity": (stage / "identity").read_text(), "model": {
        key: getattr(value, "tensor", value).detach() for key, value in model.state_dict().items()},
        "optimizer": optimizer.state_dict(), "order": order.get_state(), "negatives": negatives.bit_generator.state,
        "scheduler": scheduler.state_dict(), "stopper": vars(stopper), "state": state}
    atomic_save(payload, stage / "progress.pt")


def recover(stage, model, optimizer, order, negatives, scheduler, stopper):
    try:
        saved = torch.load(stage / "progress.pt", map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Corrupt recovery checkpoint {stage / 'progress.pt'}: {error}") from error
    required = ("identity", "model", "optimizer", "scheduler", "stopper", "order", "negatives", "state")
    if not isinstance(saved, dict) or any(k not in saved for k in required):
        raise ValueError("Corrupt recovery checkpoint payload")
    try:
        expected_identity = (stage / "identity").read_text()
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"Missing or unreadable recovery identity in {stage}: {error}") from error
    if saved["identity"] != expected_identity:
        raise ValueError("Recovery checkpoint belongs to another run")
    try:
        model.load_state_dict(saved["model"])
        if not all(torch.isfinite(getattr(p, "tensor", p)).all() for p in model.parameters()):
            raise ValueError("Non-finite model parameters in recovery checkpoint")
        optimizer.load_state_dict(saved["optimizer"])
        for grp in optimizer.param_groups:
            lr_g = grp.get("lr")
            if (
                isinstance(lr_g, bool)
                or not isinstance(lr_g, (int, float))
                or not math.isfinite(float(lr_g))
                or float(lr_g) <= 0.0
            ):
                raise ValueError(f"Invalid optimizer learning rate {lr_g!r} in recovery checkpoint")
        sched_state = saved["scheduler"]
        if not isinstance(sched_state, dict):
            raise TypeError("scheduler state must be a dict")
        allowed_sched = {
            "factor", "patience", "threshold", "threshold_mode", "cooldown",
            "cooldown_counter", "min_lrs", "eps", "mode", "mode_worse",
            "best", "num_bad_epochs", "last_epoch", "_last_lr", "verbose",
        }
        unknown_sched = set(sched_state.keys()) - allowed_sched
        if unknown_sched:
            raise TypeError(f"Unexpected scheduler state keys: {sorted(unknown_sched)!r}")
        if "verbose" in sched_state and not isinstance(sched_state["verbose"], bool):
            raise TypeError("scheduler state 'verbose' must be a bool")
        for k in ("patience", "num_bad_epochs", "cooldown_counter"):
            if k not in sched_state or type(sched_state[k]) is not int or sched_state[k] < 0:
                raise TypeError(f"scheduler state missing non-negative integer {k!r}")
        for k in ("cooldown", "last_epoch"):
            if k in sched_state and (type(sched_state[k]) is not int or sched_state[k] < 0):
                raise TypeError(f"scheduler state {k!r} must be a non-negative integer")
        if (
            "best" not in sched_state or isinstance(sched_state["best"], bool)
            or not isinstance(sched_state["best"], (int, float)) or math.isnan(float(sched_state["best"]))
        ):
            raise TypeError("scheduler state missing valid numeric 'best'")
        if "mode_worse" in sched_state and (
            isinstance(sched_state["mode_worse"], bool)
            or not isinstance(sched_state["mode_worse"], (int, float))
            or math.isnan(float(sched_state["mode_worse"]))
        ):
            raise TypeError("scheduler state 'mode_worse' must be non-NaN numeric")
        if (
            "factor" not in sched_state or isinstance(sched_state["factor"], bool)
            or not isinstance(sched_state["factor"], (int, float))
            or not math.isfinite(float(sched_state["factor"])) or not (0.0 < float(sched_state["factor"]) < 1.0)
        ):
            raise TypeError("scheduler state 'factor' must be finite and in (0, 1)")
        for k in ("threshold", "eps"):
            if k in sched_state and (
                isinstance(sched_state[k], bool) or not isinstance(sched_state[k], (int, float))
                or not math.isfinite(float(sched_state[k])) or float(sched_state[k]) < 0.0
            ):
                raise TypeError(f"scheduler state {k!r} must be finite and non-negative")
        if "min_lrs" in sched_state:
            ml = sched_state["min_lrs"]
            if (
                not isinstance(ml, list)
                or len(ml) != len(optimizer.param_groups)
                or not all(
                    not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0
                    for v in ml
                )
            ):
                raise TypeError("scheduler state 'min_lrs' must match optimizer param_groups with finite non-negative numbers")
        if "_last_lr" in sched_state:
            ll = sched_state["_last_lr"]
            if not isinstance(ll, list) or not all(
                not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0
                for v in ll
            ):
                raise TypeError("scheduler state '_last_lr' must be a list of finite positive numbers")
        if "mode" in sched_state and sched_state["mode"] not in ("min", "max"):
            raise TypeError("scheduler state 'mode' must be 'min' or 'max'")
        if "threshold_mode" in sched_state and sched_state["threshold_mode"] not in ("rel", "abs"):
            raise TypeError("scheduler state 'threshold_mode' must be 'rel' or 'abs'")
        scheduler.load_state_dict({k: sched_state[k] for k in sched_state if k in allowed_sched})
        stopper_state = saved["stopper"]
        if not isinstance(stopper_state, dict):
            raise TypeError("stopper state must be a dict")
        for k in ("patience", "counter"):
            if k not in stopper_state or type(stopper_state[k]) is not int or stopper_state[k] < 0:
                raise TypeError(f"stopper field {k!r} must be a non-negative int")
        if (
            "tolerance" not in stopper_state or isinstance(stopper_state["tolerance"], bool)
            or not isinstance(stopper_state["tolerance"], (int, float))
            or not math.isfinite(float(stopper_state["tolerance"])) or float(stopper_state["tolerance"]) < 0.0
        ):
            raise TypeError("stopper field 'tolerance' must be finite and non-negative")
        if (
            "best_loss" not in stopper_state or isinstance(stopper_state["best_loss"], bool)
            or not isinstance(stopper_state["best_loss"], (int, float))
            or math.isnan(float(stopper_state["best_loss"]))
        ):
            raise TypeError("stopper field 'best_loss' must be non-NaN numeric")
        vars(stopper).update({k: stopper_state[k] for k in ("patience", "best_loss", "counter", "tolerance")})
        order.set_state(saved["order"])
        negatives.bit_generator.state = saved["negatives"]
    except Exception as error:
        raise ValueError(f"Corrupt recovery checkpoint state in {stage / 'progress.pt'}: {error}") from error
    required_state = ("burn_completed", "losses", "rates", "records", "kept", "best_validation", "best_epoch", "done")
    st = saved["state"]
    if not isinstance(st, dict) or any(k not in st for k in required_state):
        raise ValueError("Corrupt recovery checkpoint state")
    models_root = (stage / "models").resolve()

    def _safe_kept_entry(item) -> bool:
        if not (
            isinstance(item, (list, tuple)) and len(item) == 3
            and not isinstance(item[0], bool) and isinstance(item[0], (int, float)) and math.isfinite(float(item[0]))
            and type(item[1]) is int and item[1] >= 1
            and isinstance(item[2], str) and item[2]
            and item[2] not in (".", "..")
            and "/" not in item[2] and "\\" not in item[2] and "\x00" not in item[2]
            and Path(item[2]).name == item[2]
        ):
            return False
        try:
            resolved = (models_root / item[2]).resolve()
            return resolved.is_relative_to(models_root) and resolved.is_file()
        except (OSError, RuntimeError):
            return False

    if (
        type(st["burn_completed"]) is not int or st["burn_completed"] < 0
        or type(st["done"]) is not bool
        or not isinstance(st["losses"], list)
        or not all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) for x in st["losses"])
        or not isinstance(st["rates"], list)
        or len(st["rates"]) != len(st["losses"])
        or not all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0 for x in st["rates"])
        or not isinstance(st["records"], list)
        or not all(
            isinstance(r, dict)
            and "epoch" in r and (r["epoch"] is None or (type(r["epoch"]) is int and 1 <= r["epoch"] <= max(1, len(st["losses"]))))
            and "loss" in r and not isinstance(r["loss"], bool) and isinstance(r["loss"], (int, float)) and math.isfinite(float(r["loss"]))
            for r in st["records"]
        )
        or not isinstance(st["kept"], list)
        or not all(_safe_kept_entry(item) for item in st["kept"])
        or (
            isinstance(st["best_validation"], bool)
            or not isinstance(st["best_validation"], (int, float))
            or not math.isfinite(float(st["best_validation"]))
        )
        or (st["best_epoch"] is not None and (type(st["best_epoch"]) is not int or not (1 <= st["best_epoch"] <= len(st["losses"]))))
        or (st["done"] and (not st["losses"] or (not st["kept"] and st["best_epoch"] is None)))
    ):
        raise ValueError("Corrupt recovery checkpoint state")
    return st


def publish_file(source, destination):
    temporary = destination.with_name("." + destination.name + ".pending")
    temporary.unlink(missing_ok=True)
    try:
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def completed_records(destination, identity):
    summary = destination / "training.json"
    if not summary.is_file():
        return None
    try:
        record = json.loads(summary.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"Corrupt training summary {summary}: {error}") from error
    if not isinstance(record, dict):
        raise ValueError(f"Malformed training summary {summary}: expected JSON object")
    if record.get("fit_identity") != identity:
        return None
    outputs = record.get("output_sha256")
    if not isinstance(outputs, dict) or not outputs or not isinstance(record.get("evaluation_records"), list):
        raise ValueError(f"Malformed training summary {summary}: missing output_sha256 or evaluation_records")
    if "embedding.pt" not in outputs or "embedding.json" not in outputs:
        raise ValueError(f"Malformed training summary {summary}: missing required embedding artifacts in output_sha256")
    dest_root = destination.resolve()
    for name, expected in outputs.items():
        if not isinstance(name, str) or not name or "\x00" in name or not isinstance(expected, str):
            raise ValueError(f"Malformed output_sha256 entry in {summary}: {name!r}")
        if Path(name).is_absolute():
            raise ValueError(f"Invalid artifact path outside output directory: {name!r}")
        target = (destination / name).resolve()
        if target == dest_root or not target.is_relative_to(dest_root):
            raise ValueError(f"Invalid artifact path outside output directory: {name!r}")
        if not target.is_file() or file_sha(target) != expected:
            raise ValueError(f"Completed artifact has changed: {name}")
    return record["evaluation_records"]
