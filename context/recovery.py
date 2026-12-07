import hashlib
import json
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
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def matching_stage(destination, identity):
    candidates = []
    for stage in destination.glob(".context-fit-*"):
        if (stage / "identity").is_file() and (stage / "identity").read_text() == identity:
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
    if saved["identity"] != (stage / "identity").read_text():
        raise ValueError("Recovery checkpoint belongs to another run")
    try:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if not isinstance(saved["scheduler"], dict):
            raise TypeError("scheduler state must be a dict")
        scheduler.load_state_dict(saved["scheduler"])
        if not isinstance(saved["stopper"], dict):
            raise TypeError("stopper state must be a dict")
        vars(stopper).update(saved["stopper"])
        order.set_state(saved["order"])
        negatives.bit_generator.state = saved["negatives"]
    except Exception as error:
        raise ValueError(f"Corrupt recovery checkpoint state in {stage / 'progress.pt'}: {error}") from error
    required_state = ("burn_completed", "losses", "rates", "records", "kept", "best_validation", "best_epoch", "done")
    if not isinstance(saved["state"], dict) or any(k not in saved["state"] for k in required_state):
        raise ValueError("Corrupt recovery checkpoint state")
    return saved["state"]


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
    if not isinstance(record.get("output_sha256"), dict) or not isinstance(record.get("evaluation_records"), list):
        raise ValueError(f"Malformed training summary {summary}: missing output_sha256 or evaluation_records")
    for name, expected in record["output_sha256"].items():
        if not (destination / name).is_file() or file_sha(destination / name) != expected:
            raise ValueError(f"Completed artifact has changed: {name}")
    return record["evaluation_records"]
