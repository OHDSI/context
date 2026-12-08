from collections.abc import Mapping
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from context.args import Args
from context.export import file_sha
from context.model import _is_bool, _is_complex
from context.train import _args_with_defaults, _train, output_folder


def refit(args, learning_rates, selection_identity):
    from context.methods import normalize_geometry, resolve_method_config, resolve_method_spec

    if selection_identity is not None:
        if not isinstance(selection_identity, dict):
            raise ValueError("selection_identity must be a dict or None")
        try:
            json.dumps(selection_identity, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError(f"selection_identity must be finite JSON-serializable: {error}") from error
    settings = replace(_args_with_defaults(args), validation_fraction=0, eval_interval=0, retrieval_direction="observed")
    if normalize_geometry(settings.geometry) == "both":
        raise ValueError("Choose the selected geometry for the full-graph refit")
    if (
        learning_rates is None
        or isinstance(learning_rates, (str, bytes, bytearray, memoryview, Mapping))
        or getattr(learning_rates, "ndim", 1) == 0
        or not hasattr(learning_rates, "__iter__")
    ):
        raise ValueError("learning_rates must be an iterable of positive finite floats")
    rates = []
    for rate in learning_rates:
        if (
            _is_bool(rate) or _is_complex(rate)
            or isinstance(rate, (np.timedelta64, np.datetime64))
            or not isinstance(rate, (int, float, np.integer, np.floating))
        ):
            raise ValueError(f"Expected numeric learning rate, got {rate!r}")
        try:
            rates.append(float(rate))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Expected finite numeric learning rate, got {rate!r}") from error
    spec, _ = resolve_method_spec(settings.training_method)
    cfg = resolve_method_config(settings)
    is_direct_contrastive = spec.name == "contrastive" and cfg.pairs == "direct"
    if not is_direct_contrastive:
        if rates:
            raise ValueError(f"{settings.training_method} refits require an empty sampled learning-rate trace")
    else:
        if not rates or not all(math.isfinite(rate) and 0.0 < rate <= 1e35 for rate in rates):
            raise ValueError("Refit requires a fixed positive learning-rate trace with rates <= 1e35")
        settings = replace(settings, epochs=len(rates))
    _train(settings, rates or None, selection_identity)
    out_summary = output_folder(settings, settings.geometry) / "training.json"
    if not out_summary.is_file():
        raise ValueError(f"Refit summary is not a regular file: {out_summary}")
    return json.loads(out_summary.read_text())


def refit_selected(selection_folder, args):
    from context.methods import normalize_geometry, resolve_method_config, resolve_method_spec

    if normalize_geometry(getattr(args, "geometry", "hyperbolic")) == "both":
        raise ValueError("Choose the selected geometry for the full-graph refit")
    if not isinstance(getattr(args, "output_directory", None), (str, Path)) or not str(args.output_directory).strip():
        raise ValueError("output_directory must be a non-empty path")
    if not isinstance(getattr(args, "experiment_id", None), str) or not args.experiment_id:
        raise ValueError("experiment_id must be a non-empty string")
    req_graph_file = getattr(args, "graph_file", None)
    req_concept_map = getattr(args, "concept_map", None)
    req_device = getattr(args, "device", "cpu")
    req_resume = getattr(args, "resume", False)
    if req_graph_file is not None and (not isinstance(req_graph_file, (str, Path)) or "\x00" in str(req_graph_file)):
        raise ValueError("graph_file must be a path string")
    if req_concept_map is not None and (not isinstance(req_concept_map, (str, Path)) or "\x00" in str(req_concept_map)):
        raise ValueError("concept_map must be a path string")
    if not isinstance(selection_folder, (str, Path)) or not str(selection_folder) or "\x00" in str(selection_folder):
        raise ValueError("selection_folder must be a valid path string")
    selection_folder = Path(selection_folder).resolve()
    selection_path = selection_folder / "training.json"
    if not selection_path.is_file():
        raise ValueError(f"Selection summary is not a regular file: {selection_path}")
    try:
        record = json.loads(selection_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read selection summary {selection_path}: {error}") from error
    if not isinstance(record, dict):
        raise ValueError("Malformed selection training.json: expected a JSON object")
    required = ("training_scope", "settings", "graph_sha256", "selected_epoch", "learning_rates")
    missing = [k for k in required if k not in record]
    if missing:
        raise ValueError(f"Malformed selection training.json: missing keys {', '.join(missing)}")
    if record["training_scope"] != "held_out_edge_selection":
        raise ValueError("Refit requires a validation-selected run")
    if not isinstance(record["settings"], dict):
        raise ValueError("Malformed selection training.json: settings must be an object")
    if not isinstance(record["settings"].get("geometry"), str) or not record["settings"]["geometry"].strip():
        raise ValueError("Malformed selection training.json: settings must specify a string 'geometry'")
    try:
        saved = Args(**record["settings"])
    except TypeError as error:
        raise ValueError(f"Malformed selection settings in {selection_path}: {error}") from error
    for pfield in ("graph_file", "concept_map", "extra_relationships", "synonyms_file", "init_embedding"):
        pval = getattr(saved, pfield, None)
        if pval is not None and (not isinstance(pval, (str, Path)) or "\x00" in str(pval)):
            raise ValueError(f"Malformed selection settings: {pfield} must be a string or None")
    if not isinstance(saved.output_directory, (str, Path)) or not isinstance(saved.experiment_id, str):
        raise ValueError("Malformed selection settings: output_directory and experiment_id must be strings")
    spec, _ = resolve_method_spec(saved.training_method)
    cfg = resolve_method_config(saved)
    selected = replace(saved, output_directory=args.output_directory, experiment_id=args.experiment_id,
                       graph_file=req_graph_file or saved.graph_file, edges=None, nodes=None, device=req_device, resume=req_resume,
                       concept_map=req_concept_map or saved.concept_map, refit_from=None)
    if req_graph_file is None and (not selected.graph_file or not Path(selected.graph_file).is_file()):
        relative = output_folder(saved, saved.geometry).relative_to(Path(saved.output_directory) / saved.experiment_id)
        if relative.parts:
            idx = len(relative.parts) - 1
            if idx >= len(selection_folder.parents):
                raise ValueError("Supply graph_file to locate the graph used for selection")
            local_base = selection_folder.parents[idx]
        else:
            local_base = selection_folder
        candidate = local_base / "graph.pkl"
        if not candidate.is_file():
            raise ValueError("Supply graph_file to locate the graph used for selection")
        selected.graph_file = str(candidate)
    if output_folder(selected, saved.geometry).resolve() == selection_folder.resolve():
        raise ValueError("Use a separate experiment for the full-graph refit")
    epoch = record["selected_epoch"]
    rates = record["learning_rates"]
    if not isinstance(rates, list):
        raise ValueError("Malformed selection training.json: learning_rates must be a list")
    is_direct_contrastive = spec.name == "contrastive" and cfg.pairs == "direct"
    if is_direct_contrastive:
        if _is_bool(epoch) or not isinstance(epoch, int) or not (1 <= epoch <= len(rates)):
            raise ValueError(
                f"Invalid selected_epoch {epoch!r} for learning_rates trace of length {len(rates)}"
            )
        selected_rates = rates[:epoch]
    else:
        if epoch is not None:
            raise ValueError(f"Expected selected_epoch=None for {saved.training_method}, got {epoch!r}")
        if rates:
            raise ValueError(f"Expected empty learning_rates for {saved.training_method}, got {len(rates)} entries")
        selected_rates = []
    identity = {"selection_sha256": file_sha(selection_path), "graph_sha256": record["graph_sha256"],
                "geometry": saved.geometry, "selected_epoch": epoch}
    return refit(selected, selected_rates, identity)
