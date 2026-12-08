import json
import math
import os
import shutil
import tempfile
import warnings
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from filelock import FileLock

from context.args import Args
from context.classical import fit_classical, validate_settings
from context.methods import (
    allowed_geometries,
    display_geometry,
    format_methods_table,
    method_references,
    normalize_geometry,
    resolve_method_config,
    resolve_method_spec,
    resolve_product_geometry,
)
from context.sota import fit_sota, transitive_closure_pairs, validate_sota_settings
from context.dataset import GraphEdges, GraphEmbeddingDataset
from context.eval import evaluate_model
from context.export import _atomic_write_text, concept_labels, export_embedding, file_sha, load_model, save_checkpoint
from context.graph import Graph
from context.hierarchy import integer_id
from context.loss import candidate_loss
from context.model import (
    _check_curvature,
    _div_by_pos_float_safe,
    _mul_by_pos_float_safe,
    create_embedding,
    poincare_project,
    safe_clamp_max,
    safe_clamp_min,
)
from context.stopper import EarlyStopper
from context.optim import lorentz_adam_post_step_, make_optimizer, poincare_adam_post_step_
from context.recovery import completed_records, fit_identity, matching_stage, new_stage, publish_file, recover, save_progress
from context.selection import split_edges


def output_folder(args, geometry):
    geom = normalize_geometry(geometry)
    folder = Path(args.output_directory) / args.experiment_id
    if getattr(args, "training_method", "sampled") != "sampled":
        folder /= args.training_method
    if geom == "euclidean":
        folder = folder / "euclidean"
        if getattr(args, "euclidean_root", "fixed") == "trainable":
            folder = folder / "trainable-root"
    elif geom in ("lorentz", "product"):
        folder = folder / geom
    return folder


def _scope(args):
    if args.taxonomy_scope:
        return args.taxonomy_scope
    if args.concept_id_file or not (args.edges or args.relationship_file_path):
        return "seeds"
    return "subtree" if args.relationship_file_path and args.root_node_label is not None else "all"


def _omop_options(args):
    vocabulary, policy = args.vocabulary_id, args.concept_policy
    if args.snomed_concepts is not None:
        if vocabulary not in (None, "SNOMED") or policy not in (None, args.snomed_concepts):
            raise ValueError("Conflicting vocabulary or concept policy for the SNOMED shortcut")
        vocabulary, policy = "SNOMED", args.snomed_concepts
    return {"vocabulary_id": vocabulary, "concept_policy": policy or "active", "relationship_id": args.relationship_id,
            "relationship_direction": args.relationship_direction}


def build_graph(args):
    scope = _scope(args)
    if args.edges:
        return Graph.from_edge_table(args.edges, args.nodes, id_type=args.id_type, seeds=args.concept_id_file,
                                     root=args.root_node_label, scope=scope, name=args.graph_id)
    ids = None
    if scope == "seeds":
        cid_path = Path(args.concept_id_file or "concept_ids.csv")
        if not cid_path.is_file():
            raise ValueError(f"Concept ID file is not a regular file: {cid_path}")
        try:
            ids = pl.read_csv(cid_path, columns=["conceptId"])["conceptId"]
        except (OSError, pl.exceptions.PolarsError) as error:
            raise ValueError(f"Could not read concept ID file {cid_path}: {error}") from error
    if args.relationship_file_path:
        if args.concept_map is None:
            raise ValueError("OMOP relationships require a concept_map")
        return Graph.from_omop_taxonomy(args.concept_map, args.relationship_file_path, ids, args.root_node_label,
                                        scope, name=args.graph_id, **_omop_options(args))
    if scope != "seeds":
        raise ValueError("Use an edge table or a typed OMOP relationship file for whole-taxonomy extraction")
    return Graph.from_omop(args.hierarchy_file_path or "CONCEPT_ANCESTOR.csv", ids, name=args.graph_id)


def _safe_finite_float(val):
    if (
        isinstance(val, (bool, np.bool_, complex, np.complexfloating, np.timedelta64, np.datetime64))
        or "bool" in str(getattr(val, "dtype", ""))
        or "complex" in str(getattr(val, "dtype", ""))
        or getattr(val, "ndim", 0) != 0
        or not isinstance(val, (int, float, np.integer, np.floating))
    ):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None


def _validate(args):
    geom = normalize_geometry(args.geometry)
    if args.euclidean_root not in ("fixed", "trainable"):
        raise ValueError("euclidean_root must be fixed or trainable")
    if not isinstance(args.output_directory, (str, Path)) or not str(args.output_directory).strip() or "\x00" in str(args.output_directory):
        raise ValueError("output_directory must be a non-empty path string")
    if (
        not isinstance(args.experiment_id, str) or not args.experiment_id
        or args.experiment_id in (".", "..")
        or "/" in args.experiment_id or "\\" in args.experiment_id or "\x00" in args.experiment_id
        or Path(args.experiment_id).name != args.experiment_id
    ):
        raise ValueError("experiment_id must be a safe directory name")
    if isinstance(args.device, torch.device):
        dev_obj = args.device
    elif isinstance(args.device, str) and args.device:
        try:
            dev_obj = torch.device(args.device)
        except (RuntimeError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid device {args.device!r}: {error}") from error
    else:
        raise ValueError(f"device must be a non-empty torch device string, got {args.device!r}")
    if dev_obj.type == "meta":
        raise ValueError("device='meta' is not supported for embedding training")
    for num_field in (
        "epochs", "save_top", "batch_size", "embedding_dim", "negative_samples",
        "eval_interval", "eval_queries", "checkpoint_interval", "threads",
        "learning_rate", "curvature", "euclidean_distance_scale", "validation_fraction",
        "seed", "query_seed", "split_seed", "burn_in_epochs", "burn_in_lr_divisor",
        "lr_reduce_patience", "early_stop_patience", "lr_reduce_factor",
    ):
        val = getattr(args, num_field, None)
        if isinstance(val, (bool, np.bool_)) or str(getattr(val, "dtype", "")) in ("bool", "torch.bool"):
            raise ValueError(f"{num_field} must be numeric, not bool")
    for int_field in (
        "epochs", "save_top", "batch_size", "embedding_dim", "negative_samples",
        "eval_interval", "eval_queries", "checkpoint_interval",
        "seed", "query_seed", "split_seed", "burn_in_epochs",
        "lr_reduce_patience", "early_stop_patience",
    ):
        val = getattr(args, int_field, None)
        if isinstance(val, (np.timedelta64, np.datetime64)) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{int_field} must be an integer, got {val!r}")
    for seed_field in ("seed", "query_seed", "split_seed"):
        sval = int(getattr(args, seed_field))
        if not (0 <= sval < (1 << 63)):
            raise ValueError(f"{seed_field} must lie in [0, 2^63 - 1]")
    if not isinstance(args.graph_id, str) or not args.graph_id or "\x00" in args.graph_id:
        raise ValueError(f"graph_id must be a non-empty string, got {args.graph_id!r}")
    if args.id_type not in ("string", "integer"):
        raise ValueError(f"id_type must be 'string' or 'integer', got {args.id_type!r}")
    if args.concept_policy not in (None, "active", "standard"):
        raise ValueError(f"concept_policy must be None, 'active', or 'standard', got {args.concept_policy!r}")
    if args.relationship_direction not in ("child_to_parent", "parent_to_child"):
        raise ValueError(f"relationship_direction must be 'child_to_parent' or 'parent_to_child', got {args.relationship_direction!r}")
    if args.vocabulary_id is not None and (not isinstance(args.vocabulary_id, str) or "\x00" in args.vocabulary_id):
        raise ValueError(f"vocabulary_id must be a string or None, got {args.vocabulary_id!r}")
    if not isinstance(args.relationship_id, str) or not args.relationship_id or "\x00" in args.relationship_id:
        raise ValueError(f"relationship_id must be a non-empty string, got {args.relationship_id!r}")
    rnl = getattr(args, "root_node_label", None)
    if rnl is not None:
        if (
            isinstance(rnl, (bool, np.bool_, np.timedelta64, np.datetime64))
            or str(getattr(rnl, "dtype", "")) in ("bool", "torch.bool")
            or not isinstance(rnl, (str, int, np.integer))
        ):
            raise ValueError(f"root_node_label must be None, str, or int, got {rnl!r}")
        if isinstance(rnl, str) and "\x00" in rnl:
            raise ValueError("root_node_label must not contain NUL bytes")
    if args.threads is not None and (isinstance(args.threads, (np.timedelta64, np.datetime64)) or not isinstance(args.threads, (int, np.integer))):
        raise ValueError(f"threads must be a positive integer, got {args.threads!r}")
    for float_field in ("validation_fraction", "learning_rate", "burn_in_lr_divisor", "lr_reduce_factor"):
        val = getattr(args, float_field, None)
        if _safe_finite_float(val) is None:
            raise ValueError(f"{float_field} must be a finite number, got {val!r}")
    for opt_path in (
        "graph_file", "refit_from", "concept_map", "concept_id_file",
        "relationship_file_path", "hierarchy_file_path", "snomed_concepts",
        "edges", "nodes", "extra_relationships", "synonyms_file", "init_embedding",
    ):
        pval = getattr(args, opt_path, None)
        if pval is not None and (not isinstance(pval, (str, Path)) or "\x00" in str(pval)):
            raise ValueError(f"{opt_path} must be a path string or None, got {pval!r}")
    for bool_field, default_v in vars(Args()).items():
        if isinstance(default_v, bool):
            bval = getattr(args, bool_field, None)
            if not isinstance(bval, (bool, np.bool_)):
                raise ValueError(f"{bool_field} must be a bool, got {bval!r}")
    for int_field_all, default_v in vars(Args()).items():
        if type(default_v) is int and int_field_all != "burn_in_lr_divisor":
            ival = getattr(args, int_field_all, None)
            if (
                isinstance(ival, (bool, np.bool_, np.timedelta64, np.datetime64))
                or str(getattr(ival, "dtype", "")) in ("bool", "torch.bool")
                or getattr(ival, "ndim", 0) != 0
                or not isinstance(ival, (int, np.integer))
                or not (-(1 << 63) <= int(ival) < (1 << 63))
            ):
                raise ValueError(f"{int_field_all} must be a 64-bit integer, got {ival!r}")
    for opt_int in ("threads", "landmarks", "transitive_samples_per_epoch"):
        ival = getattr(args, opt_int, None)
        if ival is not None and (
            isinstance(ival, (bool, np.bool_, np.timedelta64, np.datetime64))
            or str(getattr(ival, "dtype", "")) in ("bool", "torch.bool")
            or getattr(ival, "ndim", 0) != 0
            or not isinstance(ival, (int, np.integer))
            or not (-(1 << 63) <= int(ival) < (1 << 63))
        ):
            raise ValueError(f"{opt_int} must be a 64-bit integer or None, got {ival!r}")
    for float_field, default_v in vars(Args()).items():
        if isinstance(default_v, float):
            fval = getattr(args, float_field, None)
            if fval is not None and _safe_finite_float(fval) is None:
                raise ValueError(f"{float_field} must be a finite number, got {fval!r}")
    for opt_float in ("curvature", "euclidean_distance_scale", "landmark_edge_length", "inout_q"):
        val = getattr(args, opt_float, None)
        if val is not None and _safe_finite_float(val) is None:
            raise ValueError(f"{opt_float} must be a finite number, got {val!r}")
    gparam = getattr(args, "geometry_param", None)
    if gparam is not None:
        if isinstance(gparam, str):
            has_gparam = bool(gparam)
        elif isinstance(gparam, (list, tuple)) and all(isinstance(item, str) for item in gparam):
            has_gparam = len(gparam) > 0
        else:
            raise ValueError(f"geometry_param must be a string or list of key=value strings, got {gparam!r}")
    else:
        has_gparam = False
    spec, _ = resolve_method_spec(args.training_method)
    cfg = resolve_method_config(args)
    allowed = allowed_geometries(args.training_method)
    if geom not in allowed:
        if len(allowed) == 1:
            raise ValueError(
                f"{args.training_method} requires --geometry {display_geometry(allowed[0])} (got {args.geometry!r})"
            )
        names = tuple("poincare/hyperbolic" if g == "hyperbolic" else g for g in allowed)
        raise ValueError(
            f"{args.training_method} supports geometries {names}, got {args.geometry!r}"
        )
    if geom == "product":
        _, p_geoms, p_curvs, p_weights = resolve_product_geometry(args)
        tol = 1e-12
        for bg, bc, bw in zip(p_geoms, p_curvs, p_weights):
            if bg in ("hyperbolic", "lorentz"):
                _check_curvature(bc, dtype=torch.float32)
            bw_f = float(bw)
            if not (1e-60 * (1.0 - tol) <= bw_f <= 1e60 * (1.0 + tol)):
                raise ValueError(f"Product block_weights must lie in [1e-60, 1e60] for float32 training, got {bw!r}")
            if bg in ("hyperbolic", "lorentz"):
                eff_ratio = math.sqrt(bw_f) / math.sqrt(float(bc))
                if not (1e-30 * (1.0 - tol) <= eff_ratio <= 1e30 * (1.0 + tol)):
                    raise ValueError(
                        f"Product curved block effective metric scale sqrt(bw/bc)={eff_ratio:.3e} must lie in [1e-30, 1e30] for float32 training"
                    )
        if p_weights and (max(float(w) for w in p_weights) / min(float(w) for w in p_weights)) > 1e60 * (1.0 + tol):
            raise ValueError("Product block_weights ratio max(bw)/min(bw) must be <= 1e60 for float32 training")
        curved_scales = [
            math.sqrt(float(bc)) / math.sqrt(float(bw))
            for bg, bc, bw in zip(p_geoms, p_curvs, p_weights)
            if bg in ("hyperbolic", "lorentz")
        ]
        if curved_scales:
            alpha_p = min(curved_scales)
            for bg, bc, bw in zip(p_geoms, p_curvs, p_weights):
                if bg == "euclidean":
                    eff_euc = alpha_p * math.sqrt(float(bw))
                    if not (1e-30 * (1.0 - tol) <= eff_euc <= 1e30 * (1.0 + tol)):
                        raise ValueError(
                            f"Product Euclidean block effective unit-scaled weight {eff_euc:.3e} must lie in [1e-30, 1e30] for float32 training"
                        )
                else:
                    rel_c = alpha_p * (math.sqrt(float(bw)) / math.sqrt(float(bc)))
                    if rel_c < 1e-3 * (1.0 - tol):
                        raise ValueError(
                            f"Product curved block relative metric scale {rel_c:.3e} must be >= 1e-3 for float32 training"
                        )
    elif has_gparam:
        raise ValueError(f"--geometry_param is only supported with --geometry product (got --geometry {args.geometry!r})")
    if geom in ("hyperbolic", "lorentz", "both"):
        c_f = _safe_finite_float(args.curvature)
        if c_f is None or c_f <= 0:
            raise ValueError("Curvature magnitude must be finite and positive")
        _check_curvature(c_f, dtype=torch.float32)
    if geom in ("euclidean", "both"):
        ds_f = _safe_finite_float(args.euclidean_distance_scale)
        if ds_f is None or ds_f <= 0:
            raise ValueError("euclidean_distance_scale must be finite and positive")
        if not (1e-30 <= ds_f <= 1e30):
            raise ValueError(f"euclidean_distance_scale must lie in [1e-30, 1e30] for float32 training, got {ds_f!r}")
    if spec.name == "landmark":
        if (cfg.landmarks is not None and cfg.landmarks < 2) or args.embedding_dim < 1:
            raise ValueError("Landmark fitting requires at least two landmarks and a positive embedding dimension")
        if cfg.edge_length is not None and (not math.isfinite(cfg.edge_length) or cfg.edge_length <= 0):
            raise ValueError("landmark_edge_length must be finite and positive")
        if cfg.refine_epochs > 0 and args.batch_size < 1:
            raise ValueError("Landmark Hydra+ refinement requires a positive batch_size")
        if cfg.refine_epochs == 0 and str(args.device) != "cpu":
            raise ValueError("Landmark shortest paths and spectral fitting run on CPU. Use --device cpu (or set --param refine_epochs>0).")
    elif spec.name == "contrastive" and cfg.pairs == "direct":
        _validate_sampled(args)
        if (
            cfg.hop_weighting != "none"
            or cfg.target_distance_weight > 0
            or cfg.radial_order_weight > 0
            or cfg.stress_weight > 0
        ):
            raise ValueError(
                "contrastive parameters hop_weighting, target_distance_weight, radial_order_weight, "
                "and stress_weight require --param pairs=transitive (or --training_method transitive_sampled)."
            )
        if args.directed:
            warnings.warn(
                "Direct contrastive (sampled) uses symmetric distances; directed=True only masks forward edges "
                "and pushes internal nodes away from their parents during negative sampling. Use directed=False.",
                UserWarning,
                stacklevel=2,
            )
    elif spec.name in ("contrastive", "dual_context", "cones", "disks", "boxes"):
        validate_sota_settings(args)
    else:
        if spec.name == "walks" and int(args.seed) >= (1 << 32):
            raise ValueError("Walk methods require seed < 2^32 (Word2Vec 32-bit seed bound)")
        validate_settings(args)
    if args.eval_interval < 0:
        raise ValueError("Invalid evaluation interval")
    if not 0 <= args.validation_fraction < .5 or (args.validation_fraction and not args.eval_interval):
        raise ValueError("Validation and test fractions must be below .5 and require a positive evaluation interval")
    if args.taxonomy_scope not in (None, "seeds", "subtree", "all"):
        raise ValueError("Unknown taxonomy scope")
    if args.nodes and not args.edges:
        raise ValueError("Supply an edge table with the optional node table")
    if args.edges and (args.graph_file or args.relationship_file_path or args.hierarchy_file_path or args.concept_map):
        raise ValueError("Choose one taxonomy input")
    if args.edges and (args.vocabulary_id or args.concept_policy or args.snomed_concepts
                       or args.relationship_id != "Is a" or args.relationship_direction != "child_to_parent"):
        raise ValueError("OMOP relationship options require an OMOP input")
    if args.threads is not None and not (1 <= int(args.threads) <= 4096):
        raise ValueError("threads must be between 1 and 4096")
    if args.split_policy not in ("random", "preserve_degrees"):
        raise ValueError("Unknown edge split policy")
    if args.eval_queries < 0 or args.checkpoint_interval < 1:
        raise ValueError("Invalid query count or checkpoint interval")
    if args.retrieval_direction not in ("observed", "parents", "children"):
        raise ValueError("Unknown retrieval direction")
    if args.sgd_updates not in ("auto", "dense", "sparse"):
        raise ValueError("Unknown SGD update policy")
    if args.retrieval_direction != "observed" and not args.validation_fraction:
        raise ValueError("Explicit parent/child retrieval requires a held-out edge split")
    if (
        not isinstance(args.model_file, str) or not args.model_file
        or args.model_file in (".", "..")
        or "/" in args.model_file or "\\" in args.model_file or "\x00" in args.model_file
        or Path(args.model_file).name != args.model_file
    ):
        raise ValueError("model_file must be a filename")


def _validate_sampled(args):
    if args.optimizer not in ("sgd", "adam"):
        raise ValueError(f"Unknown optimizer {args.optimizer!r}")
    if min(args.epochs, args.save_top, args.batch_size, args.embedding_dim, args.negative_samples) < 1:
        raise ValueError("epochs, save_top, batch_size, embedding_dim and negative_samples must be positive")
    if (
        not isinstance(args.learning_rate, (int, float, np.integer, np.floating))
        or isinstance(args.learning_rate, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not math.isfinite(args.learning_rate) or not (0.0 < float(args.learning_rate) <= 1e35)
    ):
        raise ValueError("learning_rate must be finite, positive, and <= 1e35")
    if args.burn_in:
        if (
            args.burn_in_epochs < 0
            or not isinstance(args.burn_in_lr_divisor, (int, float, np.integer, np.floating))
            or isinstance(args.burn_in_lr_divisor, (bool, np.bool_, np.timedelta64, np.datetime64))
            or not math.isfinite(args.burn_in_lr_divisor)
            or args.burn_in_lr_divisor <= 0
        ):
            raise ValueError("Invalid burn-in schedule")
        if args.burn_in_epochs > 0:
            burn_lr = float(args.learning_rate) / float(args.burn_in_lr_divisor)
            if not math.isfinite(burn_lr) or not (0.0 < burn_lr <= 1e35):
                raise ValueError("Effective burn-in learning rate (learning_rate / burn_in_lr_divisor) must be finite, positive, and <= 1e35")
    if args.lr_reduce_patience < 0 or args.early_stop_patience < 1:
        raise ValueError("Invalid evaluation interval or patience")
    if (
        not isinstance(args.lr_reduce_factor, (int, float, np.integer, np.floating))
        or isinstance(args.lr_reduce_factor, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not math.isfinite(args.lr_reduce_factor)
        or not 0 < args.lr_reduce_factor < 1
    ):
        raise ValueError("lr_reduce_factor must lie between zero and one")


def _args_with_defaults(args):
    defaults = vars(Args())
    values = {name: getattr(args, name, default) for name, default in defaults.items()}
    if hasattr(args, "validation_queries"):
        values["eval_queries"] = args.validation_queries
    cleaned = {}
    for k, v in values.items():
        if isinstance(v, (Path, torch.device)):
            cleaned[k] = str(v)
        elif isinstance(v, np.bool_) and isinstance(defaults[k], bool):
            cleaned[k] = bool(v)
        elif isinstance(v, np.integer) and not isinstance(v, (bool, np.bool_, np.timedelta64, np.datetime64)):
            cleaned[k] = int(v)
        elif isinstance(v, np.floating) and not isinstance(v, (bool, np.bool_)):
            cleaned[k] = float(v)
        elif k in ("param", "geometry_param") and v is None:
            cleaned[k] = []
        elif k in ("param", "geometry_param") and isinstance(v, str):
            cleaned[k] = [v]
        elif k in ("param", "geometry_param") and isinstance(v, tuple):
            cleaned[k] = list(v)
        else:
            cleaned[k] = v
    return Args(**cleaned)


def _csv_safe_row(row):
    out = {}
    for k, v in row.items():
        if isinstance(v, (list, dict, tuple)):
            out[k] = json.dumps(v)
        else:
            out[k] = v
    return out


def _atomic_write_npz(path, **arrays):
    path = Path(path)
    if path.is_symlink() or path.is_dir():
        raise ValueError(f"Refusing to overwrite symlink or directory: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            np.savez(stream, **arrays)
        temporary.replace(path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)
        raise


def _atomic_write_csv(path, frame):
    path = Path(path)
    if path.is_symlink() or path.is_dir():
        raise ValueError(f"Refusing to overwrite symlink or directory: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            fd = -1
            frame.write_csv(stream)
        temporary.replace(path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)
        raise


def geometry_settings(args, geometry):
    geom = normalize_geometry(geometry)
    root_mode = args.euclidean_root if geom == "euclidean" else "fixed"
    return replace(args, geometry=geom, euclidean_root=root_mode)


def _source_hashes(args):
    scope = _scope(args)
    if args.edges:
        files = {"edges": args.edges}
        if args.nodes:
            files["nodes"] = args.nodes
        options = {"id_type": args.id_type}
    elif args.relationship_file_path:
        if not args.concept_map:
            raise ValueError("OMOP relationships require a concept_map")
        files = {"concepts": args.concept_map, "relationships": args.relationship_file_path}
        options = _omop_options(args)
    else:
        if not args.hierarchy_file_path and not Path("CONCEPT_ANCESTOR.csv").is_file():
            raise ValueError("Supply --edges, --graph_file, or the OMOP input tables")
        files = {"ancestry": args.hierarchy_file_path or "CONCEPT_ANCESTOR.csv"}
        options = {}
    if scope == "seeds":
        if args.edges and not args.concept_id_file:
            raise ValueError("The seeds scope requires a seed table")
        files["seeds"] = args.concept_id_file or "concept_ids.csv"
    if args.root_node_label is None:
        root_key = None
    elif (args.edges and args.id_type == "integer") or (not args.edges and not args.graph_file):
        from context.hierarchy import integer_id
        root_key = str(integer_id(args.root_node_label))
    else:
        root_key = str(args.root_node_label)
    return {"files": {key: file_sha(path) for key, path in files.items()},
            "root": root_key,
            "graph_id": args.graph_id, "taxonomy_scope": scope, **options}


def graph_for_run(args, path):
    path = Path(path)
    if args.graph_file:
        return Graph.load(path)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"Graph cache path is not a regular file: {path}")
    if path.exists():
        graph = Graph.load(path)
        if getattr(graph, "source_inputs", None) is None:
            if args.edges or args.relationship_file_path or Path(args.concept_id_file or "concept_ids.csv").is_file():
                raise ValueError("Legacy graph cache has no input hashes. Select it with graph_file or choose a new experiment.")
        elif _source_hashes(args) != graph.source_inputs:
            raise ValueError("Graph inputs changed. Use a fresh experiment ID or explicitly select the saved graph_file.")
        return graph
    inputs = _source_hashes(args)
    graph = build_graph(args)
    graph.source_inputs = inputs
    graph.save(path)
    return graph


def train(args):
    args = _args_with_defaults(args)
    if not isinstance(args.list_methods, (bool, np.bool_)):
        raise ValueError(f"list_methods must be a bool, got {args.list_methods!r}")
    if args.list_methods:
        print(format_methods_table())
        return []
    if args.refit_from is not None:
        if not isinstance(args.refit_from, (str, Path)) or "\x00" in str(args.refit_from) or not str(args.refit_from).strip():
            raise ValueError(f"refit_from must be a non-empty path string or None, got {args.refit_from!r}")
        from context.refit import refit_selected
        return refit_selected(args.refit_from, args)["evaluation_records"]
    return _train(args)


def _train(args, fixed_rates=None, selection_identity=None):
    _validate(args)
    previous_threads = torch.get_num_threads()
    if args.threads is None or args.threads == previous_threads:
        return _train_geometries(args, fixed_rates, selection_identity)
    torch.set_num_threads(args.threads)
    try:
        return _train_geometries(args, fixed_rates, selection_identity)
    finally:
        torch.set_num_threads(previous_threads)


def _check_no_symlink_below(base: Path, target: Path) -> None:
    """Reject any symlink component strictly below `base` down to `target` (preserving ancestor symlinks like /var)."""
    rel = target.relative_to(base)
    cur = base
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing to traverse or write through symlinked output path: {cur}")
        if cur.exists() and not cur.is_dir():
            raise ValueError(f"Output path component is not a directory: {cur}")


def _train_geometries(args, fixed_rates, selection_identity):
    out_base = Path(args.output_directory)
    folder = out_base / args.experiment_id
    _check_no_symlink_below(out_base, folder)
    folder.mkdir(parents=True, exist_ok=True)
    lock_path = folder / ".context.lock"
    if lock_path.is_symlink() or (lock_path.exists() and not lock_path.is_file()):
        raise ValueError(f"Refusing to use non-regular file as lockfile: {lock_path}")
    with FileLock(lock_path):
        graph_path = Path(args.graph_file) if args.graph_file else folder / "graph.pkl"
        graph = graph_for_run(args, graph_path)
        graph_digest = file_sha(graph_path)
        if selection_identity and selection_identity.get("graph_sha256", graph_digest) != graph_digest:
            raise ValueError("Refit requires the graph used for selection")
        try:
            subgraph = graph.select(args.graph_id)
        except KeyError as error:
            raise ValueError(f"Graph {graph_path} does not contain graph_id {args.graph_id!r}") from error
        spec_run, _ = resolve_method_spec(args.training_method)
        cfg_run = resolve_method_config(args)
        is_direct_contrastive = spec_run.name == "contrastive" and cfg_run.pairs == "direct"
        if not is_direct_contrastive:
            dataset = GraphEdges(subgraph, directed=args.directed)
        else:
            dataset = GraphEmbeddingDataset(subgraph, directed=args.directed, num_negative_samples=args.negative_samples)
        display_labels = getattr(graph, "display_labels", {})
        del graph, subgraph
        partition = None
        if args.validation_fraction:
            partition = split_edges(dataset, args)
            dataset = dataset.with_training_edges(partition.training)
        if is_direct_contrastive and not dataset.training_size:
            raise ValueError("No source with a positive edge has an eligible negative neighbor")
        root = None
        if args.root_node_label is not None:
            try:
                label = str(args.root_node_label) if isinstance(dataset.concept_ids[0], str) else integer_id(args.root_node_label)
                root = dataset.concept_ids.index(label)
                args = replace(args, root_node_label=label)
            except (IndexError, ValueError) as error:
                raise ValueError(f"Root {args.root_node_label!r} is absent from graph {args.graph_id!r}") from error
        labels = dataset.concept_ids
        if args.write_tsv:
            labels = (concept_labels(dataset.concept_ids, args.concept_map) if args.concept_map else
                      [display_labels.get(node, str(node)) for node in dataset.concept_ids])
        label_digest = file_sha(args.concept_map) if args.concept_map else None
        init_digest = file_sha(args.init_embedding) if args.init_embedding else None
        rel_digest = file_sha(args.extra_relationships) if args.extra_relationships else None
        syn_digest = file_sha(args.synonyms_file) if args.synonyms_file else None
        geom_req = normalize_geometry(args.geometry)
        geometries = ("hyperbolic", "euclidean") if geom_req == "both" else (geom_req,)
        records = []
        basis = None
        closure = None
        for geometry in geometries:
            settings = geometry_settings(args, geometry)
            destination = output_folder(settings, geometry)
            _check_no_symlink_below(out_base, destination)
            destination.mkdir(parents=True, exist_ok=True)
            extra_id = {"selection": selection_identity, "labels": label_digest}
            if init_digest is not None:
                extra_id["init_embedding"] = init_digest
            if rel_digest is not None:
                extra_id["extra_relationships"] = rel_digest
            if syn_digest is not None:
                extra_id["synonyms_file"] = syn_digest
            identity = fit_identity(settings, graph_digest, fixed_rates, extra_id)
            stage = matching_stage(destination, identity) if args.resume else None
            if args.resume:
                cached = completed_records(stage if stage is not None else destination, identity)
                if cached is not None:
                    if stage is not None:
                        _publish(stage, destination, settings.model_file)
                        shutil.rmtree(stage)
                    records.extend(cached)
                    continue
                if stage is None and ((destination / "training.json").exists() or any(destination.glob(".context-fit-*/progress.pt")) or any(destination.glob(".context-fit-*/walk.model"))):
                    raise ValueError("No saved run matches the graph, settings and implementation")
            if stage is None:
                stage = new_stage(destination, identity)
            try:
                if is_direct_contrastive:
                    fitted = _fit(settings, dataset, root, labels, stage, graph_digest, partition, fixed_rates, selection_identity)
                else:
                    if spec_run.name == "landmark":
                        from context.landmarks import fit_coordinates, landmark_distances
                        l_cfg = resolve_method_config(settings)
                        if basis is None:
                            budget = l_cfg.landmarks or max(64, 2 * settings.embedding_dim + 1)
                            basis = landmark_distances(dataset, root, budget, settings.seed)
                        model, details = fit_coordinates(basis, settings, root, dataset=dataset)
                    elif spec_run.name in ("contrastive", "dual_context", "cones", "disks", "boxes"):
                        if closure is None:
                            closure = transitive_closure_pairs(dataset)
                        model, details = fit_sota(dataset, settings, root, stage, closure=closure)
                    else:
                        model, details = fit_classical(dataset, settings, root, stage)
                    fitted = _export_representation(settings, dataset, model, details, root, labels, stage, graph_digest, partition, selection_identity)
                records.extend(fitted)
                _publish(stage, destination, settings.model_file)
            except BaseException:
                if (stage / "training.json").exists() or (stage / "progress.pt").exists() or (stage / "walk.model").exists() or any(_checkpoints(stage / "models", settings.model_file)):
                    print(f"Partial checkpoints retained in {stage}", flush=True)
                else:
                    shutil.rmtree(stage)
                raise
            shutil.rmtree(stage)
        return records


def _export_representation(args, dataset, model, details, root, labels, stage, graph_digest, partition, selection_identity):
    spec, _ = resolve_method_spec(args.training_method)
    cfg = resolve_method_config(args, validate=False)
    scope = "held_out_edge_selection" if partition else ("full_graph_refit" if selection_identity else "full_graph_reconstruction")
    refs = method_references(
        args.training_method,
        args.geometry,
        config=cfg,
        has_extra_relations=bool(getattr(args, "extra_relationships", None)),
        has_lexical=bool(getattr(args, "synonyms_file", None)),
    )
    provenance = {"training_method": args.training_method, "parent_method": spec.name, "method_family": spec.family,
                  "references": [r.to_dict() for r in refs],
                  "graph_sha256": graph_digest, "training_scope": scope,
                  "selection_identity": selection_identity, "seed": args.seed, **details}
    records, counts = [], {}
    if partition:
        _atomic_write_npz(stage / "partitions.npz", train=partition.training, validation=partition.validation, test=partition.test)
        provenance["split_sha256"] = file_sha(stage / "partitions.npz")
        metrics = partition.score(model, "validation")
        counts = {"validation_edges": len(partition.validation), "test_edges": len(partition.test),
                  "best_validation_ap": metrics["macro_average_precision"], "test": partition.score(model, "test"),
                  "nodes_without_training_edges": dataset.num_nodes - len(np.unique(partition.training))}
    elif args.eval_interval and dataset.num_edges:
        rank, ap = evaluate_model(model, dataset, query_limit=args.eval_queries, query_seed=args.query_seed)
        eligible = int(np.count_nonzero(np.diff(dataset.neighbor_rows.indptr)))
        metrics = {"mean_rank": rank, "macro_average_precision": ap, "eligible_queries": eligible,
                   "queries": min(eligible, args.eval_queries or eligible), "candidates": dataset.num_nodes}
    else:
        metrics = None
    if metrics is not None:
        records.append(_csv_safe_row({**vars(args), **metrics, "evaluation_scope": "validation" if partition else "reconstruction",
                                      "map_score": metrics["macro_average_precision"], "epoch": None}))
        _atomic_write_csv(stage / "eval_metrics.csv", pl.DataFrame(records))
    export_embedding(stage, model, dataset.concept_ids, labels, None, graph_root_index=root,
                     provenance=provenance, write_tsv=args.write_tsv)
    files = ["embedding.pt", "embedding.json", "vec.tsv", "labels.tsv", "eval_metrics.csv", "partitions.npz"]
    total_edges = dataset.num_edges + (len(partition.validation) + len(partition.test) if partition else 0)
    summary = {"settings": vars(args), **provenance, **counts, "selected_epoch": None,
               "training_loss": [], "learning_rates": [], "nodes": dataset.num_nodes, "graph_edges": total_edges,
               "training_edges": dataset.num_edges, "evaluation_records": records, "fit_identity": (stage / "identity").read_text(),
               "output_sha256": {name: file_sha(stage / name) for name in files if (stage / name).exists()}}
    _atomic_write_text(stage / "training.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return records


def _fit(args, dataset, root, labels, stage, graph_digest, partition=None, fixed_rates=None, selection_identity=None):
    spec, _ = resolve_method_spec(args.training_method)
    cfg = resolve_method_config(args)
    geom = normalize_geometry(args.geometry)
    order = torch.Generator().manual_seed(args.seed)
    negatives = np.random.default_rng(args.seed)
    anchor = None if geom == "euclidean" and args.euclidean_root == "trainable" else root
    prod_kwargs = {}
    if geom == "product":
        slices, bgeoms, bcurvs, bweights = resolve_product_geometry(args)
        prod_kwargs = dict(block_slices=slices, block_geoms=bgeoms, block_curvatures=bcurvs, block_weights=bweights)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        model = create_embedding(dataset.num_nodes, args.embedding_dim, geom, args.curvature, anchor,
                                 args.euclidean_distance_scale, **prod_kwargs)
        if cfg.init_mode == "landmark":
            from context.sota import _landmark_basis_for_sota, _lhydra_init_coords
            basis_init = _landmark_basis_for_sota(dataset, root, cfg.landmarks, args.seed)
            prod_spec = (
                (prod_kwargs["block_slices"], prod_kwargs["block_geoms"], prod_kwargs["block_curvatures"], prod_kwargs["block_weights"])
                if geom == "product" else None
            )
            max_hops_init = max(1, int(basis_init.hops.max()))
            direct_edge_len = None
            if geom in ("hyperbolic", "lorentz"):
                direct_edge_len = 6.0 / (max(1.0, math.sqrt(float(args.curvature))) * max_hops_init)
            init_pts = _lhydra_init_coords(dataset, basis_init, args.embedding_dim, geom,
                                           float(args.curvature) if geom in ("hyperbolic", "lorentz") else 0.05,
                                           anchor, args.seed, prod_spec=prod_spec, edge_length=direct_edge_len,
                                           distance_scale=float(args.euclidean_distance_scale))
            with torch.no_grad():
                model.coordinates().copy_(init_pts)
                if anchor is not None:
                    model.coordinates()[anchor].zero_()
        if root is not None and anchor is None:
            with torch.no_grad():
                model.coordinates()[root].zero_()
    model = model.to(args.device)
    sib_table_np, sib_len_np = (None, None)
    if cfg.hard_negative_fraction > 0:
        from context.relations import build_sibling_table
        sib_table_np, sib_len_np = build_sibling_table(dataset, seed=args.seed)
    burn_epochs = args.burn_in_epochs if args.burn_in else 0
    optimizer = make_optimizer(model, args, args.learning_rate / args.burn_in_lr_divisor if burn_epochs else args.learning_rate)
    forward = torch.compile(model) if args.compile else model
    def scheduler_for(optimizer):
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=args.lr_reduce_factor,
                                                         patience=args.lr_reduce_patience)
    scheduler = scheduler_for(optimizer)
    stopper = EarlyStopper(patience=args.early_stop_patience)
    def run_epoch():
        total = torch.zeros((), device=args.device)
        for indices in torch.randperm(dataset.training_size, generator=order).split(args.batch_size):
            sources, targets = dataset.candidate_nodes(indices.numpy(), negatives)
            if sib_table_np is not None and targets.shape[1] > 1:
                n_hard = max(1, int(round((targets.shape[1] - 1) * cfg.hard_negative_fraction)))
                src_ids = sources[:, 0].numpy()
                lens = sib_len_np[src_ids]
                has = lens > 0
                if np.any(has):
                    h_rows = np.flatnonzero(has)
                    slots = negatives.integers(0, lens[h_rows, None], size=(len(h_rows), n_hard))
                    hard_ids = sib_table_np[src_ids[h_rows, None], slots]
                    # Only replace negative slots that differ from positive target
                    pos_ids = targets[h_rows, :1].numpy()
                    t_np = targets.numpy().copy()
                    t_np[h_rows, 1:1 + n_hard] = np.where(hard_ids != pos_ids, hard_ids, t_np[h_rows, 1:1 + n_hard])
                    targets = torch.from_numpy(t_np)
            optimizer.zero_grad(set_to_none=True)
            prod_alpha_w = 1.0
            single_unit_scale = False
            if model.geometry == "product":
                from context.sota import _product_global_scale
                prod_alpha_w = _product_global_scale(
                    (model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights)
                )
            elif model.geometry in ("hyperbolic", "lorentz") and model.curvature is not None:
                single_unit_scale = float(model.curvature.item()) > 1.0
            if prod_alpha_w != 1.0:
                dists = forward(sources.to(args.device), targets.to(args.device), weight_scale=prod_alpha_w)
            elif single_unit_scale:
                dists = forward(sources.to(args.device), targets.to(args.device), unit_scale=True)
            else:
                dists = forward(sources.to(args.device), targets.to(args.device))
            loss = candidate_loss(dists, temperature=cfg.temperature)
            loss.backward()
            w_prev = None
            euc_adam_scale = None
            lor_adam_scale = None
            prod_block_adam_scales = []
            is_torch_adam = isinstance(optimizer, torch.optim.Adam)
            if is_torch_adam and model.geometry == "euclidean":
                ds_m = float(getattr(model, "distance_scale", 1.0))
                if ds_m != 1.0 and model.coordinates().grad is not None:
                    with torch.no_grad():
                        w = model.coordinates()
                        w.copy_(_mul_by_pos_float_safe(w, ds_m))
                        w.grad.copy_(_div_by_pos_float_safe(w.grad, ds_m))
                    euc_adam_scale = ds_m
            elif args.optimizer == "sgd" and model.geometry == "euclidean" and model.coordinates().grad is not None:
                ds_m = float(getattr(model, "distance_scale", 1.0))
                if ds_m != 1.0:
                    with torch.no_grad():
                        g = model.coordinates().grad
                        if g.is_sparse:
                            g_c = g.coalesce()
                            g_c.values().copy_(_div_by_pos_float_safe(_div_by_pos_float_safe(g_c.values(), ds_m), ds_m))
                            model.coordinates().grad = g_c
                        else:
                            g.copy_(_div_by_pos_float_safe(_div_by_pos_float_safe(g, ds_m), ds_m))
            elif is_torch_adam and model.geometry == "lorentz":
                if model.coordinates().grad is not None:
                    c_l = float(model.curvature.item())
                    if c_l > 1.0:
                        sc_l = math.sqrt(c_l)
                        with torch.no_grad():
                            w = model.coordinates()
                            w.copy_(_mul_by_pos_float_safe(w, sc_l))
                            w.grad.copy_(_div_by_pos_float_safe(w.grad, sc_l))
                        lor_adam_scale = sc_l
                w_prev = model.coordinates().detach().clone()
            elif is_torch_adam and model.geometry == "product":
                if model.coordinates().grad is not None:
                    with torch.no_grad():
                        w = model.coordinates()
                        log_alpha_w = math.log(prod_alpha_w)
                        for (s, e), bg, bc, bw in zip(model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights):
                            if bg == "euclidean":
                                sc_b = math.exp(log_alpha_w + 0.5 * math.log(float(bw)))
                            else:
                                sc_b = math.sqrt(float(bc))
                            if sc_b != 1.0:
                                w[:, s:e].copy_(_mul_by_pos_float_safe(w[:, s:e], sc_b))
                                w.grad[:, s:e].copy_(_div_by_pos_float_safe(w.grad[:, s:e], sc_b))
                            prod_block_adam_scales.append((s, e, bg, sc_b))
                w_prev = model.coordinates().detach().clone()
            elif args.optimizer == "sgd" and model.geometry == "lorentz" and model.coordinates().grad is not None:
                with torch.no_grad():
                    c_l = float(model.curvature.item())
                    if c_l > 1.0:
                        g_l = model.coordinates().grad
                        g_l.copy_(_div_by_pos_float_safe(g_l, c_l))
            elif model.geometry == "product" and args.optimizer == "sgd" and model.coordinates().grad is not None:
                with torch.no_grad():
                    w = model.coordinates()
                    g = w.grad
                    log_alpha_w = math.log(prod_alpha_w)
                    for (s, e), bg, bc, bw in zip(model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights):
                        if bg == "hyperbolic":
                            if cfg.riemannian_grad:
                                blk = w.data[:, s:e]
                                u_s = _mul_by_pos_float_safe(blk, math.sqrt(float(bc)))
                                u2 = safe_clamp_max(u_s.square().sum(dim=-1, keepdim=True), 1.0 - 1e-4)
                                g[:, s:e].mul_(((1.0 - u2) ** 2) * 0.25)
                                g[:, s:e].copy_(_div_by_pos_float_safe(g[:, s:e], float(bc)))
                            else:
                                g[:, s:e].mul_(0.25)
                                g[:, s:e].copy_(_div_by_pos_float_safe(g[:, s:e], float(bc)))
                        elif bg == "lorentz":
                            g[:, s:e].copy_(_div_by_pos_float_safe(g[:, s:e], float(bc)))
                        elif bg == "euclidean":
                            sw = math.exp(log_alpha_w + 0.5 * math.log(float(bw)))
                            if sw != 1.0:
                                g[:, s:e].copy_(_div_by_pos_float_safe(_div_by_pos_float_safe(g[:, s:e], sw), sw))
            optimizer.step()
            if euc_adam_scale is not None:
                with torch.no_grad():
                    w = model.coordinates()
                    w.copy_(_div_by_pos_float_safe(w, euc_adam_scale))
                    if model.root_concept_index is not None:
                        w[model.root_concept_index].zero_()
            if model.geometry == "lorentz":
                with torch.no_grad():
                    w = model.coordinates()
                    c_l = float(model.curvature.item())
                    if w_prev is not None:
                        if lor_adam_scale is not None:
                            lorentz_adam_post_step_(w, w_prev, 1.0, max_scaled_norm=40.0, root_idx=model.root_concept_index, unit_invariant=True)
                            w.copy_(_div_by_pos_float_safe(w, lor_adam_scale))
                            if model.root_concept_index is not None:
                                w[model.root_concept_index].zero_()
                        else:
                            lorentz_adam_post_step_(w, w_prev, c_l, max_scaled_norm=40.0, root_idx=model.root_concept_index, unit_invariant=False)
                    elif args.optimizer == "sgd":
                        w.copy_(poincare_project(w, c_l, max_scaled=40.0))
                        if model.root_concept_index is not None:
                            w[model.root_concept_index].zero_()
            elif model.geometry == "product":
                with torch.no_grad():
                    w = model.coordinates()
                    if w_prev is not None:
                        for s, e, bg, sc_b in prod_block_adam_scales:
                            blk = w[:, s:e]
                            if bg == "hyperbolic":
                                poincare_adam_post_step_(blk, w_prev[:, s:e], 1.0, max_scaled=0.985, unit_invariant=True, riemannian_grad=cfg.riemannian_grad)
                            elif bg == "lorentz":
                                lorentz_adam_post_step_(blk, w_prev[:, s:e], 1.0, max_scaled_norm=40.0, unit_invariant=True)
                            if sc_b != 1.0:
                                blk.copy_(_div_by_pos_float_safe(blk, sc_b))
                    elif args.optimizer == "sgd":
                        for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                            blk = w[:, s:e]
                            if bg == "hyperbolic":
                                blk.copy_(poincare_project(blk, bc, max_scaled=0.985))
                            elif bg == "lorentz":
                                blk.copy_(poincare_project(blk, bc, max_scaled=40.0))
                    if model.root_concept_index is not None:
                        w[model.root_concept_index].zero_()
            total += loss.detach() * len(indices)
        mean = total.item() / dataset.training_size
        if not math.isfinite(mean):
            raise FloatingPointError("Non-finite embedding loss")
        if not torch.isfinite(model.coordinates().detach()).all():
            raise FloatingPointError("Non-finite embedding coordinates after optimizer step")
        return mean

    def _ensure_safe_subdir(parent: Path, name: str) -> Path:
        sub = parent / name
        if sub.is_symlink() or (sub.exists() and not sub.is_dir()):
            raise ValueError(f"Checkpoint directory is not a regular directory: {sub}")
        sub.mkdir(exist_ok=True)
        return sub

    for directory in ("models", "eval_models"):
        _ensure_safe_subdir(stage, directory)
    eval_models_root = (stage / "eval_models").resolve()
    models_root = (stage / "models").resolve()
    state = {"burn_completed": 0, "losses": [], "rates": [], "records": [], "kept": [],
             "best_validation": -1.0, "best_epoch": None, "done": False}
    if (stage / "progress.pt").exists() or (stage / "progress.pt").is_symlink():
        state = recover(stage, model, optimizer, order, negatives, scheduler, stopper)
        if len(state["losses"]) > args.epochs:
            raise ValueError(f"Corrupt recovery checkpoint: {len(state['losses'])} recorded losses exceed args.epochs={args.epochs}")
        if state["burn_completed"] > burn_epochs:
            raise ValueError(f"Corrupt recovery checkpoint: burn_completed={state['burn_completed']} exceeds burn_epochs={burn_epochs}")
        for _, _, kept_name in state["kept"]:
            if not kept_name.endswith("-" + args.model_file):
                raise ValueError(f"Corrupt recovery checkpoint: kept entry {kept_name!r} does not match model_file {args.model_file!r}")
        for root_dir, sub_dir in ((models_root, stage / "models"), (eval_models_root, stage / "eval_models")):
            for chk_p in _checkpoints(sub_dir, args.model_file):
                try:
                    res_p = chk_p.resolve()
                except (OSError, RuntimeError) as error:
                    raise ValueError(f"Invalid recovery checkpoint entry {chk_p}: {error}") from error
                if chk_p.is_symlink() or not res_p.is_relative_to(root_dir) or not res_p.is_file():
                    raise ValueError(f"Unsafe recovery checkpoint symlink or non-regular file: {chk_p}")
        recorded = {record["epoch"]: record["loss"] for record in state["records"]}
        for path in _checkpoints(stage / "eval_models", args.model_file):
            try:
                epoch = int(path.name.split("-")[0].removeprefix("epoch_"))
            except ValueError:
                continue
            if epoch not in recorded or path != _checkpoint_path(path.parent, args, epoch, recorded[epoch]):
                path.unlink()
    losses, records = state["losses"], state["records"]
    kept = [(score, epoch, stage / "models" / name) for score, epoch, name in state["kept"]]
    def prune_checkpoints():
        keep_paths = {entry[2] for entry in kept}
        if not args.keep_eval_models:
            selected_epoch = state["best_epoch"]
            for path in _checkpoints(stage / "eval_models", args.model_file):
                if not path.name.startswith(f"epoch_{selected_epoch}-"):
                    path.unlink()
        for path in _checkpoints(stage / "models", args.model_file):
            if path not in keep_paths:
                path.unlink()
    def checkpoint():
        state["kept"] = [(score, epoch, path.name) for score, epoch, path in kept]
        save_progress(stage, model, optimizer, order, negatives, scheduler, stopper, state)
        prune_checkpoints()
    for epoch in range(state["burn_completed"] + 1, burn_epochs + 1):
        print(f"{args.geometry} burn-in {epoch}: {run_epoch():.6f}", flush=True)
        state["burn_completed"] = epoch
        if epoch == 1 or epoch == burn_epochs or epoch % args.checkpoint_interval == 0:
            checkpoint()
    if burn_epochs and not losses:
        optimizer = make_optimizer(model, args, args.learning_rate)
        scheduler = scheduler_for(optimizer)
    curvature = None if model.curvature is None else model.curvature.item()
    eligible_queries = int(np.count_nonzero(np.diff(dataset.neighbor_rows.indptr)))
    for epoch in range(len(losses) + 1, args.epochs + 1):
        if state["done"]:
            break
        if fixed_rates:
            optimizer.param_groups[0]["lr"] = fixed_rates[epoch - 1]
        state["rates"].append(optimizer.param_groups[0]["lr"])
        loss = run_epoch()
        losses.append(loss)
        save_model(model, args, stage, epoch, loss, losses, kept=kept, prune=False)
        evaluate_now = args.eval_interval and (epoch % args.eval_interval == 0 or
                                               (partition is not None and epoch in (1, args.epochs)))
        if evaluate_now:
            if partition is None:
                rank, ap = evaluate_model(model, dataset, query_limit=args.eval_queries, query_seed=args.query_seed)
                metrics = {"mean_rank": rank, "macro_average_precision": ap, "eligible_queries": eligible_queries,
                           "queries": min(eligible_queries, args.eval_queries or eligible_queries),
                           "candidates": dataset.num_nodes}
            else:
                metrics = partition.score(model, "validation")
                if metrics["macro_average_precision"] > state["best_validation"]:
                    state["best_validation"] = metrics["macro_average_precision"]
                    state["best_epoch"] = epoch
            records.append(_csv_safe_row({**vars(args), **metrics, "curvature": curvature, "epoch": epoch,
                                          "evaluation_scope": "validation" if partition else "reconstruction",
                                          "map_score": metrics["macro_average_precision"], "loss": loss}))
            if args.keep_eval_models or (partition and state["best_epoch"] == epoch):
                save_single_model(model, args, stage, epoch, loss, losses)
        if not fixed_rates and (partition is None or evaluate_now):
            criterion = -metrics["macro_average_precision"] if partition else loss
            scheduler.step(criterion)
            state["done"] = stopper.update(criterion)
        state["done"] = state["done"] or epoch == args.epochs
        print(f"{args.geometry} epoch {epoch}: {loss:.6f}", flush=True)
        if epoch == 1 or state["done"] or epoch % args.checkpoint_interval == 0:
            checkpoint()

    prune_checkpoints()
    if partition:
        best_epoch = state["best_epoch"]
        if best_epoch is None or not (1 <= best_epoch <= len(losses)):
            raise ValueError("Corrupt recovery checkpoint: missing or out-of-range best_epoch for validation selection")
        best_path = _checkpoint_path(stage / "eval_models", args, best_epoch, losses[best_epoch - 1])
    elif fixed_rates:
        best_epoch = len(losses)
        if best_epoch < 1:
            raise ValueError("Corrupt recovery checkpoint: no completed epochs for refit")
        if best_epoch not in [entry[1] for entry in kept]:
            best_path = _checkpoint_path(stage / "models", args, best_epoch, losses[-1])
            save_checkpoint(best_path, model, args, best_epoch, losses)
        else:
            best_path = next(path for _, epoch, path in kept if epoch == best_epoch)
    else:
        if not kept:
            raise ValueError("Corrupt recovery checkpoint: no saved model checkpoints in kept")
        best_epoch = kept[0][1]
        best_path = next(path for _, epoch, path in kept if epoch == best_epoch)
    if best_path.is_symlink() or not best_path.is_file() or not best_path.resolve().is_relative_to(stage.resolve()):
        raise ValueError(f"Corrupt recovery checkpoint: missing or unsafe model file {best_path}")
    selected = load_model(best_path)
    mode = "held_out_edge_selection" if partition else ("full_graph_refit" if fixed_rates else "full_graph_reconstruction")
    refs = method_references(args.training_method, args.geometry, config=cfg)
    provenance = {"training_method": args.training_method, "parent_method": spec.name, "method_family": spec.family,
                  "references": [r.to_dict() for r in refs],
                  "graph_sha256": graph_digest, "training_scope": mode, "seed": args.seed,
                  "selection_identity": selection_identity, "method_params": asdict(cfg)}
    split_counts = {}
    if partition:
        _atomic_write_npz(stage / "partitions.npz", train=partition.training, validation=partition.validation, test=partition.test)
        provenance["split_sha256"] = file_sha(stage / "partitions.npz")
        split_counts = {"training_edges": len(partition.training), "validation_edges": len(partition.validation),
                        "test_edges": len(partition.test), "best_validation_ap": state["best_validation"],
                        "test": partition.score(selected, "test"),
                        "nodes_without_training_edges": dataset.num_nodes - len(np.unique(partition.training))}
    embedding_hash = export_embedding(stage, selected, dataset.concept_ids, labels, best_epoch,
                                      graph_root_index=root, provenance=provenance, write_tsv=args.write_tsv)
    if records:
        _atomic_write_csv(stage / "eval_metrics.csv", pl.DataFrame([_csv_safe_row(r) for r in records], infer_schema_length=None))
    files = ["embedding.json", str(best_path.relative_to(stage))]
    if args.write_tsv:
        files.extend(["vec.tsv", "labels.tsv"])
    if partition:
        files.append("partitions.npz")
    if records:
        files.append("eval_metrics.csv")
    summary = {"settings": vars(args), **provenance, **split_counts, "selected_epoch": best_epoch,
               "training_loss": losses, "learning_rates": state["rates"], "nodes": dataset.num_nodes,
               "graph_edges": dataset.num_edges if not partition else sum(len(p) for p in
                              (partition.training, partition.validation, partition.test)),
               "training_edges": dataset.num_edges, "training_positives": dataset.training_size,
               "positives_without_negatives": dataset.skipped_positives, "optimizer": type(optimizer).__name__,
               "evaluation_records": records, "fit_identity": (stage / "identity").read_text(),
               "output_sha256": {"embedding.pt": embedding_hash, **{name: file_sha(stage / name) for name in files}}}
    _atomic_write_text(stage / "training.json", json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return records


def _checkpoints(folder, filename):
    return (
        path for path in folder.glob("epoch_*")
        if path.name.endswith("-" + filename) and (path.is_file() or path.is_symlink())
    )


def _checkpoint_path(folder, args, epoch, loss):
    folder.mkdir(parents=True, exist_ok=True)
    loss_str = f"{loss:.6e}" if abs(float(loss)) >= 1e15 else f"{loss:.6f}"
    return folder / f"epoch_{epoch}-loss_{loss_str}-{args.model_file}"


def _validate_checkpoint_inputs(args, epoch, average_loss):
    if (
        not isinstance(args.model_file, str) or not args.model_file
        or args.model_file in (".", "..")
        or "/" in args.model_file or "\\" in args.model_file or "\x00" in args.model_file
        or Path(args.model_file).name != args.model_file
    ):
        raise ValueError("model_file must be a safe filename")
    if (
        isinstance(epoch, (bool, np.bool_, np.timedelta64, np.datetime64))
        or str(getattr(epoch, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(epoch, (int, np.integer))
        or int(epoch) < 1
    ):
        raise ValueError(f"epoch must be a positive integer, got {epoch!r}")
    loss_f = _safe_finite_float(average_loss)
    if loss_f is None:
        raise ValueError(f"average_loss must be finite, got {average_loss!r}")
    return int(epoch), loss_f


def save_model(model, args, experiment_folder, epoch, average_loss, loss_per_epoch, *, kept=None, prune=True):
    exp_dir = Path(experiment_folder)
    if exp_dir.is_symlink() or (exp_dir.exists() and not exp_dir.is_dir()):
        raise ValueError(f"Experiment folder is not a regular directory: {exp_dir}")
    folder = exp_dir / "models"
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise ValueError(f"Checkpoint models directory is not a regular directory: {folder}")
    epoch, average_loss = _validate_checkpoint_inputs(args, epoch, average_loss)
    if (
        isinstance(args.save_top, (bool, np.bool_, np.timedelta64, np.datetime64))
        or str(getattr(args.save_top, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(args.save_top, (int, np.integer))
        or args.save_top < 1
    ):
        raise ValueError("save_top must be a positive integer")
    if kept is None:
        kept = []
        tail = "-" + args.model_file
        if folder.is_dir():
            for path in folder.glob("epoch_*-loss_*-*"):
                if path.is_symlink() or not path.is_file() or not path.name.endswith(tail):
                    continue
                prefix, sep, suffix = path.name.partition("-loss_")
                if not sep or not suffix.endswith(tail):
                    continue
                loss_str = suffix.removesuffix(tail)
                try:
                    ep_i = int(prefix.removeprefix("epoch_"))
                    ls_f = float(loss_str)
                except (ValueError, OverflowError):
                    continue
                if ep_i < 1 or not math.isfinite(ls_f):
                    continue
                kept.append((ls_f, ep_i, path))
        kept.sort()
    path = _checkpoint_path(folder, args, epoch, average_loss)
    if path.is_symlink() or path.is_dir():
        raise ValueError(f"Checkpoint path is not a regular file target: {path}")
    kept[:] = [entry for entry in kept if entry[2] != path]
    if len(kept) >= args.save_top and average_loss >= kept[-1][0]:
        return
    save_checkpoint(path, model, args, epoch, loss_per_epoch)
    kept.append((average_loss, epoch, path))
    kept.sort()
    while len(kept) > args.save_top:
        obsolete = kept.pop()[2]
        if prune:
            obsolete.unlink(missing_ok=True)


def save_single_model(model, args, experiment_folder, epoch, average_loss, loss_per_epoch):
    exp_dir = Path(experiment_folder)
    if exp_dir.is_symlink() or (exp_dir.exists() and not exp_dir.is_dir()):
        raise ValueError(f"Experiment folder is not a regular directory: {exp_dir}")
    eval_folder = exp_dir / "eval_models"
    if eval_folder.is_symlink() or (eval_folder.exists() and not eval_folder.is_dir()):
        raise ValueError(f"Checkpoint eval_models directory is not a regular directory: {eval_folder}")
    epoch, average_loss = _validate_checkpoint_inputs(args, epoch, average_loss)
    path = _checkpoint_path(eval_folder, args, epoch, average_loss)
    if path.is_symlink() or path.is_dir():
        raise ValueError(f"Evaluation checkpoint path is not a regular file target: {path}")
    models_dir = Path(experiment_folder) / "models"
    identical = models_dir / path.name
    if not models_dir.is_symlink() and not identical.is_symlink() and identical.is_file():
        publish_file(identical, path)
    else:
        save_checkpoint(path, model, args, epoch, loss_per_epoch)


def _publish(stage, destination, model_file):
    stage = Path(stage)
    destination = Path(destination)
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError(f"Stage directory is not a regular directory: {stage}")
    if destination.is_symlink() or not destination.is_dir():
        raise ValueError(f"Destination directory is not a regular directory: {destination}")
    # Phase 1: read-only validation of all stage & destination paths before any mutation
    dir_plan = []
    for name in ("models", "eval_models"):
        src_dir = stage / name
        if src_dir.is_symlink() or (src_dir.exists() and not src_dir.is_dir()):
            raise ValueError(f"Stage checkpoint directory is not a regular directory: {src_dir}")
        target = destination / name
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            raise ValueError(f"Destination checkpoint directory is not a regular directory: {target}")
        files = list(_checkpoints(src_dir, model_file)) if src_dir.is_dir() else []
        src_root = src_dir.resolve() if src_dir.is_dir() else None
        for path in files:
            if path.is_symlink() or not path.is_file() or (src_root is not None and not path.resolve().is_relative_to(src_root)):
                raise ValueError(f"Unsafe checkpoint entry in {src_dir}: {path}")
            dst_chk = target / path.name
            if dst_chk.is_symlink() or dst_chk.is_dir():
                raise ValueError(f"Destination checkpoint path is not a regular file: {dst_chk}")
        if target.is_dir():
            for old in _checkpoints(target, model_file):
                if old.is_symlink() or old.is_dir():
                    raise ValueError(f"Unsafe existing checkpoint entry in {target}: {old}")
        dir_plan.append((target, files))
    artifact_names = ("eval_metrics.csv", "partitions.npz", "labels.tsv", "vec.tsv", "embedding.pt", "embedding.json", "training.json")
    file_plan = []
    for name in artifact_names:
        path = stage / name
        dst = destination / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Stage artifact is not a regular file: {path}")
        if dst.is_symlink() or dst.is_dir():
            raise ValueError(f"Destination artifact path is not a regular file: {dst}")
        file_plan.append((name, path, dst))
    # Phase 2: apply validated mutations
    for target, files in dir_plan:
        target.mkdir(exist_ok=True)
        names = {p.name for p in files}
        for path in files:
            publish_file(path, target / path.name)
        for old in _checkpoints(target, model_file):
            if old.name not in names:
                old.unlink()
    for name, path, dst in file_plan:
        if path.is_file():
            publish_file(path, dst)
        elif name in ("eval_metrics.csv", "partitions.npz", "vec.tsv", "labels.tsv"):
            dst.unlink(missing_ok=True)
