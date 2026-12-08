import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import mkdtemp, mkstemp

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
        if stage.is_symlink() or not stage.is_dir():
            continue
        ident_path = stage / "identity"
        if ident_path.is_symlink() or not ident_path.is_file():
            continue
        try:
            saved_ident = ident_path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        if saved_ident == identity:
            for name in ("training.json", "progress.pt", "walk.model"):
                record = stage / name
                if not record.is_symlink() and record.is_file():
                    candidates.append((record.stat().st_mtime_ns, stage))
                    break
    return max(candidates)[1] if candidates else None


def new_stage(destination, identity):
    stage = Path(mkdtemp(prefix=".context-fit-", dir=destination))
    (stage / "identity").write_text(identity)
    return stage


def save_progress(stage, model, optimizer, order, negatives, scheduler, stopper, state):
    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError(f"Recovery stage is not a regular directory: {stage}")
    id_path = stage / "identity"
    if id_path.is_symlink() or not id_path.is_file():
        raise ValueError(f"Recovery identity is not a regular file: {id_path}")
    payload = {"identity": id_path.read_text(), "model": {
        key: getattr(value, "tensor", value).detach() for key, value in model.state_dict().items()},
        "optimizer": optimizer.state_dict(), "order": order.get_state(), "negatives": negatives.bit_generator.state,
        "scheduler": scheduler.state_dict(), "stopper": vars(stopper), "state": state}
    atomic_save(payload, stage / "progress.pt")


def _validate_loaded_optimizer(optimizer, *, has_rad: bool = False, label: str = "recovery checkpoint") -> None:
    """Validate param_groups and state tensors of a loaded optimizer before `.step()` executes."""
    from context.optim import ManifoldAdam, RowWiseSGD, _PoincareProjectedAdam
    from hypll.optim import RiemannianAdam, RiemannianSGD

    is_manifold_adam = isinstance(optimizer, ManifoldAdam)
    is_proj_adam = isinstance(optimizer, _PoincareProjectedAdam)
    is_riem_adam = isinstance(optimizer, RiemannianAdam)
    is_riem_sgd = isinstance(optimizer, RiemannianSGD)
    is_torch_adam = isinstance(optimizer, torch.optim.Adam)
    is_torch_sgd = isinstance(optimizer, torch.optim.SGD)
    is_rowwise_sgd = isinstance(optimizer, RowWiseSGD)

    def _is_finite_real(val) -> bool:
        if (
            isinstance(val, bool)
            or str(getattr(val, "dtype", "")) in ("bool", "torch.bool")
            or not isinstance(val, (int, float))
        ):
            return False
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError, OverflowError):
            return False

    param_to_grp = {}
    for grp in optimizer.param_groups:
        if is_torch_adam or is_riem_adam:
            req_g = ("lr", "betas", "eps", "weight_decay", "amsgrad")
        elif is_torch_sgd or is_riem_sgd:
            req_g = ("lr", "momentum", "dampening", "weight_decay", "nesterov")
        elif is_proj_adam or is_manifold_adam:
            req_g = ("lr", "betas", "eps")
        elif is_rowwise_sgd:
            req_g = ("lr",)
        else:
            req_g = ("lr",)
        for rk in req_g:
            if rk not in grp:
                raise ValueError(f"Missing required optimizer param_group key {rk!r} in {label}")
        lr_g = grp["lr"]
        if not _is_finite_real(lr_g) or not (0.0 < float(lr_g) <= 1e35):
            raise ValueError(f"Invalid optimizer learning rate {lr_g!r} in {label}")
        if "betas" in grp:
            betas_g = grp["betas"]
            if not isinstance(betas_g, (tuple, list)) or len(betas_g) != 2 or any(
                not _is_finite_real(b) or not (0.0 <= float(b) < 1.0)
                for b in betas_g
            ):
                raise ValueError(f"Invalid optimizer betas {betas_g!r} in {label}")
        if "eps" in grp:
            eps_g = grp["eps"]
            if not _is_finite_real(eps_g) or not (1e-35 <= float(eps_g) <= 1e35):
                raise ValueError(f"Invalid optimizer eps {eps_g!r} in {label}")
        for nonneg_k in ("weight_decay", "momentum", "dampening"):
            if nonneg_k in grp:
                nv = grp[nonneg_k]
                if not _is_finite_real(nv) or not (0.0 <= float(nv) <= 1e35):
                    raise ValueError(f"Invalid optimizer {nonneg_k} {nv!r} in {label}")
        for bool_k in ("amsgrad", "nesterov", "maximize", "capturable", "differentiable"):
            if bool_k in grp and type(grp[bool_k]) is not bool:
                raise ValueError(f"Invalid optimizer flag {bool_k}={grp[bool_k]!r} in {label}")
        for opt_bool_k in ("foreach", "fused"):
            if opt_bool_k in grp and grp[opt_bool_k] is not None and type(grp[opt_bool_k]) is not bool:
                raise ValueError(f"Invalid optimizer flag {opt_bool_k}={grp[opt_bool_k]!r} in {label}")
        if grp.get("foreach", False) and grp.get("differentiable", False):
            raise ValueError(f"Incompatible optimizer flags foreach=True and differentiable=True in {label}")
        grp_params = grp.get("params", ())
        dev_types = {getattr(getattr(p, "tensor", p), "device", torch.device("cpu")).type for p in grp_params}
        if grp.get("capturable", False) and any(dt not in ("cuda", "xpu", "hpu", "privateuseone", "xla") for dt in dev_types):
            raise ValueError(f"Unsupported optimizer capturable=True on device {sorted(dev_types)!r} in {label}")
        if grp.get("fused", False) and any(dt not in ("cuda", "xpu", "privateuseone") for dt in dev_types):
            raise ValueError(f"Unsupported optimizer fused=True on device {sorted(dev_types)!r} in {label}")
        if is_torch_sgd and grp["nesterov"] and (float(grp["momentum"]) <= 0.0 or float(grp["dampening"]) != 0.0):
            raise ValueError(f"Nesterov momentum requires momentum > 0 and dampening == 0 in {label}")
        if is_riem_sgd and (float(grp["momentum"]) != 0.0 or grp["nesterov"]):
            raise ValueError(f"RiemannianSGD momentum/nesterov is not supported in weights_only checkpoints ({label})")
        for p_in_g in grp_params:
            param_to_grp[p_in_g] = grp

    tensor_state_keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "r_exp_avg", "r_exp_avg_sq")
    for p_obj, st_d in optimizer.state.items():
        if not isinstance(st_d, dict):
            raise ValueError(f"Malformed optimizer state entry in {label}")
        p_t = getattr(p_obj, "tensor", p_obj)
        p_shape = tuple(p_t.shape)
        rad_shape = (p_shape[0], p_shape[1] - 1) if (has_rad and len(p_shape) == 2 and p_shape[1] >= 2) else p_shape
        row_shape = (p_shape[0], 1) if len(p_shape) == 2 else p_shape
        grp_p = param_to_grp.get(p_obj, {})
        if st_d:
            if is_riem_sgd:
                raise ValueError(f"Unexpected non-empty RiemannianSGD state in {label}")
            if is_torch_adam or is_riem_adam:
                req_keys = ("step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq") if grp_p.get("amsgrad", False) else ("step", "exp_avg", "exp_avg_sq")
                for rk in req_keys:
                    if rk not in st_d:
                        raise ValueError(f"Missing required optimizer state key {rk!r} in {label}")
            elif is_manifold_adam:
                is_plain_p = (
                    p_obj is not optimizer._emb_param
                    or len(p_shape) != 2
                    or (optimizer._geometry == "euclidean" and optimizer._euc_block_scale == 1.0 and not optimizer._has_radius)
                )
                if is_plain_p:
                    for rk in ("step", "exp_avg", "exp_avg_sq"):
                        if rk not in st_d:
                            raise ValueError(f"Missing required optimizer state key {rk!r} in {label}")
                    expected_ma_shapes = {"exp_avg": (p_shape, False), "exp_avg_sq": (p_shape, True)}
                else:
                    if "step" not in st_d:
                        raise ValueError(f"Missing required optimizer state key 'step' in {label}")
                    ma_has_rad = optimizer._has_radius and p_shape[1] >= 1
                    ma_coord_w = p_shape[1] - 1 if ma_has_rad else p_shape[1]
                    ma_blocks = optimizer._blocks(ma_coord_w) if ma_coord_w > 0 else []
                    expected_ma_shapes = {}
                    for b_idx, ((s_b, e_b), _, _, _) in enumerate(ma_blocks):
                        if e_b > s_b:
                            blk_sh = (p_shape[0], e_b - s_b)
                            expected_ma_shapes[f"m_{b_idx}"] = (blk_sh, False)
                            expected_ma_shapes[f"v_{b_idx}"] = (blk_sh, True)
                    if ma_has_rad:
                        expected_ma_shapes["r_exp_avg"] = ((p_shape[0], 1), False)
                        expected_ma_shapes["r_exp_avg_sq"] = ((p_shape[0], 1), True)
                    for rk in expected_ma_shapes:
                        if rk not in st_d:
                            raise ValueError(f"Missing required ManifoldAdam state key {rk!r} in {label}")
                for ma_k, (ma_sh, nonneg) in expected_ma_shapes.items():
                    sv_ma = st_d[ma_k]
                    if (
                        not isinstance(sv_ma, torch.Tensor)
                        or sv_ma.layout != torch.strided
                        or not sv_ma.is_contiguous()
                        or not sv_ma.is_floating_point()
                        or not torch.isfinite(sv_ma).all()
                        or tuple(sv_ma.shape) != ma_sh
                        or (nonneg and (sv_ma < 0).any())
                    ):
                        raise ValueError(f"Invalid ManifoldAdam state tensor {ma_k!r} in {label}")
            elif is_proj_adam:
                req_keys = (
                    ("step", "exp_avg", "exp_avg_sq", "r_exp_avg", "r_exp_avg_sq")
                    if (has_rad and len(p_shape) == 2 and p_shape[1] >= 2)
                    else ("step", "exp_avg", "exp_avg_sq")
                )
                for rk in req_keys:
                    if rk not in st_d:
                        raise ValueError(f"Missing required optimizer state key {rk!r} in {label}")
        for sk, sv in st_d.items():
            if sk in tensor_state_keys:
                if sk == "momentum_buffer" and sv is None and is_torch_sgd:
                    continue
                if not isinstance(sv, torch.Tensor):
                    raise ValueError(f"Optimizer state {sk!r} must be a Tensor in {label}, got {type(sv).__name__}")
                if sv.layout != torch.strided or not sv.is_contiguous():
                    raise ValueError(f"Optimizer state tensor {sk!r} must be dense contiguous strided in {label}")
                if not sv.is_floating_point() or not torch.isfinite(sv).all():
                    raise ValueError(f"Invalid optimizer state tensor {sk!r} in {label}")
                if sk == "exp_avg":
                    exp_shape = rad_shape if (is_proj_adam and has_rad) else p_shape
                    if tuple(sv.shape) != exp_shape:
                        raise ValueError(f"Optimizer state tensor {sk!r} shape mismatch in {label}")
                elif sk == "momentum_buffer":
                    if tuple(sv.shape) != p_shape:
                        raise ValueError(f"Optimizer state tensor {sk!r} shape mismatch in {label}")
                elif sk in ("exp_avg_sq", "max_exp_avg_sq"):
                    exp_sq_shape = row_shape if is_proj_adam else p_shape
                    if tuple(sv.shape) != exp_sq_shape or (sv < 0).any():
                        raise ValueError(f"Invalid optimizer second moment {sk!r} in {label}")
                elif sk in ("r_exp_avg", "r_exp_avg_sq"):
                    if tuple(sv.shape) != row_shape or (sk == "r_exp_avg_sq" and (sv < 0).any()):
                        raise ValueError(f"Invalid optimizer disk state {sk!r} in {label}")
            elif sk == "step":
                if isinstance(sv, torch.Tensor):
                    valid_step_dtypes = (torch.float32, torch.float64) if is_torch_adam else (torch.int64, torch.float32, torch.float64)
                    if (
                        sv.layout != torch.strided
                        or not sv.is_contiguous()
                        or sv.ndim != 0
                        or sv.dtype not in valid_step_dtypes
                        or not torch.isfinite(sv).all()
                        or not (0.0 <= float(sv.item()) <= 1e15)
                    ):
                        raise ValueError(f"Invalid optimizer step tensor in {label}")
                    if is_torch_adam and not grp_p.get("capturable", False) and not grp_p.get("fused", False) and sv.device.type != "cpu":
                        raise ValueError(f"Invalid optimizer step tensor device in {label}")
                else:
                    if is_torch_adam or not _is_finite_real(sv) or not (0.0 <= float(sv) <= 1e15) or float(sv) != int(sv):
                        raise ValueError(f"Invalid optimizer step value in {label}")
            elif isinstance(sv, torch.Tensor):
                if sv.layout != torch.strided or not sv.is_contiguous() or sv.is_complex() or sv.dtype == torch.bool or not torch.isfinite(sv).all():
                    raise ValueError(f"Invalid optimizer state tensor {sk!r} in {label}")


def recover(stage, model, optimizer, order, negatives, scheduler, stopper):
    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError(f"Recovery stage is not a regular directory: {stage}")
    prog_path = stage / "progress.pt"
    if prog_path.is_symlink() or not prog_path.is_file():
        raise ValueError(f"Recovery checkpoint is not a regular file: {prog_path}")
    id_path = stage / "identity"
    if id_path.is_symlink() or not id_path.is_file():
        raise ValueError(f"Recovery identity is not a regular file: {id_path}")
    try:
        saved = torch.load(prog_path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Corrupt recovery checkpoint {prog_path}: {error}") from error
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
        from context.eval import _check_points

        expected_c = float(model.curvature.item()) if getattr(model, "curvature", None) is not None else None
        if not isinstance(saved["model"], dict) or not isinstance(saved["optimizer"], dict):
            raise ValueError("Malformed model or optimizer payload in recovery checkpoint")
        for mk, mv in saved["model"].items():
            if not isinstance(mv, torch.Tensor) or mv.layout != torch.strided or mv.is_complex() or mv.dtype == torch.bool or not torch.isfinite(mv).all():
                raise ValueError(f"Invalid model tensor {mk!r} in recovery checkpoint")
        model.load_state_dict(saved["model"])
        for p_or_b in list(model.parameters()) + list(model.buffers()):
            raw_t = getattr(p_or_b, "tensor", p_or_b)
            if raw_t.is_complex() or raw_t.dtype == torch.bool or not torch.isfinite(raw_t).all():
                raise ValueError("Non-finite or invalid model parameters/buffers in recovery checkpoint")
        if expected_c is not None:
            loaded_c = float(model.curvature.item())
            if not math.isfinite(loaded_c) or loaded_c <= 0 or not math.isclose(loaded_c, expected_c, rel_tol=1e-6, abs_tol=0.0):
                raise ValueError(f"Model curvature drift/corruption in recovery checkpoint: {loaded_c!r} vs {expected_c!r}")
        coords_r = model.coordinates().detach()
        has_rad = bool(getattr(model, "has_radius_column", False))
        if model.geometry in ("hyperbolic", "lorentz"):
            _check_points(coords_r, float(model.curvature.item()), geometry=model.geometry, has_radius_column=has_rad)
        elif model.geometry == "euclidean":
            if has_rad and (coords_r[:, -1] <= 0).any():
                raise ValueError("Non-positive disk radii in recovery checkpoint")
        elif model.geometry == "product":
            blk_coords = coords_r[:, :-1] if has_rad else coords_r
            if has_rad and (coords_r[:, -1] <= 0).any():
                raise ValueError("Non-positive disk radii in recovery checkpoint")
            for (s, e), bg, bc in zip(model.block_slices, model.block_geoms, model.block_curvatures):
                if bg in ("hyperbolic", "lorentz"):
                    _check_points(blk_coords[:, s:e], float(bc), geometry=bg)
        root_idx = getattr(model, "root_concept_index", None)
        if root_idx is not None:
            r_row = coords_r[root_idx, :-1] if has_rad else coords_r[root_idx]
            if torch.count_nonzero(r_row):
                raise ValueError("Anchored root coordinate moved in recovery checkpoint")
        optimizer.load_state_dict(saved["optimizer"])
        _validate_loaded_optimizer(optimizer, has_rad=has_rad, label="recovery checkpoint")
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
            if (
                not isinstance(ll, list)
                or len(ll) != len(optimizer.param_groups)
                or not all(
                    not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0
                    for v in ll
                )
            ):
                raise TypeError("scheduler state '_last_lr' must match optimizer param_groups with finite positive numbers")
        if "mode" in sched_state and sched_state["mode"] not in ("min", "max"):
            raise TypeError("scheduler state 'mode' must be 'min' or 'max'")
        if "threshold_mode" in sched_state and sched_state["threshold_mode"] not in ("rel", "abs"):
            raise TypeError("scheduler state 'threshold_mode' must be 'rel' or 'abs'")
        scheduler.load_state_dict({k: sched_state[k] for k in sched_state if k in allowed_sched})
        stopper_state = saved["stopper"]
        if not isinstance(stopper_state, dict):
            raise TypeError("stopper state must be a dict")
        if "patience" not in stopper_state or type(stopper_state["patience"]) is not int or stopper_state["patience"] < 1:
            raise TypeError("stopper field 'patience' must be a positive int")
        if "counter" not in stopper_state or type(stopper_state["counter"]) is not int or stopper_state["counter"] < 0:
            raise TypeError("stopper field 'counter' must be a non-negative int")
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

    def _is_finite_num(val) -> bool:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False
        try:
            return math.isfinite(float(val))
        except (TypeError, ValueError, OverflowError):
            return False

    def _safe_record_entry(r, max_epoch: int) -> bool:
        if (
            not isinstance(r, dict)
            or "epoch" not in r or not (r["epoch"] is None or (type(r["epoch"]) is int and 1 <= r["epoch"] <= max_epoch))
            or "loss" not in r or not _is_finite_num(r["loss"])
        ):
            return False
        for rk, rv in r.items():
            if not isinstance(rk, str):
                return False
            if rv is None or isinstance(rv, (bool, str)):
                continue
            if isinstance(rv, int):
                if abs(rv) > (1 << 63) - 1:
                    return False
                continue
            if isinstance(rv, float):
                if not math.isfinite(rv):
                    return False
                continue
            return False
        return True

    def _safe_kept_entry(item, max_epoch: int) -> bool:
        if not (
            isinstance(item, (list, tuple)) and len(item) == 3
            and _is_finite_num(item[0])
            and type(item[1]) is int and 1 <= item[1] <= max_epoch
            and isinstance(item[2], str) and item[2]
            and item[2].startswith(f"epoch_{item[1]}-")
            and item[2] not in (".", "..")
            and "/" not in item[2] and "\\" not in item[2] and "\x00" not in item[2]
            and Path(item[2]).name == item[2]
        ):
            return False
        try:
            entry_path = stage / "models" / item[2]
            if (stage / "models").is_symlink() or entry_path.is_symlink():
                return False
            resolved = entry_path.resolve()
            return resolved.is_relative_to(models_root) and resolved.is_file()
        except (OSError, RuntimeError):
            return False

    n_losses = len(st["losses"]) if isinstance(st["losses"], list) else 0
    if (
        type(st["burn_completed"]) is not int or st["burn_completed"] < 0
        or type(st["done"]) is not bool
        or not isinstance(st["losses"], list)
        or not all(_is_finite_num(x) for x in st["losses"])
        or not isinstance(st["rates"], list)
        or len(st["rates"]) != n_losses
        or not all(_is_finite_num(x) and float(x) > 0 for x in st["rates"])
        or not isinstance(st["records"], list)
        or not all(_safe_record_entry(r, n_losses) for r in st["records"])
        or not isinstance(st["kept"], list)
        or not all(_safe_kept_entry(item, n_losses) for item in st["kept"])
        or len({item[1] for item in st["kept"]}) != len(st["kept"])
        or len({item[2] for item in st["kept"]}) != len(st["kept"])
        or any(float(st["kept"][i][0]) > float(st["kept"][i + 1][0]) for i in range(len(st["kept"]) - 1))
        or not _is_finite_num(st["best_validation"])
        or (st["best_epoch"] is not None and (type(st["best_epoch"]) is not int or not (1 <= st["best_epoch"] <= n_losses)))
        or (st["done"] and (not st["losses"] or (not st["kept"] and st["best_epoch"] is None)))
    ):
        raise ValueError("Corrupt recovery checkpoint state")
    return st


def publish_file(source, destination):
    src = Path(source)
    if src.is_symlink() or not src.is_file():
        raise ValueError(f"Cannot publish non-regular file or symlink: {source}")
    destination = Path(destination)
    if destination.is_symlink() or destination.is_dir():
        raise ValueError(f"Cannot publish to symlink or directory destination: {destination}")
    fd, tmp_name = mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    temporary = Path(tmp_name)
    try:
        with src.open("rb") as inp, os.fdopen(fd, "wb") as out:
            fd = -1
            shutil.copyfileobj(inp, out, length=1024 * 1024)
        temporary.replace(destination)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)
        raise


def completed_records(destination, identity):
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError(f"Output directory cannot be a symlink: {destination}")
    summary = destination / "training.json"
    if summary.is_symlink() or (summary.exists() and not summary.is_file()):
        raise ValueError(f"Training summary is not a regular file: {summary}")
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
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid artifact path outside output directory: {name!r}")
        cur_p = destination
        for part in rel.parts:
            cur_p = cur_p / part
            if cur_p.is_symlink():
                raise ValueError(f"Invalid symlinked artifact or directory in output directory: {name!r}")
        raw_target = cur_p
        target = raw_target.resolve()
        if target == dest_root or not target.is_relative_to(dest_root):
            raise ValueError(f"Invalid artifact path outside output directory: {name!r}")
        if not target.is_file() or file_sha(target) != expected:
            raise ValueError(f"Completed artifact has changed: {name}")
    return record["evaluation_records"]
