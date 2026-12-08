import math

import numpy as np
import torch
from hypll.optim import RiemannianAdam, RiemannianSGD

from context.methods import normalize_geometry
from context.model import (
    _cast_back_lowp,
    _check_curvature,
    _clamp_lowp_open_ball,
    _div_by_pos_float_safe,
    _is_bool,
    _is_complex,
    _is_temporal,
    poincare_euc_to_tangent,
    poincare_expmap,
    poincare_project,
    safe_clamp_max,
    safe_clamp_min,
    validate_product_spec,
)


def _check_opt_float(val, name: str, *, allow_zero: bool = True, upper: float | None = None, strict_upper: bool = False) -> float:
    if val is None or _is_bool(val) or _is_complex(val) or _is_temporal(val) or getattr(val, "ndim", 0) != 0:
        raise ValueError(f"{name} must be a finite real scalar, got {val!r}")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real scalar, got {val!r}") from error
    if not math.isfinite(out) or (out < 0.0 if allow_zero else out <= 0.0):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}, got {val!r}")
    if upper is not None and (out >= upper if strict_upper else out > upper):
        raise ValueError(f"{name} out of range, got {val!r}")
    return out


def _check_opt_betas(betas) -> tuple[float, float]:
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise ValueError(f"betas must be a 2-tuple of floats in [0, 1), got {betas!r}")
    return (
        _check_opt_float(betas[0], "betas[0]", allow_zero=True, upper=1.0, strict_upper=True),
        _check_opt_float(betas[1], "betas[1]", allow_zero=True, upper=1.0, strict_upper=True),
    )


class RowWiseSGD(torch.optim.Optimizer):
    def __init__(self, model, lr, *, curvature_damp: bool = False):
        lr_f = _check_opt_float(lr, "lr", allow_zero=True)
        self.geometry = getattr(model, "geometry", "hyperbolic" if model.curvature is not None else "euclidean")
        self.curvature = model.curvature if self.geometry == "hyperbolic" else None
        self.has_radius_column = bool(getattr(model, "has_radius_column", False))
        self._root_idx = getattr(model, "root_concept_index", None)
        self._curvature_damp = bool(curvature_damp)
        super().__init__([model.coordinates()], {"lr": lr_f})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        c_val = float(self.curvature.item()) if self.curvature is not None else None
        damp = max(1.0, c_val) if (self._curvature_damp and c_val is not None) else 1.0
        for group in self.param_groups:
            weights, = group["params"]
            if weights.grad is None:
                continue
            lr = group["lr"]
            is_lowp = weights.dtype in (torch.float16, torch.bfloat16)
            comp_dt = torch.float32 if is_lowp else weights.dtype

            def _poincare_step(pts: torch.Tensor, grad_v: torch.Tensor) -> torch.Tensor:
                if damp > 1.0 or is_lowp:
                    pts_c = pts.to(comp_dt)
                    g_c = grad_v.to(comp_dt)
                    tan = poincare_euc_to_tangent(pts_c, g_c, c_val)
                    if damp > 1.0:
                        tan = _div_by_pos_float_safe(tan, damp)
                    out_c = poincare_expmap(pts_c, tan, c_val, step_scale=-lr)
                    out_t = _cast_back_lowp(out_c, weights.dtype)
                    return _clamp_lowp_open_ball(out_t, c_val) if is_lowp else out_t
                tan = poincare_euc_to_tangent(pts, grad_v, c_val)
                return poincare_expmap(pts, tan, c_val, step_scale=-lr)

            if weights.grad.is_sparse:
                gradient = weights.grad.coalesce()
                rows = gradient.indices()[0]
                values = gradient.values()
                if c_val is None:
                    if is_lowp:
                        cur = weights.index_select(0, rows).float()
                        upd = cur - float(lr) * values.float()
                        weights.index_copy_(0, rows, _cast_back_lowp(upd, weights.dtype))
                    else:
                        weights.index_add_(0, rows, values, alpha=-lr)
                elif self.has_radius_column:
                    points = weights.index_select(0, rows)
                    c_pts, r_pts = points[:, :-1], points[:, -1:]
                    c_val_g, r_val_g = values[:, :-1], values[:, -1:]
                    r_upd = _cast_back_lowp(r_pts.float() - float(lr) * r_val_g.float(), weights.dtype) if is_lowp else (r_pts - lr * r_val_g)
                    updated = torch.cat([_poincare_step(c_pts, c_val_g), r_upd], dim=-1)
                    weights.index_copy_(0, rows, updated)
                else:
                    points = weights.index_select(0, rows)
                    weights.index_copy_(0, rows, _poincare_step(points, values))
            else:
                values = weights.grad
                if c_val is None:
                    if is_lowp:
                        weights.copy_(_cast_back_lowp(weights.float() - float(lr) * values.float(), weights.dtype))
                    else:
                        weights.add_(values, alpha=-lr)
                elif self.has_radius_column:
                    c_pts, r_pts = weights[:, :-1], weights[:, -1:]
                    c_val_g, r_val_g = values[:, :-1], values[:, -1:]
                    weights[:, :-1].copy_(_poincare_step(c_pts, c_val_g))
                    r_upd = _cast_back_lowp(r_pts.float() - float(lr) * r_val_g.float(), weights.dtype) if is_lowp else (r_pts - lr * r_val_g)
                    weights[:, -1:].copy_(r_upd)
                else:
                    weights.copy_(_poincare_step(weights, values))
            if self._root_idx is not None:
                if self.has_radius_column:
                    weights[self._root_idx, :-1].zero_()
                else:
                    weights[self._root_idx].zero_()
        return loss


@torch.no_grad()
def poincare_adam_post_step_(
    x_cur: torch.Tensor,
    x_prev: torch.Tensor,
    c: float,
    max_scaled: float = 0.995,
    root_idx: int | None = None,
    *,
    unit_invariant: bool = True,
    riemannian_grad: bool = True,
) -> None:
    """Apply Poincaré retraction from an Adam displacement (x_cur - x_prev) with safe curvature scaling."""
    orig_dtype = x_cur.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    xp = x_prev.to(comp_dtype)
    delta_e = x_cur.to(comp_dtype) - xp
    sqrt_c = math.sqrt(c)
    scale_div = sqrt_c if unit_invariant else max(1.0, sqrt_c)
    max_step = 1e140 if comp_dtype == torch.float64 else 1e30
    delta_s = _cap_row_grad(delta_e, 1.0 / scale_div, max_step)
    if riemannian_grad:
        xp_proj = poincare_project(xp, c, max_scaled=max_scaled)
        u2 = safe_clamp_max((sqrt_c * xp_proj).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
        v = (0.5 * (1.0 - u2)) * delta_s
        x_new = poincare_project(poincare_expmap(xp_proj, v, c, max_scaled=max_scaled), c, max_scaled=max_scaled)
    else:
        xp_proj = poincare_project(xp, c, max_scaled=max_scaled)
        u_new = poincare_project(sqrt_c * xp_proj + _cap_row_grad(delta_e, sqrt_c / scale_div, 1e10), 1.0, max_scaled=max_scaled)
        x_new = u_new / sqrt_c
    if root_idx is not None:
        x_new[root_idx].zero_()
    res = _cast_back_lowp(x_new, orig_dtype)
    if orig_dtype in (torch.float16, torch.bfloat16) and float(max_scaled) < 1.0:
        res = _clamp_lowp_open_ball(res, c)
    x_cur.copy_(res)


@torch.no_grad()
def lorentz_adam_post_step_(
    z_cur: torch.Tensor,
    z_prev: torch.Tensor,
    c: float,
    max_scaled_norm: float | None = None,
    root_idx: int | None = None,
    *,
    unit_invariant: bool = True,
) -> None:
    """Apply curvature-scaled Lorentz coordinate step from an Adam displacement."""
    orig_dtype = z_cur.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    zp = z_prev.to(comp_dtype)
    delta_e = z_cur.to(comp_dtype) - zp
    sqrt_c = math.sqrt(c)
    scale_div = sqrt_c if unit_invariant else max(1.0, sqrt_c)
    max_step = 1e140 if comp_dtype == torch.float64 else 1e30
    if max_scaled_norm is not None:
        zp_proj = poincare_project(zp, c, max_scaled=float(max_scaled_norm))
        u_new = poincare_project(
            sqrt_c * zp_proj + _cap_row_grad(delta_e, sqrt_c / scale_div, 1e10),
            1.0,
            max_scaled=float(max_scaled_norm),
        )
        z_new = u_new / sqrt_c
    else:
        z_new = zp + _cap_row_grad(delta_e, 1.0 / scale_div, max_step)
    if root_idx is not None:
        z_new[root_idx].zero_()
    z_cur.copy_(_cast_back_lowp(z_new, orig_dtype))


def _ensure_state_tensor(state: dict, key: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    t = state.get(key)
    if t is None:
        t = torch.zeros(shape, dtype=dtype, device=device)
        state[key] = t
    elif t.dtype != dtype or t.device != device:
        if device.type != "mps":
            t = t.to(device=device).to(dtype=dtype)
        else:
            t = t.to(dtype=dtype).to(device=device)
        state[key] = t
    return t


def _restore_lowp_state_dict(opt: torch.optim.Optimizer, state_dict: dict) -> None:
    """Load optimizer state_dict while preserving float32 moment precision for float16/bfloat16 parameters
    and safely moving MPS state tensors to CPU before CPU float64 casting."""
    raw_state = state_dict.get("state", {})
    raw_entries = [
        (pid, {k: v for k, v in s.items()})
        for pid, s in raw_state.items()
        if isinstance(s, dict)
    ] if isinstance(raw_state, dict) else []
    saved_groups = list(state_dict.get("param_groups", ())) if isinstance(state_dict.get("param_groups"), list) else []
    needs_cpu_staging = any(
        p.device.type != "mps" for g in opt.param_groups for p in g["params"]
    )
    load_sd = state_dict
    if needs_cpu_staging and isinstance(raw_state, dict):
        staged_state = {}
        any_mps = False
        for pid, s in raw_state.items():
            if isinstance(s, dict):
                new_s = {}
                for k, v in s.items():
                    if isinstance(v, torch.Tensor) and v.device.type == "mps":
                        new_s[k] = v.detach().to(device="cpu")
                        any_mps = True
                    else:
                        new_s[k] = v
                staged_state[pid] = new_s
            else:
                staged_state[pid] = s
        if any_mps:
            load_sd = dict(state_dict)
            load_sd["state"] = staged_state
    torch.optim.Optimizer.load_state_dict(opt, load_sd)
    id_to_param = {}
    for sg, cg in zip(saved_groups, opt.param_groups):
        if isinstance(sg, dict):
            for pid, p in zip(sg.get("params", ()), cg["params"]):
                id_to_param[pid] = p
    for pid, saved in raw_entries:
        p = id_to_param.get(pid)
        if p is None or p.dtype not in (torch.float16, torch.bfloat16):
            continue
        cur_state = opt.state.get(p)
        if not isinstance(cur_state, dict):
            continue
        for k, v in saved.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point() and k in cur_state:
                if p.device.type != "mps":
                    cur_state[k] = v.detach().clone().to(device=p.device).to(dtype=torch.float32)
                else:
                    cur_state[k] = v.detach().clone().to(dtype=torch.float32).to(device=p.device)


def _div_row_safe(x: torch.Tensor, divisor: float, max_out: float, *, log_divisor: float | None = None) -> torch.Tensor:
    """Compute x / divisor without float32/MPS overflow or Metal FTZ (handles arbitrary positive scale/log_divisor)."""
    if log_divisor is None:
        if not math.isfinite(divisor) or divisor <= 0.0:
            raise ValueError(f"divisor must be finite and positive, got {divisor!r}")
        if divisor == 1.0 or x.numel() == 0:
            return _cap_row_grad(x, 1.0, max_out)
        log_d = math.log(divisor)
    else:
        if not math.isfinite(log_divisor):
            raise ValueError(f"log_divisor must be finite, got {log_divisor!r}")
        if log_divisor == 0.0 or x.numel() == 0:
            return _cap_row_grad(x, 1.0, max_out)
        log_d = float(log_divisor)
    fmax = float(torch.finfo(x.dtype).max)
    step = fmax * 0.25
    log_step = math.log(step)
    if log_d > 0.0:
        if log_d > 2.2 * math.log(fmax):
            return torch.where(torch.isfinite(x), torch.zeros_like(x), x)
        out = x
        rem = log_d
        while rem > log_step:
            out = torch.where(torch.isfinite(out), out / step, out)
            rem -= log_step
        last_d = math.exp(rem)
        out = torch.where(torch.isfinite(out), out / last_d, out)
        return _cap_row_grad(out, 1.0, max_out)
    out = x
    rem = -log_d
    for _ in range(12):
        if rem <= log_step:
            break
        out = _cap_row_grad(out, step, max_out)
        rem -= log_step
    last_m = step if rem > log_step else math.exp(rem)
    return _cap_row_grad(out, last_m, max_out)


def _cap_row_grad(g: torch.Tensor, inv_scale: float, max_g: float) -> torch.Tensor:
    """Scale gradient by inv_scale without overflow, capping per-row max-abs at max_g while isolating non-finite rows."""
    if g.numel() == 0:
        return g
    if g.ndim >= 2:
        fin_mask = torch.isfinite(g).all(dim=-1, keepdim=True)
        g_fin = torch.where(fin_mask, g, torch.zeros_like(g))
        g_scale = g_fin.abs().amax(dim=-1, keepdim=True)
    else:
        fin_mask = torch.isfinite(g)
        g_fin = torch.where(fin_mask, g, torch.zeros_like(g))
        g_scale = g_fin.abs()
    if inv_scale >= 1.0:
        too_big = g_scale > (max_g / inv_scale)
    else:
        too_big = (g_scale * inv_scale) > max_g
    safe_gs = torch.where(too_big, g_scale, torch.ones_like(g_scale))
    scaled = torch.where(too_big, (g_fin / safe_gs) * max_g, g_fin * inv_scale)
    return torch.where(fin_mask, scaled, g)


def _safe_clip_grad(g: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Branchless overflow-free global grad norm clip that isolates non-finite rows/elements."""
    if g.numel() == 0:
        return g
    if g.ndim >= 2:
        fin_mask = torch.isfinite(g).all(dim=-1, keepdim=True)
    else:
        fin_mask = torch.isfinite(g)
    g_fin = torch.where(fin_mask, g, torch.zeros_like(g))
    g_max = g_fin.abs().amax()
    nz = g_max > 0
    safe_max = torch.where(nz, g_max, torch.ones_like(g_max))
    g_unit = g_fin / safe_max
    norm_s = torch.linalg.vector_norm(g_unit)
    safe_ns = safe_clamp_min(norm_s, 1e-30)
    exceeds = nz & (safe_max > (max_norm / safe_ns))
    clipped = torch.where(exceeds, g_unit * (max_norm / safe_ns), g_fin)
    return torch.where(fin_mask, clipped, g)


class _PoincareProjectedAdam(torch.optim.Optimizer):
    """True MPS-, f16-, and curvature-safe Riemannian Adam on B_c^d (plain or disk [center, radius])."""

    def __init__(
        self,
        model,
        lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        *,
        has_radius_column: bool = False,
        curvature_damp: bool = False,
    ):
        lr_f = _check_opt_float(lr, "lr", allow_zero=True)
        betas_t = _check_opt_betas(betas)
        eps_f = _check_opt_float(eps, "eps", allow_zero=False)
        self._curvature = model.curvature
        self._root_idx = getattr(model, "root_concept_index", None)
        self._has_radius = bool(has_radius_column)
        self._curvature_damp = bool(curvature_damp)
        super().__init__([model.coordinates()], {"lr": lr_f, "betas": betas_t, "eps": eps_f})

    def load_state_dict(self, state_dict):
        _restore_lowp_state_dict(self, state_dict)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        c = float(self._curvature.item())
        sqrt_c = math.sqrt(c)
        damp = max(1.0, sqrt_c) if self._curvature_damp else 1.0
        for group in self.param_groups:
            lr = float(group["lr"])
            eff_lr = lr / damp
            beta1, beta2 = group.get("betas", (0.9, 0.999))
            eps = float(group.get("eps", 1e-8))
            for p in group["params"]:
                if p.grad is None or p.ndim != 2 or p.shape[1] == 0:
                    continue
                g_full = p.grad.to_dense() if p.grad.is_sparse else p.grad
                has_rad = self._has_radius and p.shape[1] >= 1
                x = p.data[:, :-1] if has_rad else p.data
                g_x = g_full[:, :-1] if has_rad else g_full
                if x.shape[1] == 0 and not has_rad:
                    continue
                comp_dtype = torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype
                max_g = 1e140 if comp_dtype == torch.float64 else 1e18
                step_cap = 1e140 if comp_dtype == torch.float64 else 1e30
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                step_i = state["step"]
                bc1 = 1.0 - beta1 ** step_i
                bc2 = 1.0 - beta2 ** step_i
                if x.shape[1] > 0:
                    x_c = x.to(comp_dtype)
                    g_c = g_x.to(comp_dtype)
                    exp_avg = _ensure_state_tensor(state, "exp_avg", x_c.shape, comp_dtype, x_c.device)
                    exp_avg_sq = _ensure_state_tensor(state, "exp_avg_sq", (x_c.shape[0], 1), comp_dtype, x_c.device)
                    x_proj = poincare_project(x_c, c)
                    u2 = safe_clamp_max((sqrt_c * x_proj).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
                    inv_lambda = 0.5 * (1.0 - u2)
                    g_r_raw = inv_lambda * g_c
                    # Prevent inner_g = ||g_r_raw||^2 from overflowing float32 at huge gradients / c=1e38
                    fin_r = torch.isfinite(g_r_raw).all(dim=-1, keepdim=True)
                    r_scale = torch.where(fin_r, g_r_raw, torch.zeros_like(g_r_raw)).abs().amax(dim=-1, keepdim=True)
                    row_cap = max_g / math.sqrt(max(1, x_c.shape[1]))
                    over = fin_r & (r_scale > row_cap)
                    if over.any():
                        safe_rs = torch.where(over, r_scale, torch.ones_like(r_scale))
                        factor = torch.where(over, row_cap / safe_rs, torch.ones_like(r_scale))
                        g_c = g_c * factor
                        g_r_raw = g_r_raw * factor
                    g_r = inv_lambda * g_r_raw
                    exp_avg.mul_(beta1).add_(g_r, alpha=1.0 - beta1)
                    inner_g = g_r_raw.square().sum(dim=-1, keepdim=True)
                    exp_avg_sq.mul_(beta2).add_(inner_g, alpha=1.0 - beta2)
                    denom = (exp_avg_sq / bc2).sqrt().add_(eps)
                    direction = (exp_avg / bc1) / denom
                    if eff_lr != 0.0:
                        x_new = poincare_expmap(x_proj, direction, c, step_scale=-eff_lr)
                    else:
                        x_new = x_proj
                    u2_new = safe_clamp_max((sqrt_c * x_new).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
                    inv_lambda_new = 0.5 * (1.0 - u2_new)
                    exp_avg.mul_(inv_lambda_new / inv_lambda)
                    if self._root_idx is not None:
                        x_new[self._root_idx].zero_()
                        exp_avg[self._root_idx].zero_()
                    x_res = _cast_back_lowp(x_new, p.dtype)
                    if p.dtype in (torch.float16, torch.bfloat16):
                        x_res = _clamp_lowp_open_ball(x_res, c)
                    x.copy_(x_res)
                if has_rad:
                    r_m = _ensure_state_tensor(state, "r_exp_avg", (p.shape[0], 1), comp_dtype, p.device)
                    r_v = _ensure_state_tensor(state, "r_exp_avg_sq", (p.shape[0], 1), comp_dtype, p.device)
                    r_c = p.data[:, -1:].to(comp_dtype)
                    gr_c = _cap_row_grad(g_full[:, -1:].to(comp_dtype), 1.0, max_g)
                    r_m.mul_(beta1).add_(gr_c, alpha=1.0 - beta1)
                    r_v.mul_(beta2).add_(gr_c.square(), alpha=1.0 - beta2)
                    r_delta = (r_m / bc1) / ((r_v / bc2).sqrt().add_(eps))
                    r_step = _cap_row_grad(r_delta, min(abs(lr), step_cap), step_cap) * (1.0 if lr >= 0.0 else -1.0)
                    r_new = r_c - r_step
                    p.data[:, -1:].copy_(_cast_back_lowp(r_new, p.dtype))
        return loss


class ManifoldAdam(torch.optim.Optimizer):
    """Curvature-invariant dimensionless Adam for SOTA & Hydra+ trainers across c in [1e-30, 1e30].

    Curved blocks (Poincare / Lorentz, single or product) update in dimensionless unit-curvature
    coordinates u = sqrt(c) * x with scaled gradients g_u = g / sqrt(c), completely eliminating
    float32 ULP absorption at tiny curvatures (c <= 1e-12) and boundary collapse at huge curvatures.
    """

    def __init__(
        self,
        embedding_param: torch.nn.Parameter,
        extra_params=(),
        *,
        lr: float = 1e-2,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        geometry: str = "euclidean",
        curvature: float | None = None,
        prod_spec=None,
        riemannian_grad: bool = True,
        max_poincare_scaled: float = 0.985,
        max_lorentz_scaled: float | None = None,
        root_idx: int | None = None,
        clip_grad_norm: float | None = 2.0,
        euc_block_scale: float = 1.0,
        has_radius_column: bool = False,
    ):
        geom_n = normalize_geometry(geometry)
        if geom_n not in ("euclidean", "hyperbolic", "lorentz", "product"):
            raise ValueError(f"Unsupported ManifoldAdam geometry {geometry!r}")
        check_dtype = torch.float32 if embedding_param.dtype in (torch.float16, torch.bfloat16) else embedding_param.dtype
        if geom_n in ("hyperbolic", "lorentz"):
            curv_val = 1.0 if curvature is None else _check_curvature(curvature, dtype=check_dtype)
        else:
            curv_val = None
        if geom_n == "product" and prod_spec is None:
            raise ValueError("ManifoldAdam with geometry='product' requires prod_spec")
        lr_f = _check_opt_float(lr, "lr", allow_zero=True)
        betas_t = _check_opt_betas(betas)
        eps_f = _check_opt_float(eps, "eps", allow_zero=False)
        if prod_spec is not None:
            if not isinstance(prod_spec, (list, tuple)) or len(prod_spec) != 4:
                raise ValueError("ManifoldAdam prod_spec must be a 4-tuple (slices, geoms, curvs, weights)")
            coord_w = embedding_param.shape[1] - (1 if has_radius_column else 0) if embedding_param.ndim == 2 else 0
            slices, bgeoms, bcurvs, bweights = validate_product_spec(*prod_spec, coord_width=coord_w, dtype=check_dtype)
            prod_spec = (tuple(slices), tuple(bgeoms), tuple(bcurvs), tuple(bweights))
        euc_s = _check_opt_float(euc_block_scale, "euc_block_scale", allow_zero=False)
        cgn = None if clip_grad_norm is None else _check_opt_float(clip_grad_norm, "clip_grad_norm", allow_zero=True)
        max_p_sc = _check_opt_float(max_poincare_scaled, "max_poincare_scaled", allow_zero=False)
        max_l_sc = None if max_lorentz_scaled is None else _check_opt_float(max_lorentz_scaled, "max_lorentz_scaled", allow_zero=False)
        if root_idx is not None:
            if _is_bool(root_idx) or _is_temporal(root_idx) or not isinstance(root_idx, (int, np.integer)):
                raise ValueError(f"root_idx must be an integer or None, got {root_idx!r}")
            root_idx = int(root_idx)
            if embedding_param.ndim == 2 and not (0 <= root_idx < embedding_param.shape[0]):
                raise ValueError(f"root_idx {root_idx} out of bounds for {embedding_param.shape[0]} rows")
        self._emb_param = embedding_param
        self._geometry = geom_n
        self._curvature = curv_val
        self._prod_spec = prod_spec
        self._riemannian_grad = bool(riemannian_grad)
        self._max_poincare_scaled = max_p_sc
        self._max_lorentz_scaled = max_l_sc
        self._root_idx = root_idx
        self._clip_grad_norm = cgn
        self._euc_block_scale = euc_s
        self._has_radius = bool(has_radius_column)
        params = [embedding_param] + [p for p in extra_params if p is not embedding_param]
        super().__init__(params, {"lr": lr_f, "betas": betas_t, "eps": eps_f})

    def load_state_dict(self, state_dict):
        _restore_lowp_state_dict(self, state_dict)

    def _blocks(self, dim: int):
        if self._geometry == "product" and self._prod_spec is not None:
            slices, geoms, curvs, weights = self._prod_spec
            return list(zip(slices, geoms, curvs, weights))
        return [((0, dim), self._geometry, float(self._curvature) if self._geometry in ("hyperbolic", "lorentz") else 0.0, 1.0)]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group.get("betas", (0.9, 0.999))
            eps = float(group.get("eps", 1e-8))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g_full = p.grad.to_dense() if p.grad.is_sparse else p.grad
                comp_dtype = torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype
                max_g = 1e140 if comp_dtype == torch.float64 else 1e18
                step_cap = 1e140 if comp_dtype == torch.float64 else 1e30
                lr_abs = min(abs(lr), step_cap)
                lr_sign = 1.0 if lr >= 0.0 else -1.0
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                step_i = state["step"]
                bc1 = 1.0 - beta1 ** step_i
                bc2 = 1.0 - beta2 ** step_i

                if p is not self._emb_param or p.ndim != 2 or (self._geometry == "euclidean" and self._euc_block_scale == 1.0 and not self._has_radius):
                    m = _ensure_state_tensor(state, "exp_avg", p.shape, comp_dtype, p.device)
                    v = _ensure_state_tensor(state, "exp_avg_sq", p.shape, comp_dtype, p.device)
                    g_c = _cap_row_grad(g_full.to(comp_dtype), 1.0, max_g)
                    if self._clip_grad_norm is not None:
                        g_c = _safe_clip_grad(g_c, self._clip_grad_norm)
                    m.mul_(beta1).add_(g_c, alpha=1.0 - beta1)
                    v.mul_(beta2).add_(g_c.square(), alpha=1.0 - beta2)
                    delta = (m / bc1) / ((v / bc2).sqrt().add_(eps))
                    step_d = _cap_row_grad(delta, lr_abs, step_cap) * lr_sign
                    p_new = p.data.to(comp_dtype) - step_d
                    if p is self._emb_param and self._root_idx is not None:
                        p_new[self._root_idx].zero_()
                    p.data.copy_(_cast_back_lowp(p_new, p.dtype))
                    continue

                if p.shape[1] == 0:
                    continue
                has_rad = self._has_radius and p.shape[1] >= 1
                coord_w = p.shape[1] - 1 if has_rad else p.shape[1]
                w_all = p.data.to(comp_dtype)
                g_all_full = g_full.to(comp_dtype)
                w_c = w_all[:, :coord_w]
                g_all = g_all_full[:, :coord_w]
                blocks = self._blocks(coord_w) if coord_w > 0 else []
                for b_idx, ((s, e), bg, bc, bw) in enumerate(blocks):
                    if e <= s:
                        continue
                    blk = w_c[:, s:e]
                    g_blk = g_all[:, s:e]
                    mk = f"m_{b_idx}"
                    vk = f"v_{b_idx}"
                    if bg == "hyperbolic":
                        sqrt_c = math.sqrt(float(bc))
                        inv_sc = 1.0 / sqrt_c
                        blk_proj = poincare_project(blk, float(bc), max_scaled=self._max_poincare_scaled)
                        u = sqrt_c * blk_proj
                        g_u = _cap_row_grad(g_blk, inv_sc, max_g)
                        if self._clip_grad_norm is not None:
                            g_u = _safe_clip_grad(g_u, self._clip_grad_norm)
                        m = _ensure_state_tensor(state, mk, blk.shape, comp_dtype, blk.device)
                        v = _ensure_state_tensor(state, vk, blk.shape, comp_dtype, blk.device)
                        m.mul_(beta1).add_(g_u, alpha=1.0 - beta1)
                        v.mul_(beta2).add_(g_u.square(), alpha=1.0 - beta2)
                        delta_u = (m / bc1) / ((v / bc2).sqrt().add_(eps))
                        if self._riemannian_grad:
                            u2 = safe_clamp_max(u.square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
                            v_tan = (0.5 * (1.0 - u2)) * delta_u
                            if lr != 0.0:
                                u_new = poincare_project(
                                    poincare_expmap(
                                        u, v_tan, 1.0,
                                        step_scale=-lr_sign * lr_abs,
                                        max_scaled=self._max_poincare_scaled,
                                    ),
                                    1.0,
                                    max_scaled=self._max_poincare_scaled,
                                )
                            else:
                                u_new = u
                        else:
                            step_u = _cap_row_grad(delta_u, lr_abs, 1e10) * lr_sign
                            u_new = poincare_project(u - step_u, 1.0, max_scaled=self._max_poincare_scaled)
                        w_c[:, s:e] = u_new * inv_sc
                    elif bg == "lorentz":
                        sqrt_c = math.sqrt(float(bc))
                        inv_sc = 1.0 / sqrt_c
                        g_u = _cap_row_grad(g_blk, inv_sc, max_g)
                        if self._clip_grad_norm is not None:
                            g_u = _safe_clip_grad(g_u, self._clip_grad_norm)
                        m = _ensure_state_tensor(state, mk, blk.shape, comp_dtype, blk.device)
                        v = _ensure_state_tensor(state, vk, blk.shape, comp_dtype, blk.device)
                        m.mul_(beta1).add_(g_u, alpha=1.0 - beta1)
                        v.mul_(beta2).add_(g_u.square(), alpha=1.0 - beta2)
                        delta_u = (m / bc1) / ((v / bc2).sqrt().add_(eps))
                        u_cap = 1e10 if self._max_lorentz_scaled is not None else step_cap
                        step_u = _cap_row_grad(delta_u, lr_abs, u_cap) * lr_sign
                        step_x_cap = 1e300 if comp_dtype == torch.float64 else 1e37
                        step_x = _div_row_safe(step_u, sqrt_c, step_x_cap)
                        fmax_c = float(torch.finfo(comp_dtype).max)
                        near_max = blk.abs().amax(dim=-1, keepdim=True) > (0.25 * fmax_c)
                        w_hi = _cap_row_grad((0.5 * blk) - (0.5 * step_x), 2.0, fmax_c * 0.999)
                        w_lo = torch.where(near_max, torch.zeros_like(blk), blk) - torch.where(near_max, torch.zeros_like(step_x), step_x)
                        w_new = torch.where(near_max, w_hi, w_lo)
                        if self._max_lorentz_scaled is not None:
                            w_new = poincare_project(w_new, float(bc), max_scaled=self._max_lorentz_scaled)
                        w_c[:, s:e] = w_new
                    else:
                        log_euc_s = math.log(self._euc_block_scale) + 0.5 * math.log(float(bw))
                        g_u = _div_row_safe(g_blk, 1.0, max_g, log_divisor=log_euc_s)
                        if self._clip_grad_norm is not None:
                            g_u = _safe_clip_grad(g_u, self._clip_grad_norm)
                        m = _ensure_state_tensor(state, mk, blk.shape, comp_dtype, blk.device)
                        v = _ensure_state_tensor(state, vk, blk.shape, comp_dtype, blk.device)
                        m.mul_(beta1).add_(g_u, alpha=1.0 - beta1)
                        v.mul_(beta2).add_(g_u.square(), alpha=1.0 - beta2)
                        delta_u = (m / bc1) / ((v / bc2).sqrt().add_(eps))
                        step_u = _cap_row_grad(delta_u, lr_abs, step_cap) * lr_sign
                        step_x_cap = 1e300 if comp_dtype == torch.float64 else 1e37
                        step_x = _div_row_safe(step_u, 1.0, step_x_cap, log_divisor=log_euc_s)
                        fmax_c = float(torch.finfo(comp_dtype).max)
                        near_max = blk.abs().amax(dim=-1, keepdim=True) > (0.25 * fmax_c)
                        w_hi = _cap_row_grad((0.5 * blk) - (0.5 * step_x), 2.0, fmax_c * 0.999)
                        w_lo = torch.where(near_max, torch.zeros_like(blk), blk) - torch.where(near_max, torch.zeros_like(step_x), step_x)
                        w_c[:, s:e] = torch.where(near_max, w_hi, w_lo)
                if self._root_idx is not None and coord_w > 0:
                    w_c[self._root_idx].zero_()
                if has_rad:
                    r_m = _ensure_state_tensor(state, "r_exp_avg", (p.shape[0], 1), comp_dtype, p.device)
                    r_v = _ensure_state_tensor(state, "r_exp_avg_sq", (p.shape[0], 1), comp_dtype, p.device)
                    r_c = w_all[:, -1:]
                    gr_c = _cap_row_grad(g_all_full[:, -1:], 1.0, max_g)
                    if self._clip_grad_norm is not None:
                        gr_c = _safe_clip_grad(gr_c, self._clip_grad_norm)
                    r_m.mul_(beta1).add_(gr_c, alpha=1.0 - beta1)
                    r_v.mul_(beta2).add_(gr_c.square(), alpha=1.0 - beta2)
                    r_delta = (r_m / bc1) / ((r_v / bc2).sqrt().add_(eps))
                    r_step = _cap_row_grad(r_delta, lr_abs, step_cap) * lr_sign
                    w_all[:, -1:] = r_c - r_step
                p.data.copy_(_cast_back_lowp(w_all, p.dtype))
                if p.dtype in (torch.float16, torch.bfloat16) and self._max_poincare_scaled < 1.0:
                    for (s, e), bg, bc, _ in blocks:
                        if bg == "hyperbolic" and e > s:
                            p.data[:, s:e].copy_(_clamp_lowp_open_ball(p.data[:, s:e], float(bc)))
        return loss


_PoincareDiskAdam = _PoincareProjectedAdam


def make_optimizer(model, args, rate):
    device = model.coordinates().device.type
    is_cpu_f16 = device == "cpu" and model.coordinates().dtype == torch.float16
    sparse_capable = device in ("cpu", "cuda") and not is_cpu_f16 and args.optimizer == "sgd" and model.geometry in ("hyperbolic", "euclidean")
    if args.sgd_updates == "sparse" and not sparse_capable:
        raise ValueError("Sparse row updates require SGD on CPU or CUDA for hyperbolic or euclidean geometry")
    sampled_rows = args.batch_size * (args.negative_samples + 2)
    sparse = args.sgd_updates == "sparse" or (args.sgd_updates == "auto" and sparse_capable
             and model.geometry == "hyperbolic" and model.num_embeddings >= 4 * sampled_rows)
    model.sparse_gradients = sparse
    if sparse:
        return RowWiseSGD(model, rate, curvature_damp=True)
    if model.geometry == "hyperbolic" and getattr(model, "has_radius_column", False):
        return (
            RowWiseSGD(model, rate, curvature_damp=True)
            if args.optimizer == "sgd"
            else _PoincareProjectedAdam(model, rate, has_radius_column=True, curvature_damp=True)
        )
    is_lowp = model.coordinates().dtype in (torch.float16, torch.bfloat16)
    if model.geometry == "hyperbolic":
        c_val = float(model.curvature.item())
        # On MPS, low-precision (float16/bfloat16), high curvature c > 1, or tiny curvature c < 1e-12 (where hypll's c+1e-15 crushes valid balls), use safe optimizers
        if device == "mps" or is_lowp or c_val > 1.0 or c_val < 1e-12:
            return (
                _PoincareProjectedAdam(model, rate, has_radius_column=False, curvature_damp=True)
                if args.optimizer == "adam"
                else RowWiseSGD(model, rate, curvature_damp=True)
            )
        optimizer = RiemannianAdam if args.optimizer == "adam" else RiemannianSGD
    elif is_lowp:
        if args.optimizer == "adam":
            prod_spec = (
                (model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights)
                if model.geometry == "product"
                else None
            )
            curv_val = float(model.curvature.item()) if getattr(model, "curvature", None) is not None else None
            return ManifoldAdam(
                model.coordinates(),
                lr=rate,
                geometry=model.geometry,
                curvature=curv_val,
                prod_spec=prod_spec,
                riemannian_grad=False,
                max_poincare_scaled=0.985,
                max_lorentz_scaled=40.0,
                root_idx=getattr(model, "root_concept_index", None),
                euc_block_scale=float(getattr(model, "distance_scale", 1.0)) if model.geometry == "euclidean" else 1.0,
                has_radius_column=bool(getattr(model, "has_radius_column", False)),
            )
        return RowWiseSGD(model, rate, curvature_damp=False)
    else:
        optimizer = torch.optim.Adam if args.optimizer == "adam" else torch.optim.SGD
    return optimizer(model.parameters(), lr=rate)
