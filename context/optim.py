import math

import torch
from hypll.optim import RiemannianAdam, RiemannianSGD

from context.model import (
    poincare_euc_to_tangent,
    poincare_expmap,
    poincare_project,
    safe_clamp_max,
    safe_clamp_min,
)


class RowWiseSGD(torch.optim.Optimizer):
    def __init__(self, model, lr, *, curvature_damp: bool = False):
        self.geometry = getattr(model, "geometry", "hyperbolic" if model.curvature is not None else "euclidean")
        self.curvature = model.curvature if self.geometry == "hyperbolic" else None
        self.has_radius_column = bool(getattr(model, "has_radius_column", False))
        self._root_idx = getattr(model, "root_concept_index", None)
        self._curvature_damp = bool(curvature_damp)
        super().__init__([model.coordinates()], {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        c_val = float(self.curvature.item()) if self.curvature is not None else None
        damp = max(1.0, math.sqrt(c_val)) if (self._curvature_damp and c_val is not None) else 1.0
        for group in self.param_groups:
            weights, = group["params"]
            if weights.grad is None:
                continue
            lr = group["lr"]
            eff_lr = lr / damp
            if weights.grad.is_sparse:
                gradient = weights.grad.coalesce()
                rows = gradient.indices()[0]
                values = gradient.values()
                if c_val is None:
                    weights.index_add_(0, rows, values, alpha=-lr)
                elif self.has_radius_column:
                    points = weights.index_select(0, rows)
                    c_pts, r_pts = points[:, :-1], points[:, -1:]
                    c_val_g, r_val_g = values[:, :-1], values[:, -1:]
                    tangent = poincare_euc_to_tangent(c_pts, c_val_g, c_val)
                    updated = torch.cat([poincare_expmap(c_pts, tangent, c_val, step_scale=-eff_lr), r_pts - lr * r_val_g], dim=-1)
                    weights.index_copy_(0, rows, updated)
                else:
                    points = weights.index_select(0, rows)
                    tangent = poincare_euc_to_tangent(points, values, c_val)
                    weights.index_copy_(0, rows, poincare_expmap(points, tangent, c_val, step_scale=-eff_lr))
            else:
                values = weights.grad
                if c_val is None:
                    weights.add_(values, alpha=-lr)
                elif self.has_radius_column:
                    c_pts, r_pts = weights[:, :-1], weights[:, -1:]
                    c_val_g, r_val_g = values[:, :-1], values[:, -1:]
                    tangent = poincare_euc_to_tangent(c_pts, c_val_g, c_val)
                    weights[:, :-1].copy_(poincare_expmap(c_pts, tangent, c_val, step_scale=-eff_lr))
                    weights[:, -1:].copy_(r_pts - lr * r_val_g)
                else:
                    tangent = poincare_euc_to_tangent(weights, values, c_val)
                    weights.copy_(poincare_expmap(weights, tangent, c_val, step_scale=-eff_lr))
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
    if riemannian_grad:
        u2 = safe_clamp_max((sqrt_c * xp).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
        v = ((1.0 - u2) / (2.0 * scale_div)) * delta_e
        x_new = poincare_project(poincare_expmap(xp, v, c), c, max_scaled=max_scaled)
    else:
        x_new = poincare_project(xp + delta_e / scale_div, c, max_scaled=max_scaled)
    if root_idx is not None:
        x_new[root_idx].zero_()
    x_cur.copy_(x_new.to(orig_dtype))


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
    scale_div = math.sqrt(c) if unit_invariant else max(1.0, math.sqrt(c))
    z_new = zp + delta_e / scale_div
    if max_scaled_norm is not None:
        z_new = poincare_project(z_new, c, max_scaled=float(max_scaled_norm))
    if root_idx is not None:
        z_new[root_idx].zero_()
    z_cur.copy_(z_new.to(orig_dtype))


def _ensure_state_tensor(state: dict, key: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    t = state.get(key)
    if t is None:
        t = torch.zeros(shape, dtype=dtype, device=device)
        state[key] = t
    elif t.dtype != dtype or t.device != device:
        t = t.to(device=device, dtype=dtype)
        state[key] = t
    return t


def _cap_row_grad(g: torch.Tensor, inv_scale: float, max_g: float) -> torch.Tensor:
    """Scale gradient by inv_scale without overflow, capping per-row max-abs at max_g while preserving direction."""
    g_scale = g.abs().amax(dim=-1, keepdim=True)
    if inv_scale >= 1.0:
        too_big = g_scale > (max_g / inv_scale)
    else:
        too_big = (g_scale * inv_scale) > max_g
    safe_gs = torch.where(too_big, g_scale, torch.ones_like(g_scale))
    return torch.where(too_big, (g / safe_gs) * max_g, g * inv_scale)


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
        self._curvature = model.curvature
        self._root_idx = getattr(model, "root_concept_index", None)
        self._has_radius = bool(has_radius_column)
        self._curvature_damp = bool(curvature_damp)
        super().__init__([model.coordinates()], {"lr": lr, "betas": betas, "eps": eps})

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
                if p.grad is None or p.ndim != 2:
                    continue
                g_full = p.grad.to_dense() if p.grad.is_sparse else p.grad
                has_rad = self._has_radius and p.shape[1] >= 2
                x = p.data[:, :-1] if has_rad else p.data
                g_x = g_full[:, :-1] if has_rad else g_full
                comp_dtype = torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype
                max_g = 1e140 if comp_dtype == torch.float64 else 1e18
                x_c = x.to(comp_dtype)
                g_c = g_x.to(comp_dtype)
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                exp_avg = _ensure_state_tensor(state, "exp_avg", x_c.shape, comp_dtype, x_c.device)
                exp_avg_sq = _ensure_state_tensor(state, "exp_avg_sq", (x_c.shape[0], 1), comp_dtype, x_c.device)
                if has_rad:
                    r_m = _ensure_state_tensor(state, "r_exp_avg", (x_c.shape[0], 1), comp_dtype, x_c.device)
                    r_v = _ensure_state_tensor(state, "r_exp_avg_sq", (x_c.shape[0], 1), comp_dtype, x_c.device)
                state["step"] += 1
                step_i = state["step"]
                bc1 = 1.0 - beta1 ** step_i
                bc2 = 1.0 - beta2 ** step_i
                u2 = safe_clamp_max((sqrt_c * x_c).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
                inv_lambda = 0.5 * (1.0 - u2)
                g_r_raw = inv_lambda * g_c
                # Prevent inner_g = ||g_r_raw||^2 from overflowing float32 at huge gradients / c=1e38
                r_scale = g_r_raw.abs().amax(dim=-1, keepdim=True)
                row_cap = max_g / math.sqrt(max(1, x_c.shape[1]))
                over = r_scale > row_cap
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
                    x_new = poincare_expmap(x_c, direction, c, step_scale=-eff_lr)
                else:
                    x_new = poincare_project(x_c, c)
                u2_new = safe_clamp_max((sqrt_c * x_new).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
                inv_lambda_new = 0.5 * (1.0 - u2_new)
                exp_avg.mul_(inv_lambda_new / inv_lambda)
                if self._root_idx is not None:
                    x_new[self._root_idx].zero_()
                    exp_avg[self._root_idx].zero_()
                x.copy_(x_new.to(p.dtype))
                if has_rad:
                    r_c = p.data[:, -1:].to(comp_dtype)
                    gr_c = g_full[:, -1:].to(comp_dtype)
                    r_m.mul_(beta1).add_(gr_c, alpha=1.0 - beta1)
                    r_v.mul_(beta2).add_(gr_c.square(), alpha=1.0 - beta2)
                    r_new = r_c - lr * (r_m / bc1) / ((r_v / bc2).sqrt().add_(eps))
                    p.data[:, -1:].copy_(r_new.to(p.dtype))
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
    ):
        self._emb_param = embedding_param
        self._geometry = geometry
        self._curvature = curvature
        self._prod_spec = prod_spec
        self._riemannian_grad = bool(riemannian_grad)
        self._max_poincare_scaled = float(max_poincare_scaled)
        self._max_lorentz_scaled = None if max_lorentz_scaled is None else float(max_lorentz_scaled)
        self._root_idx = root_idx
        self._clip_grad_norm = None if clip_grad_norm is None else float(clip_grad_norm)
        params = [embedding_param] + [p for p in extra_params if p is not embedding_param]
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})

    def _blocks(self, dim: int):
        if self._geometry == "product" and self._prod_spec is not None:
            slices, geoms, curvs, _ = self._prod_spec
            return list(zip(slices, geoms, curvs))
        return [((0, dim), self._geometry, float(self._curvature or 1.0) if self._geometry in ("hyperbolic", "lorentz") else 0.0)]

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
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                state["step"] += 1
                step_i = state["step"]
                bc1 = 1.0 - beta1 ** step_i
                bc2 = 1.0 - beta2 ** step_i

                if p is not self._emb_param or self._geometry == "euclidean" or p.ndim != 2:
                    m = _ensure_state_tensor(state, "exp_avg", p.shape, comp_dtype, p.device)
                    v = _ensure_state_tensor(state, "exp_avg_sq", p.shape, comp_dtype, p.device)
                    g_c = g_full.to(comp_dtype)
                    if self._clip_grad_norm is not None:
                        gn = torch.linalg.vector_norm(g_c)
                        g_c = g_c * safe_clamp_max(self._clip_grad_norm / safe_clamp_min(gn, 1e-12), 1.0)
                    m.mul_(beta1).add_(g_c, alpha=1.0 - beta1)
                    v.mul_(beta2).add_(g_c.square(), alpha=1.0 - beta2)
                    p_new = p.data.to(comp_dtype) - lr * (m / bc1) / ((v / bc2).sqrt().add_(eps))
                    if p is self._emb_param and self._root_idx is not None:
                        p_new[self._root_idx].zero_()
                    p.data.copy_(p_new.to(p.dtype))
                    continue

                w_c = p.data.to(comp_dtype)
                g_all = g_full.to(comp_dtype)
                for b_idx, ((s, e), bg, bc) in enumerate(self._blocks(p.shape[1])):
                    blk = w_c[:, s:e]
                    g_blk = g_all[:, s:e]
                    mk = f"m_{b_idx}"
                    vk = f"v_{b_idx}"
                    if bg == "hyperbolic":
                        sqrt_c = math.sqrt(float(bc))
                        inv_sc = 1.0 / sqrt_c
                        u = sqrt_c * blk
                        g_u = _cap_row_grad(g_blk, inv_sc, max_g)
                        if self._clip_grad_norm is not None:
                            gn = torch.linalg.vector_norm(g_u)
                            g_u = g_u * safe_clamp_max(self._clip_grad_norm / safe_clamp_min(gn, 1e-12), 1.0)
                        m = _ensure_state_tensor(state, mk, blk.shape, comp_dtype, blk.device)
                        v = _ensure_state_tensor(state, vk, blk.shape, comp_dtype, blk.device)
                        m.mul_(beta1).add_(g_u, alpha=1.0 - beta1)
                        v.mul_(beta2).add_(g_u.square(), alpha=1.0 - beta2)
                        delta_u = (m / bc1) / ((v / bc2).sqrt().add_(eps))
                        if self._riemannian_grad:
                            u2 = safe_clamp_max(u.square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
                            v_tan = (0.5 * (1.0 - u2)) * delta_u
                            if lr != 0.0:
                                u_new = poincare_project(poincare_expmap(u, v_tan, 1.0, step_scale=-lr), 1.0, max_scaled=self._max_poincare_scaled)
                            else:
                                u_new = poincare_project(u, 1.0, max_scaled=self._max_poincare_scaled)
                        else:
                            u_new = poincare_project(u - lr * delta_u, 1.0, max_scaled=self._max_poincare_scaled)
                        w_c[:, s:e] = u_new * inv_sc
                    elif bg == "lorentz":
                        sqrt_c = math.sqrt(float(bc))
                        inv_sc = 1.0 / sqrt_c
                        u = sqrt_c * blk
                        g_u = _cap_row_grad(g_blk, inv_sc, max_g)
                        if self._clip_grad_norm is not None:
                            gn = torch.linalg.vector_norm(g_u)
                            g_u = g_u * safe_clamp_max(self._clip_grad_norm / safe_clamp_min(gn, 1e-12), 1.0)
                        m = _ensure_state_tensor(state, mk, blk.shape, comp_dtype, blk.device)
                        v = _ensure_state_tensor(state, vk, blk.shape, comp_dtype, blk.device)
                        m.mul_(beta1).add_(g_u, alpha=1.0 - beta1)
                        v.mul_(beta2).add_(g_u.square(), alpha=1.0 - beta2)
                        u_new = u - lr * (m / bc1) / ((v / bc2).sqrt().add_(eps))
                        if self._max_lorentz_scaled is not None:
                            u_new = poincare_project(u_new, 1.0, max_scaled=self._max_lorentz_scaled)
                        w_c[:, s:e] = u_new * inv_sc
                    else:
                        m = _ensure_state_tensor(state, mk, blk.shape, comp_dtype, blk.device)
                        v = _ensure_state_tensor(state, vk, blk.shape, comp_dtype, blk.device)
                        if self._clip_grad_norm is not None:
                            gn = torch.linalg.vector_norm(g_blk)
                            g_blk = g_blk * safe_clamp_max(self._clip_grad_norm / safe_clamp_min(gn, 1e-12), 1.0)
                        m.mul_(beta1).add_(g_blk, alpha=1.0 - beta1)
                        v.mul_(beta2).add_(g_blk.square(), alpha=1.0 - beta2)
                        w_c[:, s:e] = blk - lr * (m / bc1) / ((v / bc2).sqrt().add_(eps))
                if self._root_idx is not None:
                    w_c[self._root_idx].zero_()
                p.data.copy_(w_c.to(p.dtype))
        return loss


_PoincareDiskAdam = _PoincareProjectedAdam


def make_optimizer(model, args, rate):
    device = model.coordinates().device.type
    sparse_capable = device in ("cpu", "cuda") and args.optimizer == "sgd" and model.geometry in ("hyperbolic", "euclidean")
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
    if model.geometry == "hyperbolic":
        c_val = float(model.curvature.item())
        # On MPS (avoid hypll's unguarded .clamp_min) or high curvature c > 1 (prevent boundary-shell collapse)
        if device == "mps" or c_val > 1.0:
            return (
                _PoincareProjectedAdam(model, rate, has_radius_column=False, curvature_damp=True)
                if args.optimizer == "adam"
                else RowWiseSGD(model, rate, curvature_damp=True)
            )
        optimizer = RiemannianAdam if args.optimizer == "adam" else RiemannianSGD
    else:
        optimizer = torch.optim.Adam if args.optimizer == "adam" else torch.optim.SGD
    return optimizer(model.parameters(), lr=rate)
