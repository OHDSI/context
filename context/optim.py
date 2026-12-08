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
    def __init__(self, model, lr):
        self.geometry = getattr(model, "geometry", "hyperbolic" if model.curvature is not None else "euclidean")
        self.curvature = model.curvature if self.geometry == "hyperbolic" else None
        self.has_radius_column = bool(getattr(model, "has_radius_column", False))
        self._root_idx = getattr(model, "root_concept_index", None)
        super().__init__([model.coordinates()], {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        c_val = float(self.curvature.item()) if self.curvature is not None else None
        for group in self.param_groups:
            weights, = group["params"]
            if weights.grad is None:
                continue
            lr = group["lr"]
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
                    updated = torch.cat([poincare_expmap(c_pts, tangent, c_val, step_scale=-lr), r_pts - lr * r_val_g], dim=-1)
                    weights.index_copy_(0, rows, updated)
                else:
                    points = weights.index_select(0, rows)
                    tangent = poincare_euc_to_tangent(points, values, c_val)
                    weights.index_copy_(0, rows, poincare_expmap(points, tangent, c_val, step_scale=-lr))
            else:
                values = weights.grad
                if c_val is None:
                    weights.add_(values, alpha=-lr)
                elif self.has_radius_column:
                    c_pts, r_pts = weights[:, :-1], weights[:, -1:]
                    c_val_g, r_val_g = values[:, :-1], values[:, -1:]
                    tangent = poincare_euc_to_tangent(c_pts, c_val_g, c_val)
                    weights[:, :-1].copy_(poincare_expmap(c_pts, tangent, c_val, step_scale=-lr))
                    weights[:, -1:].copy_(r_pts - lr * r_val_g)
                else:
                    tangent = poincare_euc_to_tangent(weights, values, c_val)
                    weights.copy_(poincare_expmap(weights, tangent, c_val, step_scale=-lr))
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
) -> None:
    """Apply exact curvature-invariant Poincaré geodesic step from an Adam Euclidean displacement (x_cur - x_prev)."""
    orig_dtype = x_cur.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    xp = x_prev.to(comp_dtype)
    delta_e = x_cur.to(comp_dtype) - xp
    sqrt_c = math.sqrt(c)
    u2 = safe_clamp_max((sqrt_c * xp).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
    # Geodesic displacement: sqrt(c)*d(x_prev, x_new) = ||delta_e|| (exact curvature invariance across all c > 0)
    v = ((1.0 - u2) / (2.0 * sqrt_c)) * delta_e
    x_new = poincare_project(poincare_expmap(xp, v, c), c, max_scaled=max_scaled)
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
) -> None:
    """Apply curvature-scaled Lorentz coordinate step (scale 1/sqrt(c)) from an Adam displacement."""
    orig_dtype = z_cur.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    zp = z_prev.to(comp_dtype)
    delta_e = z_cur.to(comp_dtype) - zp
    z_new = zp + delta_e / math.sqrt(c)
    if max_scaled_norm is not None:
        z_new = poincare_project(z_new, c, max_scaled=float(max_scaled_norm))
    if root_idx is not None:
        z_new[root_idx].zero_()
    z_cur.copy_(z_new.to(orig_dtype))


class _PoincareProjectedAdam(torch.optim.Optimizer):
    """True MPS-, f16-, and curvature-safe Riemannian Adam on B_c^d (plain or disk [center, radius])."""

    def __init__(self, model, lr, betas=(0.9, 0.999), eps=1e-8, *, has_radius_column: bool = False):
        self._curvature = model.curvature
        self._root_idx = getattr(model, "root_concept_index", None)
        self._has_radius = bool(has_radius_column)
        super().__init__([model.coordinates()], {"lr": lr, "betas": betas, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        c = float(self._curvature.item())
        sqrt_c = math.sqrt(c)
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group.get("betas", (0.9, 0.999))
            eps = float(group.get("eps", 1e-8))
            for p in group["params"]:
                if p.grad is None or p.ndim != 2:
                    continue
                has_rad = self._has_radius and p.shape[1] >= 2
                x = p.data[:, :-1] if has_rad else p.data
                g_x = p.grad[:, :-1] if has_rad else p.grad
                comp_dtype = torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype
                x_c = x.to(comp_dtype)
                g_c = g_x.to(comp_dtype)
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(x_c)
                    state["exp_avg_sq"] = torch.zeros((x_c.shape[0], 1), dtype=comp_dtype, device=x_c.device)
                    if has_rad:
                        state["r_exp_avg"] = torch.zeros((x_c.shape[0], 1), dtype=comp_dtype, device=x_c.device)
                        state["r_exp_avg_sq"] = torch.zeros((x_c.shape[0], 1), dtype=comp_dtype, device=x_c.device)
                state["step"] += 1
                step_i = state["step"]
                bc1 = 1.0 - beta1 ** step_i
                bc2 = 1.0 - beta2 ** step_i
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                u2 = safe_clamp_max((sqrt_c * x_c).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
                inv_lambda = 0.5 * (1.0 - u2)
                g_r = (inv_lambda * inv_lambda) * g_c
                exp_avg.mul_(beta1).add_(g_r, alpha=1.0 - beta1)
                inner_g = (inv_lambda * g_c).square().sum(dim=-1, keepdim=True)
                exp_avg_sq.mul_(beta2).add_(inner_g, alpha=1.0 - beta2)
                denom = (exp_avg_sq / bc2).sqrt().add_(eps)
                direction = (exp_avg / bc1) / denom
                if lr != 0.0:
                    x_new = poincare_expmap(x_c, direction, c, step_scale=-lr)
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
                    gr_c = p.grad[:, -1:].to(comp_dtype)
                    r_m = state["r_exp_avg"]
                    r_v = state["r_exp_avg_sq"]
                    r_m.mul_(beta1).add_(gr_c, alpha=1.0 - beta1)
                    r_v.mul_(beta2).add_(gr_c.square(), alpha=1.0 - beta2)
                    r_new = r_c - lr * (r_m / bc1) / ((r_v / bc2).sqrt().add_(eps))
                    p.data[:, -1:].copy_(r_new.to(p.dtype))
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
        return RowWiseSGD(model, rate)
    if model.geometry == "hyperbolic" and getattr(model, "has_radius_column", False):
        return RowWiseSGD(model, rate) if args.optimizer == "sgd" else _PoincareProjectedAdam(model, rate, has_radius_column=True)
    if model.geometry == "hyperbolic":
        # On MPS, avoid hypll's unguarded .clamp_min(1e-15) (collides with MPSGraph 6-decimal cache)
        if device == "mps":
            return _PoincareProjectedAdam(model, rate, has_radius_column=False) if args.optimizer == "adam" else RowWiseSGD(model, rate)
        optimizer = RiemannianAdam if args.optimizer == "adam" else RiemannianSGD
    else:
        optimizer = torch.optim.Adam if args.optimizer == "adam" else torch.optim.SGD
    return optimizer(model.parameters(), lr=rate)
