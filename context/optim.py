import math

import torch
from hypll.optim import RiemannianAdam, RiemannianSGD

from context.model import (
    poincare_euc_to_tangent,
    poincare_expmap,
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


class _PoincareProjectedAdam(torch.optim.Adam):
    """Conformal-scaled projected Adam for Poincaré tables (plain or disk [center, radius]); MPSGraph-safe."""

    def __init__(self, model, lr, *, has_radius_column: bool = False):
        self._curvature = model.curvature
        self._root_idx = getattr(model, "root_concept_index", None)
        self._has_radius = bool(has_radius_column)
        super().__init__([model.coordinates()], lr=lr)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        c = float(self._curvature.item())
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.ndim == 2:
                    if self._has_radius and p.shape[1] >= 2:
                        centers = p.data[:, :-1]
                        sq = safe_clamp_max((centers * centers).sum(dim=-1, keepdim=True), (1.0 - 1e-4) / c)
                        p.grad[:, :-1].mul_(((1.0 - c * sq) ** 2) * 0.25)
                    elif not self._has_radius:
                        sq = safe_clamp_max((p.data * p.data).sum(dim=-1, keepdim=True), (1.0 - 1e-4) / c)
                        p.grad.mul_(((1.0 - c * sq) ** 2) * 0.25)
        super().step()
        max_n = 0.985 / math.sqrt(c)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim == 2:
                    target = p.data[:, :-1] if (self._has_radius and p.shape[1] >= 2) else p.data
                    nrm = safe_clamp_min(torch.linalg.vector_norm(target, dim=-1, keepdim=True), 1e-12)
                    target.mul_(safe_clamp_max(max_n / nrm, 1.0))
                    if self._root_idx is not None:
                        target[self._root_idx].zero_()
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
