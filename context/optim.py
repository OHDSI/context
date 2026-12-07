import math

import torch
from hypll.manifolds.poincare_ball.math.diffgeom import euc_to_tangent, expmap
from hypll.optim import RiemannianAdam, RiemannianSGD

from context.model import safe_clamp_max, safe_clamp_min


class RowWiseSGD(torch.optim.Optimizer):
    def __init__(self, model, lr):
        self.geometry = getattr(model, "geometry", "hyperbolic" if model.curvature is not None else "euclidean")
        self.curvature = model.curvature if self.geometry == "hyperbolic" else None
        self.has_radius_column = bool(getattr(model, "has_radius_column", False))
        super().__init__([model.coordinates()], {"lr": lr})

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            weights, = group["params"]
            if weights.grad is None:
                continue
            lr = group["lr"]
            if weights.grad.is_sparse:
                gradient = weights.grad.coalesce()
                rows = gradient.indices()[0]
                values = gradient.values()
                if self.curvature is None:
                    weights.index_add_(0, rows, values, alpha=-lr)
                elif self.has_radius_column:
                    points = weights.index_select(0, rows)
                    c_pts, r_pts = points[:, :-1], points[:, -1:]
                    c_val, r_val = values[:, :-1], values[:, -1:]
                    tangent = euc_to_tangent(c_pts, c_val, self.curvature)
                    updated = torch.cat([expmap(c_pts, -lr * tangent, self.curvature), r_pts - lr * r_val], dim=-1)
                    weights.index_copy_(0, rows, updated)
                else:
                    points = weights.index_select(0, rows)
                    tangent = euc_to_tangent(points, values, self.curvature)
                    weights.index_copy_(0, rows, expmap(points, -lr * tangent, self.curvature))
            else:
                values = weights.grad
                if self.curvature is None:
                    weights.add_(values, alpha=-lr)
                elif self.has_radius_column:
                    c_pts, r_pts = weights[:, :-1], weights[:, -1:]
                    c_val, r_val = values[:, :-1], values[:, -1:]
                    tangent = euc_to_tangent(c_pts, c_val, self.curvature)
                    weights[:, :-1].copy_(expmap(c_pts, -lr * tangent, self.curvature))
                    weights[:, -1:].copy_(r_pts - lr * r_val)
                else:
                    tangent = euc_to_tangent(weights, values, self.curvature)
                    weights.copy_(expmap(weights, -lr * tangent, self.curvature))


class _PoincareDiskAdam(torch.optim.Adam):
    """Conformal-scaled projected Adam for Poincaré disk [center, radius] tables."""

    def __init__(self, model, lr):
        self._curvature = model.curvature
        self._root_idx = model.root_concept_index
        super().__init__(model.parameters(), lr=lr)

    @torch.no_grad()
    def step(self, closure=None):
        c = float(self._curvature.item())
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.ndim == 2 and p.shape[1] >= 2:
                    centers = p.data[:, :-1]
                    sq = safe_clamp_max((centers * centers).sum(dim=-1, keepdim=True), (1.0 - 1e-4) / c)
                    p.grad[:, :-1].mul_(((1.0 - c * sq) ** 2) * 0.25)
        loss = super().step(closure)
        max_n = 0.985 / math.sqrt(c)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim == 2 and p.shape[1] >= 2:
                    centers = p.data[:, :-1]
                    nrm = safe_clamp_min(torch.linalg.vector_norm(centers, dim=-1, keepdim=True), 1e-12)
                    centers.mul_(safe_clamp_max(max_n / nrm, 1.0))
                    if self._root_idx is not None:
                        centers[self._root_idx].zero_()
        return loss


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
        return RowWiseSGD(model, rate) if args.optimizer == "sgd" else _PoincareDiskAdam(model, rate)
    if model.geometry == "hyperbolic":
        optimizer = RiemannianAdam if args.optimizer == "adam" else RiemannianSGD
    else:
        optimizer = torch.optim.Adam if args.optimizer == "adam" else torch.optim.SGD
    return optimizer(model.parameters(), lr=rate)
