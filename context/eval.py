import math

import numpy as np
import torch

from context.methods import normalize_geometry
from context.model import SUPPORTED_GEOMETRIES, lorentz_logmap0, pairwise_distance, poincare_logmap0
from context.retrieval import query_rows, rank_neighbors


def _check_points(points, curvature, *, geometry=None, has_radius_column=False):
    if points.ndim != 2 or not torch.isfinite(points).all():
        raise ValueError("Expected a finite matrix of embedding coordinates")
    g = normalize_geometry(geometry) if geometry is not None else ("hyperbolic" if curvature is not None else "euclidean")
    if has_radius_column:
        if points.shape[1] < 2:
            raise ValueError("Disk representation requires at least 2 columns (center + radius)")
        if (points[:, -1] <= 0).any():
            raise ValueError("Disk radii must be strictly positive")
        coords = points[:, :-1]
    else:
        coords = points
    if g == "hyperbolic" and curvature is not None:
        if isinstance(curvature, bool) or not math.isfinite(curvature) or curvature <= 0:
            raise ValueError("Curvature magnitude must be finite and positive")
        if (curvature * coords.square().sum(-1) >= 1).any():
            raise ValueError("Coordinates lie outside the open Poincaré ball")
    elif g == "lorentz" and curvature is not None:
        if isinstance(curvature, bool) or not math.isfinite(curvature) or curvature <= 0:
            raise ValueError("Curvature magnitude must be finite and positive")


def hyperbolic_distance(u, v, c=1.0, eps=1e-5, *, geometry="hyperbolic"):
    """Return pairwise hyperbolic distances (Poincaré ball or Lorentz hyperboloid) for curvature -c."""
    del eps
    g = normalize_geometry(geometry)
    _check_points(u, c, geometry=g)
    _check_points(v, c, geometry=g)
    return pairwise_distance(u, v, c, geometry=g)


def to_linear_features(embeddings: torch.Tensor | dict, geometry: str | None = None, curvature: float | None = None,
                       metadata: dict | None = None) -> torch.Tensor:
    """Map any supported embedding geometry (or loaded artifact dict) cleanly into Euclidean/tangent features."""
    if isinstance(embeddings, dict):
        meta = {**(embeddings.get("metadata") or {}), **(metadata or {})}
        if geometry is None:
            geometry = meta.get("geometry") or embeddings.get("geometry", "euclidean")
        if curvature is None:
            curvature = meta.get("effective_curvature_magnitude")
            if curvature is None:
                curvature = embeddings.get("curvature")
        embeddings = embeddings["embeddings"]
    else:
        meta = metadata or {}
    g = normalize_geometry(geometry or "euclidean")
    if curvature is not None:
        c = float(curvature)
    elif "effective_curvature_magnitude" in meta and meta["effective_curvature_magnitude"] is not None:
        c = float(meta["effective_curvature_magnitude"])
    else:
        c = 1.0
    has_radius = meta.get("representation_format") == "disk_center_plus_radius"
    centers, radii = (embeddings[:, :-1], embeddings[:, -1:]) if has_radius else (embeddings, None)
    if g == "hyperbolic":
        proj = poincare_logmap0(centers, curvature=c)
    elif g == "lorentz":
        proj = lorentz_logmap0(centers, curvature=c)
    elif g == "product":
        slices = meta.get("block_slices") or []
        geoms = meta.get("block_geoms") or []
        curvs = meta.get("block_curvatures") or []
        weights = meta.get("block_weights") or [1.0] * len(slices)
        if not (slices and len(slices) == len(geoms) == len(curvs) == len(weights)):
            raise ValueError("Product geometry requires block_slices, block_geoms, and block_curvatures in metadata")
        parts = []
        for (s, e), bg, bc, bw in zip(slices, geoms, curvs, weights):
            blk = centers[:, s:e]
            bg_n = normalize_geometry(bg)
            if bg_n == "hyperbolic":
                part = poincare_logmap0(blk, curvature=float(bc))
            elif bg_n == "lorentz":
                part = lorentz_logmap0(blk, curvature=float(bc))
            else:
                part = blk
            w_f = float(bw)
            if not math.isfinite(w_f) or w_f <= 0:
                raise ValueError("Product block weights must be finite and positive")
            parts.append(part if w_f == 1.0 else part * math.sqrt(w_f))
        proj = torch.cat(parts, dim=-1)
    else:
        proj = centers
    return torch.cat([proj, radii], dim=-1) if radii is not None else proj


def effective_rank(embeddings: torch.Tensor) -> tuple[float, float]:
    """Return Roy & Vetterli (2007) effective rank and normalized ratio (erank / dim) in [0, 1]."""
    if embeddings.ndim != 2 or embeddings.shape[0] < 2 or embeddings.shape[1] == 0:
        return 0.0, 0.0
    x = embeddings.detach().to(dtype=torch.float64, device="cpu")
    x = x - x.mean(dim=0, keepdim=True)
    scale = float(x.abs().max().item())
    if not math.isfinite(scale) or scale == 0.0:
        return 0.0, 0.0
    sv = torch.linalg.svdvals(x / scale)
    total = float(sv.sum().item())
    if not math.isfinite(total) or total <= 1e-15:
        return 0.0, 0.0
    p = (sv / total).clamp(min=1e-15)
    erank = math.exp(float(-(p * torch.log(p)).sum().item()))
    return erank, erank / max(1, x.shape[1])


def collision_rate(embeddings: torch.Tensor, decimals: int = 4) -> float:
    """Return fraction of nodes sharing an identical rounded coordinate vector."""
    t = embeddings.detach().cpu()
    if t.dtype in (torch.float16, torch.bfloat16):
        t = t.float()
    arr = np.round(t.numpy(), decimals=decimals)
    if len(arr) == 0:
        return 0.0
    arr[arr == 0] = 0.0
    view = np.ascontiguousarray(arr).view(np.dtype((np.void, arr.dtype.itemsize * arr.shape[1]))).ravel()
    _, counts = np.unique(view, return_counts=True)
    return float(counts[counts > 1].sum() / len(arr))


def fast_average_precision(y_true, y_score):
    scores, order = y_score.sort(descending=True)
    labels = y_true[order].bool()
    if not labels.any():
        return y_score.new_zeros(())
    ends = torch.cat((torch.where(scores[:-1] != scores[1:])[0] + 1, order.new_tensor([len(scores)])))
    counts = labels.cumsum(0)[ends - 1]
    return (counts.diff(prepend=counts.new_zeros(1)) * counts / ends).sum() / counts[-1]


@torch.no_grad()
def evaluate_mean_rank_and_map(dataset, embeddings, num_nodes, batch_size=128, directed=False,
                               geometry="hyperbolic", curvature=1.0, query_limit=0, query_seed=1,
                               *, block_spec=None, has_radius_column=False):
    """Return filtered mean positive rank (edge-weighted) and MAP (query-weighted)."""
    g = normalize_geometry(geometry)
    if g not in SUPPORTED_GEOMETRIES:
        raise ValueError(f"Unknown embedding geometry {geometry!r}")
    if num_nodes != len(embeddings) or num_nodes != dataset.num_nodes or batch_size < 1:
        raise ValueError("Graph and embedding sizes must match and batch size must be positive")
    adjacency = dataset.adjacency(directed)
    curv = curvature if g in ("hyperbolic", "lorentz") else None
    pts = embeddings[:, :-1] if has_radius_column else embeddings
    result = rank_neighbors(pts.detach().cpu().numpy(), adjacency, query_rows(adjacency, query_limit, query_seed),
                            curv, batch_size=min(32, batch_size), geometry=g, block_spec=block_spec)
    return result["mean_rank"], result["macro_average_precision"]


def evaluate_model(model, dataset, batch_size=64, directed=None, query_limit=0, query_seed=1):
    curvature = None if model.curvature is None else model.curvature.item()
    block_spec = None
    if model.geometry == "product":
        block_spec = (model.block_slices, model.block_geoms, model.block_curvatures, model.block_weights)
    return evaluate_mean_rank_and_map(
        dataset, model.coordinates().detach(), dataset.num_nodes,
        batch_size, dataset.directed if directed is None else directed,
        model.geometry, curvature, query_limit, query_seed,
        block_spec=block_spec, has_radius_column=getattr(model, "has_radius_column", False),
    )
