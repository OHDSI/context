import math

import torch
from hypll import nn as hnn
from hypll.manifolds.poincare_ball import Curvature, PoincareBall
from hypll.tensors import TangentTensor
from torch.nn import functional as F

from context.methods import normalize_geometry

SUPPORTED_GEOMETRIES = ("euclidean", "hyperbolic", "lorentz", "product")


def _check_curvature(curvature) -> float:
    if curvature is None or isinstance(curvature, bool):
        raise ValueError("Curvature magnitude must be finite and positive")
    c = float(curvature)
    if not math.isfinite(c) or c <= 0:
        raise ValueError("Curvature magnitude must be finite and positive")
    return c


def _ball_distance(chord, left_margin, right_margin, curvature):
    sqrt_c = curvature ** 0.5
    return (2 / sqrt_c) * torch.asinh(sqrt_c * chord / (left_margin.sqrt() * right_margin.sqrt()))


def _margin(points, curvature):
    return 1 - curvature * points.square().sum(dim=-1)


def lorentz_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Elementwise exact geodesic distance on the Lorentz hyperboloid L_c^d from unconstrained space coords."""
    c = _check_curvature(curvature)
    sqrt_c = math.sqrt(c)
    tl = torch.sqrt((1.0 / c) + left.square().sum(dim=-1))
    tr = torch.sqrt((1.0 / c) + right.square().sum(dim=-1))
    sq_diff = (left - right).square().sum(dim=-1)
    delta = (0.5 * c * (sq_diff - (tl - tr).square())).clamp(min=0.0)
    return torch.log1p(delta + torch.sqrt((delta * (delta + 2.0)).clamp(min=1e-12))) / sqrt_c


def lorentz_pairwise_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Pairwise exact Lorentz geodesic distance matrix between left (B, d) and right (N, d)."""
    c = _check_curvature(curvature)
    sqrt_c = math.sqrt(c)
    tl = torch.sqrt((1.0 / c) + left.square().sum(dim=-1, keepdim=True))
    tr = torch.sqrt((1.0 / c) + right.square().sum(dim=-1)).unsqueeze(0)
    sq_diff = torch.cdist(left, right, compute_mode="donot_use_mm_for_euclid_dist").square()
    delta = (0.5 * c * (sq_diff - (tl - tr).square())).clamp(min=0.0)
    return torch.log1p(delta + torch.sqrt(delta * (delta + 2.0))) / sqrt_c


def poincare_to_lorentz(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Isometric diffeomorphism from Poincaré ball B_c^d to Lorentz spatial coordinates z in R^d."""
    c = _check_curvature(curvature)
    sq = points.square().sum(dim=-1, keepdim=True).clamp(max=(1.0 - eps) / c)
    return (2.0 * points) / (1.0 - c * sq).clamp(min=eps)


def lorentz_to_poincare(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric diffeomorphism from Lorentz spatial coordinates z in R^d to Poincaré ball B_c^d."""
    c = _check_curvature(curvature)
    sqrt_c = math.sqrt(c)
    t = torch.sqrt((1.0 / c) + points.square().sum(dim=-1, keepdim=True))
    return points / (1.0 + sqrt_c * t).clamp(min=eps)


def poincare_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric logarithmic map at origin from Poincaré ball B_c^d to unit-metric tangent space (||v||_2 = d(0, x))."""
    sqrt_c = math.sqrt(_check_curvature(curvature))
    norm = torch.linalg.vector_norm(points, dim=-1, keepdim=True).clamp(min=eps)
    scaled = (sqrt_c * norm).clamp(max=1.0 - 1e-5)
    return (2.0 * torch.atanh(scaled) / (sqrt_c * norm)) * points


def lorentz_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Exact logarithmic map at origin from Lorentz spatial coordinates to tangent space T_0 L_c^d."""
    sqrt_c = math.sqrt(_check_curvature(curvature))
    norm = torch.linalg.vector_norm(points, dim=-1, keepdim=True).clamp(min=eps)
    dist = torch.asinh(sqrt_c * norm) / sqrt_c
    return (dist / norm) * points


def pairwise_distance(left, right, curvature=None, *, geometry=None, block_spec=None):
    """Pairwise geodesic distance matrix supporting Euclidean, Poincaré, Lorentz, and Product manifolds."""
    g = normalize_geometry(geometry) if geometry is not None else ("hyperbolic" if curvature is not None else "euclidean")
    if g == "euclidean":
        return torch.cdist(left, right, compute_mode="donot_use_mm_for_euclid_dist")
    if g == "hyperbolic":
        c = _check_curvature(curvature)
        chord = torch.cdist(left, right, compute_mode="donot_use_mm_for_euclid_dist")
        return _ball_distance(chord, _margin(left, c)[:, None],
                              _margin(right, c)[None, :], c)
    if g == "lorentz":
        return lorentz_pairwise_distance(left, right, curvature=_check_curvature(curvature))
    if g == "product":
        if not block_spec:
            return torch.cdist(left, right, compute_mode="donot_use_mm_for_euclid_dist")
        slices, geoms, curvs, weights = block_spec
        sq_total = torch.zeros((left.shape[0], right.shape[0]), dtype=left.dtype, device=left.device)
        for (s, e), bg, bc, bw in zip(slices, geoms, curvs, weights):
            dk = pairwise_distance(left[:, s:e], right[:, s:e], curvature=bc if bg != "euclidean" else None, geometry=bg)
            sq_total = sq_total + float(bw) * (dk * dk)
        return torch.sqrt(sq_total.clamp(min=1e-12))
    raise ValueError(f"Unknown embedding geometry {g!r}")


def _safe_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    diff = left - right
    if torch.is_grad_enabled():
        return torch.sqrt(diff.square().sum(dim=-1) + 1e-12)
    return torch.linalg.vector_norm(diff, dim=-1)


class _EdgeDistances:
    has_radius_column: bool = False

    def forward(self, edges: torch.Tensor, targets=None) -> torch.Tensor:
        if targets is None:
            sources, targets = edges.unbind(dim=-1)
        else:
            sources = edges
        left = self._lookup(sources)
        right = self._lookup(targets)
        if getattr(self, "has_radius_column", False):
            left = left[..., :-1]
            right = right[..., :-1]
        if self.geometry == "lorentz":
            return lorentz_distance(left, right, float(self.curvature.item()))
        if self.geometry == "product":
            sq = torch.zeros(left.shape[:-1], dtype=left.dtype, device=left.device)
            for (s, e), bg, bc, bw in zip(self.block_slices, self.block_geoms, self.block_curvatures, self.block_weights):
                lb, rb = left[..., s:e], right[..., s:e]
                if bg == "lorentz":
                    dk = lorentz_distance(lb, rb, bc)
                elif bg == "hyperbolic":
                    chord_b = _safe_l2(lb, rb)
                    dk = _ball_distance(chord_b, _margin(lb, bc), _margin(rb, bc), bc)
                else:
                    dk = _safe_l2(lb, rb)
                sq = sq + float(bw) * (dk * dk)
            return torch.sqrt(sq.clamp(min=1e-12))
        chord = _safe_l2(left, right)
        c = self.curvature
        if c is None:
            return chord if self.distance_scale == 1.0 else chord * self.distance_scale
        return _ball_distance(chord, _margin(left, c), _margin(right, c), c)

    def _lookup(self, indices):
        pad = None if getattr(self, "has_radius_column", False) else self.root_concept_index
        points = F.embedding(indices, self.coordinates(), padding_idx=pad,
                             sparse=getattr(self, "sparse_gradients", False))
        if points.device.type == "mps" and self.root_concept_index is not None:
            mask = (indices == self.root_concept_index).unsqueeze(-1)
            if getattr(self, "has_radius_column", False):
                centers = points[..., :-1].masked_fill(mask, 0.0)
                points = torch.cat([centers, points[..., -1:]], dim=-1)
            else:
                points = points.masked_fill(mask, 0.0)
        return points

    def _anchor(self, root_concept_index):
        if root_concept_index is not None:
            if not 0 <= root_concept_index < self.num_embeddings:
                raise ValueError("Root index is outside the embedding table")
            with torch.no_grad():
                if getattr(self, "has_radius_column", False):
                    self.coordinates()[root_concept_index, :-1].zero_()
                else:
                    self.coordinates()[root_concept_index].zero_()
        self.root_concept_index = root_concept_index


class PoincareEmbedding(_EdgeDistances, hnn.HEmbedding):
    geometry = "hyperbolic"

    def __init__(self, num_embeddings, embedding_dim, manifold: PoincareBall, root_concept_index=None, *, has_radius_column=False):
        self.has_radius_column = bool(has_radius_column)
        super().__init__(num_embeddings, embedding_dim, manifold)
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            tangent = TangentTensor(data=torch.empty_like(self.weight.tensor).uniform_(-0.001, 0.001),
                                    manifold_points=None, manifold=self.manifold, man_dim=-1)
            self.weight.copy_(self.manifold.expmap(tangent).tensor)
            if getattr(self, "has_radius_column", False):
                self.weight.tensor[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    @property
    def curvature(self):
        return self.manifold.c()

    def coordinates(self):
        return self.weight.tensor


class LorentzEmbedding(_EdgeDistances, torch.nn.Embedding):
    """Unconstrained Lorentz hyperboloid embedding (space coords z in R^d; time t = sqrt(1/c + ||z||^2))."""

    geometry = "lorentz"

    def __init__(self, num_embeddings, embedding_dim, curvature=1.0, root_concept_index=None, *, has_radius_column=False):
        c = torch.tensor(float(curvature), dtype=torch.float32).item()
        if not math.isfinite(c) or c <= 0:
            raise ValueError("Lorentz curvature magnitude must be finite and positive")
        self.distance_scale = 1.0
        self.has_radius_column = bool(has_radius_column)
        super().__init__(num_embeddings, embedding_dim)
        self.register_buffer("_curvature", torch.tensor(c, dtype=torch.float32))
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.uniform_(-0.01, 0.01)
            if getattr(self, "has_radius_column", False):
                self.weight[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    @property
    def curvature(self):
        return self._curvature

    def coordinates(self):
        return self.weight


class ProductManifoldEmbedding(_EdgeDistances, torch.nn.Embedding):
    """Factorized Riemannian Product Manifold combining arbitrary Poincaré, Lorentz, and Euclidean blocks."""

    geometry = "product"
    curvature = None

    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        block_slices=None,
        block_geoms=None,
        block_curvatures=None,
        block_weights=None,
        root_concept_index=None,
        *,
        has_radius_column=False,
    ):
        self.distance_scale = 1.0
        self.has_radius_column = bool(has_radius_column)
        self.block_slices = list(block_slices) if block_slices is not None else [(0, embedding_dim)]
        self.block_geoms = [normalize_geometry(g) for g in (block_geoms if block_geoms is not None else ["euclidean"] * len(self.block_slices))]
        self.block_curvatures = [float(x) for x in (block_curvatures if block_curvatures is not None else [0.0] * len(self.block_slices))]
        self.block_weights = [float(x) for x in (block_weights if block_weights is not None else [1.0] * len(self.block_slices))]
        super().__init__(num_embeddings, embedding_dim)
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.uniform_(-0.005, 0.005)
            if getattr(self, "has_radius_column", False):
                self.weight[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    def coordinates(self):
        return self.weight


class EuclideanEmbedding(_EdgeDistances, torch.nn.Embedding):
    geometry = "euclidean"
    curvature = None

    def __init__(self, num_embeddings, embedding_dim, root_concept_index=None, distance_scale=1.0, *, has_radius_column=False):
        if not math.isfinite(distance_scale) or distance_scale <= 0:
            raise ValueError("Euclidean distance scale must be finite and positive")
        self.distance_scale = float(distance_scale)
        self.has_radius_column = bool(has_radius_column)
        super().__init__(num_embeddings, embedding_dim)
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.uniform_(-0.001, 0.001)
            if getattr(self, "has_radius_column", False):
                self.weight[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    def coordinates(self):
        return self.weight


def create_embedding(
    num_embeddings,
    embedding_dim,
    geometry="hyperbolic",
    curvature=1.0,
    root_concept_index=None,
    euclidean_distance_scale=1.0,
    *,
    block_slices=None,
    block_geoms=None,
    block_curvatures=None,
    block_weights=None,
    has_radius_column=False,
):
    if num_embeddings < 1 or embedding_dim < 1:
        raise ValueError("Embedding table dimensions must be positive")
    if has_radius_column and embedding_dim < 2:
        raise ValueError("Disk representation requires embedding_dim >= 2 (center + radius)")
    g = normalize_geometry(geometry)
    if g == "euclidean":
        model = EuclideanEmbedding(
            num_embeddings, embedding_dim, root_concept_index, euclidean_distance_scale,
            has_radius_column=has_radius_column,
        )
    elif g == "lorentz":
        model = LorentzEmbedding(
            num_embeddings, embedding_dim, curvature, root_concept_index,
            has_radius_column=has_radius_column,
        )
    elif g == "product":
        model = ProductManifoldEmbedding(
            num_embeddings, embedding_dim, block_slices, block_geoms, block_curvatures, block_weights,
            root_concept_index, has_radius_column=has_radius_column,
        )
    elif g == "hyperbolic":
        curvature = torch.tensor(float(curvature), dtype=torch.float32).item()
        if not math.isfinite(curvature) or curvature <= 0:
            raise ValueError("Poincaré curvature magnitude must be finite and positive")
        manifold = PoincareBall(c=Curvature(curvature, constraining_strategy=torch.nn.Identity()))
        model = PoincareEmbedding(
            num_embeddings, embedding_dim, manifold, root_concept_index,
            has_radius_column=has_radius_column,
        )
    else:
        raise ValueError(f"Unknown embedding geometry {geometry!r}")
    return model
