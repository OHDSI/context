from contextlib import contextmanager
import math

import torch
from hypll import nn as hnn
from hypll.manifolds.poincare_ball import Curvature, PoincareBall
from hypll.tensors import TangentTensor
from torch.nn import functional as F

from context.methods import normalize_geometry

SUPPORTED_GEOMETRIES = ("euclidean", "hyperbolic", "lorentz", "product")


@contextmanager
def scoped_torch_seed(seed: int, device: torch.device | str | None = None):
    """Deterministically seed CPU and (only when active) the target accelerator without mutating caller RNG state."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    cpu_state = torch.random.get_rng_state()
    mps_state = None
    cuda_state = None
    cuda_idx = None
    if dev.type == "mps" and torch.backends.mps.is_available():
        mps_state = torch.mps.get_rng_state()
    elif dev.type == "cuda" and torch.cuda.is_available():
        cuda_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        cuda_state = torch.cuda.get_rng_state(cuda_idx)
    try:
        torch.random.default_generator.manual_seed(int(seed))
        if mps_state is not None:
            torch.mps.manual_seed(int(seed))
        elif cuda_state is not None:
            torch.cuda.default_generators[cuda_idx].manual_seed(int(seed))
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)
        elif cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, cuda_idx)


def safe_clamp_min(x: torch.Tensor, min_val: float) -> torch.Tensor:
    """MPS-safe lower clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions."""
    if x.device.type == "mps" and 0.0 < abs(min_val) < 1e-5:
        return torch.maximum(x, x.new_tensor(min_val))
    return torch.clamp(x, min=min_val)


def safe_clamp_max(x: torch.Tensor, max_val: float) -> torch.Tensor:
    """MPS-safe upper clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions."""
    if x.device.type == "mps" and 0.0 < abs(max_val) < 1e-5:
        return torch.minimum(x, x.new_tensor(max_val))
    return torch.clamp(x, max=max_val)


def safe_clamp(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """MPS-safe two-sided clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions."""
    if x.device.type == "mps":
        return torch.minimum(torch.maximum(x, x.new_tensor(min_val)), x.new_tensor(max_val))
    return torch.clamp(x, min=min_val, max=max_val)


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


def _acosh_1p(delta: torch.Tensor) -> torch.Tensor:
    """Overflow-free, MPS-safe acosh(1 + delta) for delta >= 0 with finite zero-point gradients."""
    big_thresh = 1e14 if delta.dtype == torch.float64 else 1e7
    is_big = delta > big_thresh
    d_small = torch.where(is_big, torch.zeros_like(delta), delta)
    inner = d_small * (d_small + 2.0)
    if torch.is_grad_enabled():
        eps = 1e-24 if d_small.dtype == torch.float64 else 1e-14
        root = torch.sqrt(inner + eps)
    else:
        root = torch.sqrt(inner)
    acosh_small = torch.log1p(d_small + root)
    d_big = torch.where(is_big, delta, torch.ones_like(delta))
    acosh_big = torch.log(d_big) + math.log(2.0) + torch.log1p(1.0 / d_big)
    return torch.where(is_big, acosh_big, acosh_small)


def lorentz_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Elementwise exact geodesic distance on the Lorentz hyperboloid L_c^d from unconstrained space coords."""
    c = _check_curvature(curvature)
    sqrt_c = math.sqrt(c)
    inv_c = 1.0 / c
    orig_dtype = torch.result_type(left, right)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    if left.dtype != comp_dtype:
        left = left.to(comp_dtype)
    if right.dtype != comp_dtype:
        right = right.to(comp_dtype)
    u_sq = left.square().sum(dim=-1)
    v_sq = right.square().sum(dim=-1)
    tl = torch.sqrt(inv_c + u_sq)
    tr = torch.sqrt(inv_c + v_sq)
    # 3-regime cancellation-free identity for delta = -c * <x, y>_L - 1 >= 0:
    #   (A) Both away from origin (c*r^2 > 1e-2): exact polar factorization
    #       (A - B)^2 / (2AB) + 0.5*c*r_u*r_v*||u_hat - v_hat||^2, A = t_u + r_u, B = t_v + r_v
    #       eliminates catastrophic O(||x||^2) cancellation even at ||x|| = 1e6 in float32.
    #   (B) Both near origin (c*r^2 <= 1e-2): 0.5*c*(||u - v||^2 - (t_u - t_v)^2), smooth at 0.
    #   (C) One near, one far: c*(t_u*t_v - u.v) - 1 (at most 10% subtraction).
    thresh = 1e-2 * inv_c
    ru_safe = torch.sqrt(safe_clamp_min(u_sq, thresh))
    rv_safe = torch.sqrt(safe_clamp_min(v_sq, thresh))
    a_rad = tl + ru_safe
    b_rad = tr + rv_safe
    u_hat = left / ru_safe.unsqueeze(-1)
    v_hat = right / rv_safe.unsqueeze(-1)
    delta_polar = ((a_rad - b_rad).square() / (2.0 * a_rad * b_rad)) + (
        0.5 * c * ru_safe * rv_safe * (u_hat - v_hat).square().sum(dim=-1)
    )
    sq_diff = (left - right).square().sum(dim=-1)
    delta_cart = (0.5 * c * (sq_diff - (tl - tr).square())).clamp(min=0.0)
    delta_direct = (c * (tl * tr - (left * right).sum(dim=-1)) - 1.0).clamp(min=0.0)
    far_u = u_sq > thresh
    far_v = v_sq > thresh
    delta = torch.where(far_u & far_v, delta_polar, torch.where(~far_u & ~far_v, delta_cart, delta_direct))
    out = _acosh_1p(delta) / sqrt_c
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def _pairwise_sq_l2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    b_n = b.shape[0]
    d = a.shape[1]
    if a.shape[0] * b_n * d <= 16_000_000:
        return (a.unsqueeze(1) - b.unsqueeze(0)).square().sum(dim=-1)
    if not torch.is_grad_enabled() or a.device.type != "mps":
        return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square()
    # Cancellation-free chunked pairwise squared L2 with native MPS autograd and bounded peak memory
    chunk = max(1, 16_000_000 // max(1, b_n * d))
    parts = [
        (a[start:start + chunk].unsqueeze(1) - b.unsqueeze(0)).square().sum(dim=-1)
        for start in range(0, a.shape[0], chunk)
    ]
    return torch.cat(parts, dim=0)


def lorentz_pairwise_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Pairwise exact Lorentz geodesic distance matrix between left (B, d) and right (N, d)."""
    c = _check_curvature(curvature)
    sqrt_c = math.sqrt(c)
    inv_c = 1.0 / c
    orig_dtype = torch.result_type(left, right)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    if left.dtype != comp_dtype:
        left = left.to(comp_dtype)
    if right.dtype != comp_dtype:
        right = right.to(comp_dtype)
    u_sq = left.square().sum(dim=-1, keepdim=True)
    v_sq = right.square().sum(dim=-1).unsqueeze(0)
    tl = torch.sqrt(inv_c + u_sq)
    tr = torch.sqrt(inv_c + v_sq)
    thresh = 1e-2 * inv_c
    ru_safe = torch.sqrt(safe_clamp_min(u_sq, thresh))
    rv_safe = torch.sqrt(safe_clamp_min(v_sq, thresh))
    a_rad = tl + ru_safe
    b_rad = tr + rv_safe
    u_hat = left / ru_safe
    v_hat = right / rv_safe.transpose(0, 1)
    delta_polar = ((a_rad - b_rad).square() / (2.0 * a_rad * b_rad)) + (
        0.5 * c * ru_safe * rv_safe * _pairwise_sq_l2(u_hat, v_hat)
    )
    sq_diff = _pairwise_sq_l2(left, right)
    delta_cart = (0.5 * c * (sq_diff - (tl - tr).square())).clamp(min=0.0)
    delta_direct = (c * (tl * tr - (left @ right.T)) - 1.0).clamp(min=0.0)
    far_u = u_sq > thresh
    far_v = v_sq > thresh
    delta = torch.where(far_u & far_v, delta_polar, torch.where(~far_u & ~far_v, delta_cart, delta_direct))
    out = _acosh_1p(delta) / sqrt_c
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def poincare_to_lorentz(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Isometric diffeomorphism from Poincaré ball B_c^d to Lorentz spatial coordinates z in R^d."""
    c = _check_curvature(curvature)
    orig_dtype = points.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    sq = points.square().sum(dim=-1, keepdim=True).clamp(max=(1.0 - eps) / c)
    out = (2.0 * points) / safe_clamp_min(1.0 - c * sq, eps)
    if out.dtype != orig_dtype:
        if orig_dtype == torch.float16:
            fmax = float(torch.finfo(orig_dtype).max)
            out = out.clamp(min=-fmax, max=fmax)
        out = out.to(orig_dtype)
    return out


def lorentz_to_poincare(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric diffeomorphism from Lorentz spatial coordinates z in R^d to Poincaré ball B_c^d."""
    c = _check_curvature(curvature)
    orig_dtype = points.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    sqrt_c = math.sqrt(c)
    t = torch.sqrt((1.0 / c) + points.square().sum(dim=-1, keepdim=True))
    out = points / safe_clamp_min(1.0 + sqrt_c * t, eps)
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def poincare_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric logarithmic map at origin from Poincaré ball B_c^d to unit-metric tangent space (||v||_2 = d(0, x))."""
    sqrt_c = math.sqrt(_check_curvature(curvature))
    orig_dtype = points.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    norm = safe_clamp_min(torch.linalg.vector_norm(points, dim=-1, keepdim=True), eps)
    scaled = safe_clamp(sqrt_c * norm, 0.0, 1.0 - 1e-5)
    out = (2.0 * torch.atanh(scaled) / (sqrt_c * norm)) * points
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def lorentz_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Exact logarithmic map at origin from Lorentz spatial coordinates to tangent space T_0 L_c^d."""
    sqrt_c = math.sqrt(_check_curvature(curvature))
    orig_dtype = points.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    norm = safe_clamp_min(torch.linalg.vector_norm(points, dim=-1, keepdim=True), eps)
    dist = torch.asinh(sqrt_c * norm) / sqrt_c
    out = (dist / norm) * points
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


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
        if torch.is_grad_enabled():
            eps = 1e-24 if sq_total.dtype == torch.float64 else 1e-14
            return torch.sqrt(sq_total.clamp(min=0.0) + eps)
        return torch.sqrt(sq_total.clamp(min=0.0))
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
            if torch.is_grad_enabled():
                eps = 1e-24 if sq.dtype == torch.float64 else 1e-14
                return torch.sqrt(sq.clamp(min=0.0) + eps)
            return torch.sqrt(sq.clamp(min=0.0))
        chord = _safe_l2(left, right)
        c = self.curvature
        if c is None:
            return chord if self.distance_scale == 1.0 else chord * self.distance_scale
        return _ball_distance(chord, _margin(left, c), _margin(right, c), c)

    def _lookup(self, indices):
        has_radius = getattr(self, "has_radius_column", False)
        pad = None if has_radius else self.root_concept_index
        points = F.embedding(indices, self.coordinates(), padding_idx=pad,
                             sparse=getattr(self, "sparse_gradients", False))
        if self.root_concept_index is not None and (has_radius or points.device.type == "mps"):
            mask = (indices == self.root_concept_index).unsqueeze(-1)
            if has_radius:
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
        if self.has_radius_column:
            # Keep [center, radius] as a plain nn.Parameter so Riemannian optimizers never project the radius column into the ball
            self.weight = torch.nn.Parameter(self.weight.tensor.detach().clone())
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            w = self.coordinates()
            tangent = TangentTensor(data=torch.empty_like(w).uniform_(-0.001, 0.001),
                                    manifold_points=None, manifold=self.manifold, man_dim=-1)
            w.copy_(self.manifold.expmap(tangent).tensor)
            if getattr(self, "has_radius_column", False):
                w[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    @property
    def curvature(self):
        return self.manifold.c()

    def coordinates(self):
        return getattr(self.weight, "tensor", self.weight)


class LorentzEmbedding(_EdgeDistances, torch.nn.Embedding):
    """Unconstrained Lorentz hyperboloid embedding (space coords z in R^d; time t = sqrt(1/c + ||z||^2))."""

    geometry = "lorentz"

    def __init__(self, num_embeddings, embedding_dim, curvature=1.0, root_concept_index=None, *, has_radius_column=False):
        c_raw = _check_curvature(curvature)
        c = torch.tensor(c_raw, dtype=torch.float32).item()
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
        coord_width = embedding_dim - (1 if self.has_radius_column else 0)
        self.block_slices = list(block_slices) if block_slices is not None else [(0, coord_width)]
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
        if isinstance(distance_scale, bool) or distance_scale is None or not math.isfinite(float(distance_scale)) or float(distance_scale) <= 0:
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
        c_raw = _check_curvature(curvature)
        curvature = torch.tensor(c_raw, dtype=torch.float32).item()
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
