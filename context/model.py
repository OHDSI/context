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


def _is_bool(value) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_" or str(getattr(value, "dtype", "")) in ("bool", "torch.bool")


def safe_clamp_min(x: torch.Tensor, min_val: float) -> torch.Tensor:
    """MPS-safe lower clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions."""
    if x.device.type == "mps":
        return torch.maximum(x, x.new_tensor(min_val))
    return torch.clamp(x, min=min_val)


def safe_clamp_max(x: torch.Tensor, max_val: float) -> torch.Tensor:
    """MPS-safe upper clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions."""
    if x.device.type == "mps":
        return torch.minimum(x, x.new_tensor(max_val))
    return torch.clamp(x, max=max_val)


def safe_clamp(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """MPS-safe two-sided clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions."""
    if x.device.type == "mps":
        return torch.minimum(torch.maximum(x, x.new_tensor(min_val)), x.new_tensor(max_val))
    return torch.clamp(x, min=min_val, max=max_val)


def _check_curvature(curvature) -> float:
    if curvature is None or _is_bool(curvature) or getattr(curvature, "ndim", 0) != 0:
        raise ValueError("Curvature magnitude must be finite and positive")
    try:
        c = float(curvature)
    except (TypeError, ValueError) as error:
        raise ValueError("Curvature magnitude must be finite and positive") from error
    if not math.isfinite(c) or c <= 0:
        raise ValueError("Curvature magnitude must be finite and positive")
    return c


def validate_product_spec(block_slices, block_geoms, block_curvatures, block_weights, coord_width: int):
    """Validate and normalize product-manifold block_spec=(slices, geoms, curvs, weights)."""
    if (
        not isinstance(block_slices, (list, tuple))
        or not isinstance(block_geoms, (list, tuple))
        or not isinstance(block_curvatures, (list, tuple))
        or not isinstance(block_weights, (list, tuple))
        or not block_slices
        or not (len(block_slices) == len(block_geoms) == len(block_curvatures) == len(block_weights))
    ):
        raise ValueError(
            "Product manifold requires non-empty equal-length block_slices, block_geoms, block_curvatures, and block_weights"
        )
    norm_slices = []
    norm_geoms = []
    norm_curvs = []
    norm_weights = []
    for sl, bg, bc, bw in zip(block_slices, block_geoms, block_curvatures, block_weights):
        if not isinstance(sl, (list, tuple)) or len(sl) != 2:
            raise ValueError(f"Invalid product block slice {sl!r}")
        s, e = sl
        if _is_bool(s) or _is_bool(e) or not (isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= coord_width):
            raise ValueError(f"Product block slice {(s, e)!r} is out of bounds for width {coord_width}")
        bg_n = normalize_geometry(bg)
        if bg_n not in ("euclidean", "hyperbolic", "lorentz"):
            raise ValueError(f"Unsupported product block geometry {bg!r}")
        if bg_n in ("hyperbolic", "lorentz"):
            bc_f = _check_curvature(bc)
        else:
            if bc is None or _is_bool(bc) or getattr(bc, "ndim", 0) != 0:
                raise ValueError("Euclidean product block curvature must be 0.0")
            try:
                bc_f = float(bc)
            except (TypeError, ValueError) as error:
                raise ValueError("Euclidean product block curvature must be 0.0") from error
            if not math.isfinite(bc_f) or bc_f != 0.0:
                raise ValueError(f"Euclidean product block curvature must be 0.0, got {bc!r}")
        if bw is None or _is_bool(bw) or getattr(bw, "ndim", 0) != 0:
            raise ValueError("Product block weights must be finite and positive")
        try:
            bw_f = float(bw)
        except (TypeError, ValueError) as error:
            raise ValueError("Product block weights must be finite and positive") from error
        if not math.isfinite(bw_f) or bw_f <= 0:
            raise ValueError("Product block weights must be finite and positive")
        norm_slices.append((s, e))
        norm_geoms.append(bg_n)
        norm_curvs.append(bc_f)
        norm_weights.append(bw_f)
    return norm_slices, norm_geoms, norm_curvs, norm_weights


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
    rad_term = (a_rad - b_rad) / (torch.sqrt(2.0 * a_rad) * torch.sqrt(b_rad))
    ang_scale = math.sqrt(0.5 * c) * torch.sqrt(ru_safe) * torch.sqrt(rv_safe)
    ang_vec = ang_scale.unsqueeze(-1) * (u_hat - v_hat)
    delta_polar = rad_term.square() + ang_vec.square().sum(dim=-1)
    far_u = u_sq > thresh
    far_v = v_sq > thresh
    use_polar = far_u & far_v
    both_near = (~far_u) & (~far_v)
    mixed = (~use_polar) & (~both_near)
    zero_l = torch.zeros_like(left)
    zero_r = torch.zeros_like(right)
    lc = torch.where(both_near.unsqueeze(-1), left, zero_l)
    rc = torch.where(both_near.unsqueeze(-1), right, zero_r)
    tlc = torch.sqrt(inv_c + lc.square().sum(dim=-1))
    trc = torch.sqrt(inv_c + rc.square().sum(dim=-1))
    delta_cart = safe_clamp_min(0.5 * c * ((lc - rc).square().sum(dim=-1) - (tlc - trc).square()), 0.0)
    ld = torch.where(mixed.unsqueeze(-1), left, zero_l)
    rd = torch.where(mixed.unsqueeze(-1), right, zero_r)
    tld = torch.sqrt(inv_c + ld.square().sum(dim=-1))
    trd = torch.sqrt(inv_c + rd.square().sum(dim=-1))
    delta_direct = safe_clamp_min(c * (tld * trd - (ld * rd).sum(dim=-1)) - 1.0, 0.0)
    delta = torch.where(use_polar, delta_polar, torch.where(both_near, delta_cart, delta_direct))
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


def _scaled_pairwise_sq_l2(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Compute (scale[..., None] * (a[:, None, :] - b[None, :, :])).square().sum(-1) with bounded peak memory."""
    b_n = b.shape[0]
    d = a.shape[1]
    if a.shape[0] * b_n * d <= 16_000_000:
        return (scale.unsqueeze(-1) * (a.unsqueeze(1) - b.unsqueeze(0))).square().sum(dim=-1)
    chunk = max(1, 16_000_000 // max(1, b_n * d))
    parts = [
        (scale[start:start + chunk].unsqueeze(-1) * (a[start:start + chunk].unsqueeze(1) - b.unsqueeze(0))).square().sum(dim=-1)
        for start in range(0, a.shape[0], chunk)
    ]
    return torch.cat(parts, dim=0)


def _pairwise_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if torch.is_grad_enabled() and left.device.type == "mps":
        orig_dtype = torch.result_type(left, right)
        comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        l_c = left.to(comp_dtype) if left.dtype != comp_dtype else left
        r_c = right.to(comp_dtype) if right.dtype != comp_dtype else right
        eps = 1e-24 if comp_dtype == torch.float64 else 1e-12
        out = torch.sqrt(safe_clamp_min(_pairwise_sq_l2(l_c, r_c), 0.0) + eps)
        return out.to(orig_dtype) if out.dtype != orig_dtype else out
    return torch.cdist(left, right, compute_mode="donot_use_mm_for_euclid_dist")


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
    rad_term = (a_rad - b_rad) / (torch.sqrt(2.0 * a_rad) * torch.sqrt(b_rad))
    if torch.is_grad_enabled():
        ang_scale = math.sqrt(0.5 * c) * torch.sqrt(ru_safe) * torch.sqrt(rv_safe)
        delta_polar = rad_term.square() + _scaled_pairwise_sq_l2(u_hat, v_hat, ang_scale)
    else:
        delta_polar = rad_term.square() + (0.5 * c * ru_safe * rv_safe * _pairwise_sq_l2(u_hat, v_hat))
    far_u = u_sq > thresh
    far_v = v_sq > thresh
    use_polar = far_u & far_v
    both_near = (~far_u) & (~far_v)
    zero_l = torch.zeros_like(left)
    zero_r = torch.zeros_like(right)
    near_u = ~far_u
    near_v_col = ~far_v.transpose(0, 1)
    lc = torch.where(near_u, left, zero_l)
    rc = torch.where(near_v_col, right, zero_r)
    tlc = torch.sqrt(inv_c + lc.square().sum(dim=-1, keepdim=True))
    trc = torch.sqrt(inv_c + rc.square().sum(dim=-1).unsqueeze(0))
    delta_cart = safe_clamp_min(0.5 * c * (_pairwise_sq_l2(lc, rc) - (tlc - trc).square()), 0.0)
    lf = torch.where(far_u, left, zero_l)
    rf = torch.where(far_v.transpose(0, 1), right, zero_r)
    tlf = torch.where(far_u, tl, torch.zeros_like(tl))
    trf = torch.where(far_v, tr, torch.zeros_like(tr))
    tln = torch.where(near_u, tl, torch.zeros_like(tl))
    trn = torch.where(near_v_col.transpose(0, 1), tr, torch.zeros_like(tr))
    dot_mixed = (lf @ rc.T) + (lc @ rf.T)
    prod_t_mixed = (tlf * trn) + (tln * trf)
    delta_direct = safe_clamp_min(c * (prod_t_mixed - dot_mixed) - 1.0, 0.0)
    delta = torch.where(use_polar, delta_polar, torch.where(both_near, delta_cart, delta_direct))
    out = _acosh_1p(delta) / sqrt_c
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def poincare_to_lorentz(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Isometric diffeomorphism from Poincaré ball B_c^d to Lorentz spatial coordinates z in R^d."""
    c = _check_curvature(curvature)
    orig_dtype = points.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    sq = safe_clamp_max(points.square().sum(dim=-1, keepdim=True), (1.0 - eps) / c)
    out = (2.0 * points) / safe_clamp_min(1.0 - c * sq, eps)
    if out.dtype != orig_dtype:
        if orig_dtype == torch.float16:
            fmax = float(torch.finfo(orig_dtype).max)
            out = safe_clamp(out, -fmax, fmax)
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
        return _pairwise_l2(left, right)
    if g == "hyperbolic":
        c = _check_curvature(curvature)
        chord = _pairwise_l2(left, right)
        return _ball_distance(chord, _margin(left, c)[:, None],
                              _margin(right, c)[None, :], c)
    if g == "lorentz":
        return lorentz_pairwise_distance(left, right, curvature=_check_curvature(curvature))
    if g == "product":
        if block_spec is None or not isinstance(block_spec, (list, tuple)) or len(block_spec) != 4:
            raise ValueError("Product geometry pairwise_distance requires block_spec=(slices, geoms, curvs, weights)")
        if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
            raise ValueError("Expected 2-D coordinate matrices with matching widths")
        slices, geoms, curvs, weights = validate_product_spec(*block_spec, left.shape[1])
        sq_total = torch.zeros((left.shape[0], right.shape[0]), dtype=left.dtype, device=left.device)
        for (s, e), bg, bc, bw in zip(slices, geoms, curvs, weights):
            dk = pairwise_distance(left[:, s:e], right[:, s:e], curvature=bc if bg != "euclidean" else None, geometry=bg)
            sq_total = sq_total + float(bw) * (dk * dk)
        if torch.is_grad_enabled():
            eps = 1e-24 if sq_total.dtype == torch.float64 else 1e-14
            return torch.sqrt(safe_clamp_min(sq_total, 0.0) + eps)
        return torch.sqrt(safe_clamp_min(sq_total, 0.0))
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
                return torch.sqrt(safe_clamp_min(sq, 0.0) + eps)
            return torch.sqrt(safe_clamp_min(sq, 0.0))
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
        if coord_width < 1:
            raise ValueError("Product manifold requires positive coordinate width")
        raw_slices = list(block_slices) if block_slices is not None else [(0, coord_width)]
        raw_geoms = list(block_geoms) if block_geoms is not None else ["euclidean"] * len(raw_slices)
        raw_curvs = list(block_curvatures) if block_curvatures is not None else [0.0] * len(raw_slices)
        raw_weights = list(block_weights) if block_weights is not None else [1.0] * len(raw_slices)
        self.block_slices, self.block_geoms, self.block_curvatures, self.block_weights = validate_product_spec(
            raw_slices, raw_geoms, raw_curvs, raw_weights, coord_width
        )
        super().__init__(num_embeddings, embedding_dim)
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.uniform_(-0.005, 0.005)
            for (s, e), bg, bc in zip(self.block_slices, self.block_geoms, self.block_curvatures):
                if bg == "hyperbolic":
                    blk = self.weight[:, s:e]
                    width = max(1, e - s)
                    scale = min(0.005, 0.005 / math.sqrt(bc * width))
                    blk.uniform_(-scale, scale)
                    max_n = 0.985 / math.sqrt(bc)
                    nrm = safe_clamp_min(torch.linalg.vector_norm(blk, dim=-1, keepdim=True), 1e-12)
                    blk.mul_(safe_clamp_max(max_n / nrm, 1.0))
            if getattr(self, "has_radius_column", False):
                self.weight[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    def coordinates(self):
        return self.weight


class EuclideanEmbedding(_EdgeDistances, torch.nn.Embedding):
    geometry = "euclidean"
    curvature = None

    def __init__(self, num_embeddings, embedding_dim, root_concept_index=None, distance_scale=1.0, *, has_radius_column=False):
        if _is_bool(distance_scale) or distance_scale is None or getattr(distance_scale, "ndim", 0) != 0:
            raise ValueError("Euclidean distance scale must be finite and positive")
        try:
            ds_f = float(distance_scale)
        except (TypeError, ValueError) as error:
            raise ValueError("Euclidean distance scale must be finite and positive") from error
        if not math.isfinite(ds_f) or ds_f <= 0:
            raise ValueError("Euclidean distance scale must be finite and positive")
        self.distance_scale = ds_f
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
    if (
        _is_bool(num_embeddings) or _is_bool(embedding_dim)
        or not isinstance(num_embeddings, int) or not isinstance(embedding_dim, int)
        or num_embeddings < 1 or embedding_dim < 1
    ):
        raise ValueError("Embedding table dimensions must be positive integers")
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
