from contextlib import contextmanager
import math

import numpy as np
import torch
from hypll import nn as hnn
from hypll.manifolds.poincare_ball import Curvature, PoincareBall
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
    if isinstance(value, (bool, np.bool_)) or str(getattr(value, "dtype", "")) in ("bool", "torch.bool"):
        return True
    if isinstance(value, np.ndarray) and value.ndim == 0 and isinstance(value.item(), (bool, np.bool_)):
        return True
    return False


def _is_complex(value) -> bool:
    if isinstance(value, (complex, np.complexfloating)) or "complex" in str(getattr(value, "dtype", "")):
        return True
    if isinstance(value, np.ndarray) and value.ndim == 0 and isinstance(value.item(), (complex, np.complexfloating)):
        return True
    return False


class _SafeUpcastLowP(torch.autograd.Function):
    """Upcast float16/bfloat16 to float32 while clamping float16 backward gradients to finite bounds."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.orig_dtype = x.dtype
        return x.float()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        if ctx.orig_dtype == torch.float16:
            fmax = float(torch.finfo(torch.float16).max)
            grad_out = safe_clamp(grad_out, -fmax, fmax)
        return grad_out.to(ctx.orig_dtype)


def _safe_upcast_lowp(x: torch.Tensor) -> torch.Tensor:
    if x.dtype in (torch.float16, torch.bfloat16):
        return _SafeUpcastLowP.apply(x)
    return x


def _cast_back_lowp(out: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
    if out.dtype == orig_dtype:
        return out
    if orig_dtype == torch.float16:
        fmax = float(torch.finfo(orig_dtype).max)
        out = safe_clamp(out, -fmax, fmax)
    return out.to(orig_dtype)


def safe_clamp_min(x: torch.Tensor, min_val: float) -> torch.Tensor:
    """MPS-safe lower clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions and preserving NaNs."""
    if x.device.type == "mps":
        out = torch.maximum(x, x.new_tensor(min_val))
        return torch.where(torch.isnan(x), x, out)
    return torch.clamp(x, min=min_val)


def safe_clamp_max(x: torch.Tensor, max_val: float) -> torch.Tensor:
    """MPS-safe upper clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions and preserving NaNs."""
    if x.device.type == "mps":
        out = torch.minimum(x, x.new_tensor(max_val))
        return torch.where(torch.isnan(x), x, out)
    return torch.clamp(x, max=max_val)


def safe_clamp(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """MPS-safe two-sided clamp avoiding PyTorch 2.5 MPSGraph 6-decimal scalar-key cache collisions and preserving NaNs."""
    if x.device.type == "mps":
        out = torch.minimum(torch.maximum(x, x.new_tensor(min_val)), x.new_tensor(max_val))
        return torch.where(torch.isnan(x), x, out)
    return torch.clamp(x, min=min_val, max=max_val)


def _check_curvature(curvature, *, dtype: torch.dtype | None = None) -> float:
    if curvature is None or _is_bool(curvature) or _is_complex(curvature) or getattr(curvature, "ndim", 0) != 0:
        raise ValueError("Curvature magnitude must be finite and positive")
    try:
        c = float(curvature)
    except (TypeError, ValueError) as error:
        raise ValueError("Curvature magnitude must be finite and positive") from error
    if not math.isfinite(c) or c <= 0:
        raise ValueError("Curvature magnitude must be finite and positive")
    if dtype is not None:
        check_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        c_t = torch.tensor(c, dtype=check_dtype).item()
        inv_c_t = torch.tensor(1.0 / c, dtype=check_dtype).item() if c > 0 else float("inf")
        if not math.isfinite(c_t) or c_t <= 0 or not math.isfinite(inv_c_t):
            raise ValueError(f"Curvature magnitude {c!r} overflows/underflows {check_dtype}")
    return c


def poincare_project(x: torch.Tensor, c: float, max_scaled: float = 0.995) -> torch.Tensor:
    """MPS-, low-precision-, and overflow-safe open Poincaré ball projection keeping sqrt(c) * ||x|| <= max_scaled."""
    orig_dtype = x.dtype
    x_c = _safe_upcast_lowp(x)
    eps = 1e-15 if x_c.dtype == torch.float64 else 1e-12
    max_n = max_scaled / math.sqrt(c)
    scale = safe_clamp_min(x_c.abs().amax(dim=-1, keepdim=True), 1.0)
    x_s = x_c / scale
    n_s = safe_clamp_min(torch.linalg.vector_norm(x_s, dim=-1, keepdim=True), eps)
    ratio = (max_n / scale) / n_s
    out = torch.where(ratio < 1.0, (max_n / n_s) * x_s, x_c)
    return _cast_back_lowp(out, orig_dtype)


def poincare_euc_to_tangent(x: torch.Tensor, g: torch.Tensor, c: float) -> torch.Tensor:
    """MPS- and low-precision-safe exact Poincaré conformal Riemannian gradient scaling."""
    orig_dtype = torch.result_type(x, g)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    x_c = _safe_upcast_lowp(x).to(comp_dtype)
    g_c = _safe_upcast_lowp(g).to(comp_dtype)
    x2 = safe_clamp_max(x_c.square().sum(dim=-1, keepdim=True), (1.0 - 1e-5) / c)
    out = (((1.0 - c * x2) ** 2) * 0.25) * g_c
    return _cast_back_lowp(out, orig_dtype)


def poincare_mobius_add(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    """Cancellation-free MPS- and low-precision-safe Möbius addition on the Poincaré ball of curvature -c."""
    orig_dtype = torch.result_type(x, y)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    x_c = _safe_upcast_lowp(x).to(comp_dtype)
    y_c = _safe_upcast_lowp(y).to(comp_dtype)
    s_xy = x_c + y_c
    s_xy_sq = s_xy.square().sum(dim=-1, keepdim=True)
    mx = safe_clamp_min(1.0 - c * x_c.square().sum(dim=-1, keepdim=True), 0.0)
    my = safe_clamp_min(1.0 - c * y_c.square().sum(dim=-1, keepdim=True), 0.0)
    num = mx * s_xy + (c * s_xy_sq) * x_c
    den_eps = 1e-30 if comp_dtype == torch.float64 else 1e-20
    denom = safe_clamp_min(mx * my + c * s_xy_sq, den_eps)
    return _cast_back_lowp(num / denom, orig_dtype)


def poincare_expmap0(v: torch.Tensor, c: float) -> torch.Tensor:
    """MPS-, low-precision-, and overflow-safe exponential map at the origin of B_c^d."""
    orig_dtype = v.dtype
    v_c = _safe_upcast_lowp(v)
    eps = 1e-15 if v_c.dtype == torch.float64 else 1e-12
    tiny = float(torch.finfo(v_c.dtype).tiny)
    sqrt_c = math.sqrt(c)
    scale = safe_clamp_min(v_c.abs().amax(dim=-1, keepdim=True), 1.0)
    v_s = v_c / scale
    n_s = torch.linalg.vector_norm(v_s, dim=-1, keepdim=True)
    zero_v = n_s <= tiny
    small = (~zero_v) & (scale == 1.0) & (n_s < eps) & (sqrt_c * n_s < eps)
    n_safe = torch.where(zero_v | small, torch.ones_like(n_s), n_s)
    unit = torch.where(zero_v, torch.zeros_like(v_s), v_s / n_safe)
    log_arg = math.log(sqrt_c) + torch.log(scale) + torch.log(n_safe)
    arg = torch.exp(safe_clamp_max(log_arg, math.log(15.0)))
    mapped = torch.where(zero_v, torch.zeros_like(v_c), torch.where(small, v_c, (torch.tanh(arg) / sqrt_c) * unit))
    return _cast_back_lowp(poincare_project(mapped, c), orig_dtype)


def poincare_expmap(x: torch.Tensor, v: torch.Tensor, c: float, *, step_scale: float = 1.0) -> torch.Tensor:
    """MPS-, low-precision-, and overflow-safe exponential map on B_c^d (immune to MPSGraph clamp_min collisions)."""
    orig_dtype = torch.result_type(x, v)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    x_c = _safe_upcast_lowp(x).to(comp_dtype)
    v_c = _safe_upcast_lowp(v).to(comp_dtype)
    step_f = float(step_scale)
    if step_f == 0.0:
        return _cast_back_lowp(poincare_project(x_c, c), orig_dtype)
    abs_step = abs(step_f)
    sign_step = 1.0 if step_f > 0.0 else -1.0
    eps = 1e-15 if comp_dtype == torch.float64 else 1e-12
    tiny = float(torch.finfo(comp_dtype).tiny)
    sqrt_c = math.sqrt(c)
    x2 = safe_clamp_max(x_c.square().sum(dim=-1, keepdim=True), (1.0 - 1e-5) / c)
    lambda_x = 2.0 / safe_clamp_min(1.0 - c * x2, 1e-5)
    scale = safe_clamp_min(v_c.abs().amax(dim=-1, keepdim=True), 1.0)
    v_s = v_c / scale
    n_s = torch.linalg.vector_norm(v_s, dim=-1, keepdim=True)
    zero_v = n_s <= tiny
    n_safe = torch.where(zero_v, torch.ones_like(n_s), n_s)
    unit = torch.where(zero_v, torch.zeros_like(v_s), v_s / n_safe)
    coeff = 0.5 * sqrt_c * lambda_x
    log_arg = torch.log(coeff) + math.log(abs_step) + torch.log(scale) + torch.log(n_safe)
    arg = torch.exp(safe_clamp_max(log_arg, math.log(15.0)))
    small = (~zero_v) & (scale == 1.0) & (log_arg < math.log(eps))
    second = torch.where(
        zero_v,
        torch.zeros_like(v_c),
        torch.where(small, (0.5 * lambda_x * step_f) * v_c, (sign_step * torch.tanh(arg) / sqrt_c) * unit),
    )
    out = poincare_project(poincare_mobius_add(x_c, second, c), c)
    return _cast_back_lowp(out, orig_dtype)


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
        if _is_bool(s) or _is_bool(e) or not (isinstance(s, (int, np.integer)) and isinstance(e, (int, np.integer))):
            raise ValueError(f"Product block slice {(s, e)!r} is out of bounds for width {coord_width}")
        s_i, e_i = int(s), int(e)
        if not (0 <= s_i < e_i <= coord_width):
            raise ValueError(f"Product block slice {(s, e)!r} is out of bounds for width {coord_width}")
        if not isinstance(bg, str):
            raise ValueError(f"Unsupported product block geometry {bg!r}")
        bg_n = normalize_geometry(bg)
        if bg_n not in ("euclidean", "hyperbolic", "lorentz"):
            raise ValueError(f"Unsupported product block geometry {bg!r}")
        if bg_n in ("hyperbolic", "lorentz"):
            try:
                bc_f = _check_curvature(bc)
            except ValueError as error:
                raise ValueError(f"Product {bg_n} block curvature must be finite and positive") from error
        else:
            if bc is None or _is_bool(bc) or _is_complex(bc) or getattr(bc, "ndim", 0) != 0:
                raise ValueError("Euclidean product block curvature must be 0.0")
            try:
                bc_f = float(bc)
            except (TypeError, ValueError) as error:
                raise ValueError("Euclidean product block curvature must be 0.0") from error
            if not math.isfinite(bc_f) or bc_f != 0.0:
                raise ValueError(f"Euclidean product block curvature must be 0.0, got {bc!r}")
        if bw is None or _is_bool(bw) or _is_complex(bw) or getattr(bw, "ndim", 0) != 0:
            raise ValueError("Product block weights must be finite and positive")
        try:
            bw_f = float(bw)
        except (TypeError, ValueError) as error:
            raise ValueError("Product block weights must be finite and positive") from error
        if not math.isfinite(bw_f) or bw_f <= 0:
            raise ValueError("Product block weights must be finite and positive")
        norm_slices.append((s_i, e_i))
        norm_geoms.append(bg_n)
        norm_curvs.append(bc_f)
        norm_weights.append(bw_f)
    sorted_slices = sorted(norm_slices)
    for (_, prev_e), (cur_s, _) in zip(sorted_slices, sorted_slices[1:]):
        if prev_e > cur_s:
            raise ValueError(f"Product manifold block_slices must not overlap: {norm_slices!r}")
    return norm_slices, norm_geoms, norm_curvs, norm_weights


def _ball_distance(chord, left_margin, right_margin, curvature):
    sqrt_c = curvature ** 0.5
    return (2 / sqrt_c) * torch.asinh(sqrt_c * chord / (left_margin.sqrt() * right_margin.sqrt()))


def _margin(points, curvature):
    return 1 - curvature * points.square().sum(dim=-1)


def _asinh_safe(s: torch.Tensor) -> torch.Tensor:
    """Overflow-free asinh(s) for s >= 0 across full float32/float64 range."""
    big_thresh = 1e14 if s.dtype == torch.float64 else 1e7
    is_big = s > big_thresh
    s_small = torch.where(is_big, torch.zeros_like(s), s)
    s_big = torch.where(is_big, s, torch.ones_like(s))
    return torch.where(is_big, torch.log(s_big) + math.log(2.0), torch.asinh(s_small))


def lorentz_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Elementwise exact geodesic distance on the Lorentz hyperboloid L_c^d from unconstrained space coords."""
    orig_dtype = torch.result_type(left, right)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    inv_c = 1.0 / c
    left = _safe_upcast_lowp(left)
    right = _safe_upcast_lowp(right)
    if left.dtype != comp_dtype:
        left = left.to(comp_dtype)
    if right.dtype != comp_dtype:
        right = right.to(comp_dtype)
    u_sq = left.square().sum(dim=-1)
    v_sq = right.square().sum(dim=-1)
    tl = torch.sqrt(inv_c + u_sq)
    tr = torch.sqrt(inv_c + v_sq)
    # 3-regime cancellation- and overflow-free identity for s = sinh(sqrt(c)*d/2) = sqrt(delta/2) >= 0:
    #   (A) Both away from origin (c*r^2 > 1e-2): hypot(s_rad, ||s_ang_vec||) avoids both O(r^2)
    #       cancellation and O(c*r^2) overflow even at r=1e19 (f32) / r=1e154 (f64).
    #   (B) Both near origin (c*r^2 <= 1e-2): sqrt(0.25*c*(||u - v||^2 - (t_u - t_v)^2)).
    #   (C) One near, one far: sqrt(0.5*(c*(t_u*t_v - u.v) - 1)).
    thresh = 1e-2 * inv_c
    eps_s = 1e-24 if comp_dtype == torch.float64 else 1e-14
    ru_safe = torch.sqrt(safe_clamp_min(u_sq, thresh))
    rv_safe = torch.sqrt(safe_clamp_min(v_sq, thresh))
    a_rad = tl + ru_safe
    b_rad = tr + rv_safe
    u_hat = left / ru_safe.unsqueeze(-1)
    v_hat = right / rv_safe.unsqueeze(-1)
    s_rad = (a_rad - b_rad) / (2.0 * torch.sqrt(a_rad) * torch.sqrt(b_rad))
    ang_scale = 0.5 * sqrt_c * torch.sqrt(ru_safe) * torch.sqrt(rv_safe)
    ang_vec = ang_scale.unsqueeze(-1) * (u_hat - v_hat)
    max_ang = ang_vec.abs().amax(dim=-1)
    scale_p = safe_clamp_min(torch.maximum(s_rad.abs(), max_ang), 1.0).detach()
    s_sq_p = (s_rad / scale_p).square() + (ang_vec / scale_p.unsqueeze(-1)).square().sum(dim=-1)
    s_polar = scale_p * (torch.sqrt(s_sq_p + eps_s) if torch.is_grad_enabled() else torch.sqrt(s_sq_p))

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
    half_cart = safe_clamp_min(0.25 * c * ((lc - rc).square().sum(dim=-1) - (tlc - trc).square()), 0.0)
    ld = torch.where(mixed.unsqueeze(-1), left, zero_l)
    rd = torch.where(mixed.unsqueeze(-1), right, zero_r)
    tld = torch.sqrt(inv_c + ld.square().sum(dim=-1))
    trd = torch.sqrt(inv_c + rd.square().sum(dim=-1))
    half_direct = safe_clamp_min(0.5 * (c * (tld * trd - (ld * rd).sum(dim=-1)) - 1.0), 0.0)
    if torch.is_grad_enabled():
        s_cart = torch.sqrt(half_cart + eps_s)
        s_direct = torch.sqrt(half_direct + eps_s)
    else:
        s_cart = torch.sqrt(half_cart)
        s_direct = torch.sqrt(half_direct)
    s_val = torch.where(use_polar, s_polar, torch.where(both_near, s_cart, s_direct))
    out = (2.0 / sqrt_c) * _asinh_safe(s_val)
    return _cast_back_lowp(out, orig_dtype)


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


def _scaled_pairwise_polar_s(
    u_hat: torch.Tensor, v_hat: torch.Tensor, ang_scale: torch.Tensor, s_rad: torch.Tensor, eps_s: float
) -> torch.Tensor:
    """Overflow-free chunked hypot(s_rad, ||ang_scale * (u_hat - v_hat)||) with native autograd."""
    b_n = v_hat.shape[0]
    d = u_hat.shape[1]
    if u_hat.shape[0] * b_n * d <= 16_000_000:
        vec = ang_scale.unsqueeze(-1) * (u_hat.unsqueeze(1) - v_hat.unsqueeze(0))
        scale_p = safe_clamp_min(torch.maximum(s_rad.abs(), vec.abs().amax(dim=-1)), 1.0).detach()
        s_sq = (s_rad / scale_p).square() + (vec / scale_p.unsqueeze(-1)).square().sum(dim=-1)
        return scale_p * torch.sqrt(s_sq + eps_s)
    chunk = max(1, 16_000_000 // max(1, b_n * d))
    parts = []
    for start in range(0, u_hat.shape[0], chunk):
        end = start + chunk
        vec = ang_scale[start:end].unsqueeze(-1) * (u_hat[start:end].unsqueeze(1) - v_hat.unsqueeze(0))
        sr_c = s_rad[start:end]
        scale_p = safe_clamp_min(torch.maximum(sr_c.abs(), vec.abs().amax(dim=-1)), 1.0).detach()
        s_sq = (sr_c / scale_p).square() + (vec / scale_p.unsqueeze(-1)).square().sum(dim=-1)
        parts.append(scale_p * torch.sqrt(s_sq + eps_s))
    return torch.cat(parts, dim=0)


def _pairwise_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Expected 2-D coordinate matrices with matching widths")
    orig_dtype = torch.result_type(left, right)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    l_c = _safe_upcast_lowp(left)
    r_c = _safe_upcast_lowp(right)
    if l_c.dtype != comp_dtype:
        l_c = l_c.to(comp_dtype)
    if r_c.dtype != comp_dtype:
        r_c = r_c.to(comp_dtype)
    if torch.is_grad_enabled() and l_c.device.type == "mps":
        eps = 1e-24 if comp_dtype == torch.float64 else 1e-12
        out = torch.sqrt(safe_clamp_min(_pairwise_sq_l2(l_c, r_c), 0.0) + eps)
    else:
        out = torch.cdist(l_c, r_c, compute_mode="donot_use_mm_for_euclid_dist")
    return _cast_back_lowp(out, orig_dtype)


def lorentz_pairwise_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Pairwise exact Lorentz geodesic distance matrix between left (B, d) and right (N, d)."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Expected 2-D coordinate matrices with matching widths")
    orig_dtype = torch.result_type(left, right)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    inv_c = 1.0 / c
    left = _safe_upcast_lowp(left)
    right = _safe_upcast_lowp(right)
    if left.dtype != comp_dtype:
        left = left.to(comp_dtype)
    if right.dtype != comp_dtype:
        right = right.to(comp_dtype)
    u_sq = left.square().sum(dim=-1, keepdim=True)
    v_sq = right.square().sum(dim=-1).unsqueeze(0)
    tl = torch.sqrt(inv_c + u_sq)
    tr = torch.sqrt(inv_c + v_sq)
    thresh = 1e-2 * inv_c
    eps_s = 1e-24 if comp_dtype == torch.float64 else 1e-14
    ru_safe = torch.sqrt(safe_clamp_min(u_sq, thresh))
    rv_safe = torch.sqrt(safe_clamp_min(v_sq, thresh))
    a_rad = tl + ru_safe
    b_rad = tr + rv_safe
    u_hat = left / ru_safe
    v_hat = right / rv_safe.transpose(0, 1)
    s_rad = (a_rad - b_rad) / (2.0 * torch.sqrt(a_rad) * torch.sqrt(b_rad))
    ang_scale = 0.5 * sqrt_c * torch.sqrt(ru_safe) * torch.sqrt(rv_safe)
    if torch.is_grad_enabled():
        s_polar = _scaled_pairwise_polar_s(u_hat, v_hat, ang_scale, s_rad, eps_s)
    else:
        ang_unit = torch.sqrt(safe_clamp_min(_pairwise_sq_l2(u_hat, v_hat), 0.0))
        s_ang = ang_scale * ang_unit
        scale_p = safe_clamp_min(torch.maximum(s_rad.abs(), s_ang), 1.0)
        s_polar = scale_p * torch.sqrt((s_rad / scale_p).square() + (s_ang / scale_p).square())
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
    half_cart = safe_clamp_min(0.25 * c * (_pairwise_sq_l2(lc, rc) - (tlc - trc).square()), 0.0)
    lf = torch.where(far_u, left, zero_l)
    rf = torch.where(far_v.transpose(0, 1), right, zero_r)
    tlf = torch.where(far_u, tl, torch.zeros_like(tl))
    trf = torch.where(far_v, tr, torch.zeros_like(tr))
    tln = torch.where(near_u, tl, torch.zeros_like(tl))
    trn = torch.where(near_v_col.transpose(0, 1), tr, torch.zeros_like(tr))
    dot_mixed = (lf @ rc.T) + (lc @ rf.T)
    prod_t_mixed = (tlf * trn) + (tln * trf)
    half_direct = safe_clamp_min(0.5 * (c * (prod_t_mixed - dot_mixed) - 1.0), 0.0)
    if torch.is_grad_enabled():
        s_cart = torch.sqrt(half_cart + eps_s)
        s_direct = torch.sqrt(half_direct + eps_s)
    else:
        s_cart = torch.sqrt(half_cart)
        s_direct = torch.sqrt(half_direct)
    s_val = torch.where(use_polar, s_polar, torch.where(both_near, s_cart, s_direct))
    out = (2.0 / sqrt_c) * _asinh_safe(s_val)
    return _cast_back_lowp(out, orig_dtype)


def poincare_to_lorentz(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Isometric diffeomorphism from Poincaré ball B_c^d to Lorentz spatial coordinates z in R^d."""
    orig_dtype = points.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    c = _check_curvature(curvature, dtype=comp_dtype)
    points = _safe_upcast_lowp(points)
    sq = safe_clamp_max(points.square().sum(dim=-1, keepdim=True), (1.0 - eps) / c)
    out = (2.0 * points) / safe_clamp_min(1.0 - c * sq, eps)
    return _cast_back_lowp(out, orig_dtype)


def lorentz_to_poincare(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric diffeomorphism from Lorentz spatial coordinates z in R^d to Poincaré ball B_c^d."""
    orig_dtype = points.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    c = _check_curvature(curvature, dtype=comp_dtype)
    pts = _safe_upcast_lowp(points)
    sqrt_c = math.sqrt(c)
    scale = safe_clamp_min(pts.abs().amax(dim=-1, keepdim=True), 1.0)
    p_s = pts / scale
    inv_scale = 1.0 / scale
    t_s = torch.sqrt(((1.0 / c) * inv_scale) * inv_scale + p_s.square().sum(dim=-1, keepdim=True))
    out = p_s / safe_clamp_min(inv_scale + sqrt_c * t_s, eps)
    return _cast_back_lowp(out, orig_dtype)


def poincare_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric logarithmic map at origin from Poincaré ball B_c^d to unit-metric tangent space (||v||_2 = d(0, x))."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    pts = _safe_upcast_lowp(points)
    eps_s = 1e-15 if comp_dtype == torch.float64 else 1e-6
    bnd_eps = 1e-15 if comp_dtype == torch.float64 else 1e-5
    norm = torch.linalg.vector_norm(pts, dim=-1, keepdim=True)
    scaled = sqrt_c * norm
    scaled_clamped = safe_clamp(scaled, 0.0, 1.0 - bnd_eps)
    small = scaled < eps_s
    s_safe = torch.where(small, torch.ones_like(scaled_clamped), scaled_clamped)
    factor = torch.where(small, torch.full_like(scaled_clamped, 2.0), 2.0 * torch.atanh(s_safe) / s_safe)
    out = factor * pts
    return _cast_back_lowp(out, orig_dtype)


def lorentz_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Exact logarithmic map at origin from Lorentz spatial coordinates to tangent space T_0 L_c^d."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    pts = _safe_upcast_lowp(points)
    eps_s = 1e-15 if comp_dtype == torch.float64 else 1e-6
    norm = torch.linalg.vector_norm(pts, dim=-1, keepdim=True)
    scaled = sqrt_c * norm
    small = scaled < eps_s
    s_safe = torch.where(small, torch.ones_like(scaled), scaled)
    factor = torch.where(small, torch.ones_like(scaled), _asinh_safe(s_safe) / s_safe)
    out = factor * pts
    return _cast_back_lowp(out, orig_dtype)


def pairwise_distance(left, right, curvature=None, *, geometry=None, block_spec=None):
    """Pairwise geodesic distance matrix supporting Euclidean, Poincaré, Lorentz, and Product manifolds."""
    g = normalize_geometry(geometry) if geometry is not None else ("hyperbolic" if curvature is not None else "euclidean")
    if g == "euclidean":
        return _pairwise_l2(left, right)
    if g == "hyperbolic":
        if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
            raise ValueError("Expected 2-D coordinate matrices with matching widths")
        orig_dtype = torch.result_type(left, right)
        comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        c = _check_curvature(curvature, dtype=comp_dtype)
        l_c = _safe_upcast_lowp(left).to(comp_dtype)
        r_c = _safe_upcast_lowp(right).to(comp_dtype)
        chord = _pairwise_l2(l_c, r_c)
        out = _ball_distance(chord, _margin(l_c, c)[:, None], _margin(r_c, c)[None, :], c)
        return _cast_back_lowp(out, orig_dtype)
    if g == "lorentz":
        return lorentz_pairwise_distance(left, right, curvature=_check_curvature(curvature))
    if g == "product":
        if block_spec is None or not isinstance(block_spec, (list, tuple)) or len(block_spec) != 4:
            raise ValueError("Product geometry pairwise_distance requires block_spec=(slices, geoms, curvs, weights)")
        if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
            raise ValueError("Expected 2-D coordinate matrices with matching widths")
        orig_dtype = torch.result_type(left, right)
        comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        l_c = _safe_upcast_lowp(left).to(comp_dtype)
        r_c = _safe_upcast_lowp(right).to(comp_dtype)
        slices, geoms, curvs, weights = validate_product_spec(*block_spec, l_c.shape[1])
        sq_total = torch.zeros((l_c.shape[0], r_c.shape[0]), dtype=comp_dtype, device=l_c.device)
        for (s, e), bg, bc, bw in zip(slices, geoms, curvs, weights):
            dk = pairwise_distance(l_c[:, s:e], r_c[:, s:e], curvature=bc if bg != "euclidean" else None, geometry=bg)
            sq_total = sq_total + float(bw) * (dk * dk)
        if torch.is_grad_enabled():
            eps = 1e-24 if comp_dtype == torch.float64 else 1e-14
            out = torch.sqrt(safe_clamp_min(sq_total, 0.0) + eps)
        else:
            out = torch.sqrt(safe_clamp_min(sq_total, 0.0))
        return _cast_back_lowp(out, orig_dtype)
    raise ValueError(f"Unknown embedding geometry {g!r}")


def _safe_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    orig_dtype = torch.result_type(left, right)
    comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    l_c = _safe_upcast_lowp(left).to(comp_dtype)
    r_c = _safe_upcast_lowp(right).to(comp_dtype)
    diff = l_c - r_c
    if torch.is_grad_enabled():
        eps = 1e-24 if comp_dtype == torch.float64 else 1e-12
        out = torch.sqrt(diff.square().sum(dim=-1) + eps)
    else:
        out = torch.linalg.vector_norm(diff, dim=-1)
    return _cast_back_lowp(out, orig_dtype)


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
        orig_dtype = torch.result_type(left, right)
        comp_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        l_c = _safe_upcast_lowp(left).to(comp_dtype)
        r_c = _safe_upcast_lowp(right).to(comp_dtype)
        if self.geometry == "product":
            sq = torch.zeros(l_c.shape[:-1], dtype=comp_dtype, device=l_c.device)
            for (s, e), bg, bc, bw in zip(self.block_slices, self.block_geoms, self.block_curvatures, self.block_weights):
                lb, rb = l_c[..., s:e], r_c[..., s:e]
                if bg == "lorentz":
                    dk = lorentz_distance(lb, rb, bc)
                elif bg == "hyperbolic":
                    chord_b = _safe_l2(lb, rb)
                    dk = _ball_distance(chord_b, _margin(lb, bc), _margin(rb, bc), bc)
                else:
                    dk = _safe_l2(lb, rb)
                sq = sq + float(bw) * (dk * dk)
            if torch.is_grad_enabled():
                eps = 1e-24 if comp_dtype == torch.float64 else 1e-14
                out = torch.sqrt(safe_clamp_min(sq, 0.0) + eps)
            else:
                out = torch.sqrt(safe_clamp_min(sq, 0.0))
            return _cast_back_lowp(out, orig_dtype)
        chord = _safe_l2(l_c, r_c)
        c = self.curvature
        if c is None:
            out = chord if self.distance_scale == 1.0 else chord * self.distance_scale
            return _cast_back_lowp(out, orig_dtype)
        c_f = _check_curvature(float(c.item()), dtype=comp_dtype)
        out = _ball_distance(chord, _margin(l_c, c_f), _margin(r_c, c_f), c_f)
        return _cast_back_lowp(out, orig_dtype)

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
            if _is_bool(root_concept_index) or not isinstance(root_concept_index, (int, np.integer)):
                raise ValueError("Root index must be an integer")
            root_concept_index = int(root_concept_index)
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
            c = float(self.manifold.c().item())
            has_rad = getattr(self, "has_radius_column", False)
            coord_dim = max(1, w.shape[1] - (1 if has_rad else 0))
            scale = min(0.001, 0.005 / math.sqrt(c * coord_dim))
            raw = torch.empty_like(w).uniform_(-scale, scale)
            if has_rad:
                w[:, :-1].copy_(poincare_expmap0(raw[:, :-1], c))
                w[:, -1].fill_(1.0)
            else:
                w.copy_(poincare_expmap0(raw, c))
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
        c_raw = _check_curvature(curvature, dtype=torch.float32)
        c = torch.tensor(c_raw, dtype=torch.float32).item()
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
        if _is_bool(distance_scale) or _is_complex(distance_scale) or distance_scale is None or getattr(distance_scale, "ndim", 0) != 0:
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
        c_raw = _check_curvature(curvature, dtype=torch.float32)
        curvature = torch.tensor(c_raw, dtype=torch.float32).item()
        manifold = PoincareBall(c=Curvature(curvature, constraining_strategy=torch.nn.Identity()))
        model = PoincareEmbedding(
            num_embeddings, embedding_dim, manifold, root_concept_index,
            has_radius_column=has_radius_column,
        )
    else:
        raise ValueError(f"Unknown embedding geometry {geometry!r}")
    return model
