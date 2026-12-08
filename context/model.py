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
    if x.is_complex() or x.dtype == torch.bool:
        raise ValueError(f"Expected real numeric tensor, got dtype {x.dtype}")
    if x.dtype in (torch.float16, torch.bfloat16):
        return _SafeUpcastLowP.apply(x)
    if not x.is_floating_point():
        return x.float()
    return x


def _cast_back_lowp(out: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
    if orig_dtype not in (torch.float16, torch.bfloat16) or out.dtype == orig_dtype:
        return out
    if orig_dtype == torch.float16:
        fmax = float(torch.finfo(orig_dtype).max)
        out = safe_clamp(out, -fmax, fmax)
    return out.to(orig_dtype)


def _comp_dtype(orig_dtype: torch.dtype) -> torch.dtype:
    if orig_dtype.is_complex or orig_dtype == torch.bool:
        raise ValueError(f"Expected real numeric tensor, got dtype {orig_dtype}")
    if orig_dtype in (torch.float16, torch.bfloat16) or not orig_dtype.is_floating_point:
        return torch.float32
    return orig_dtype


def safe_clamp_min(x: torch.Tensor, min_val: float) -> torch.Tensor:
    """MPS-safe lower clamp avoiding PyTorch 2.5 MPSGraph 6-decimal collisions, preserving NaNs & exact boundary grads."""
    if x.device.type == "mps":
        return torch.where(x < min_val, x.new_tensor(min_val), x)
    return torch.clamp(x, min=min_val)


def safe_clamp_max(x: torch.Tensor, max_val: float) -> torch.Tensor:
    """MPS-safe upper clamp avoiding PyTorch 2.5 MPSGraph 6-decimal collisions, preserving NaNs & exact boundary grads."""
    if x.device.type == "mps":
        return torch.where(x > max_val, x.new_tensor(max_val), x)
    return torch.clamp(x, max=max_val)


def safe_clamp(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    """MPS-safe two-sided clamp avoiding PyTorch 2.5 MPSGraph 6-decimal collisions, preserving NaNs & exact boundary grads."""
    if x.device.type == "mps":
        out = torch.where(x < min_val, x.new_tensor(min_val), x)
        return torch.where(out > max_val, x.new_tensor(max_val), out)
    return torch.clamp(x, min=min_val, max=max_val)


def safe_maximum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MPS-safe elementwise maximum that always propagates NaN from either operand."""
    out = torch.maximum(a, b)
    if out.device.type == "mps":
        nan_mask = torch.isnan(a) | torch.isnan(b)
        out = torch.where(nan_mask, torch.full_like(out, float("nan")), out)
    return out


def safe_minimum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MPS-safe elementwise minimum that always propagates NaN from either operand."""
    out = torch.minimum(a, b)
    if out.device.type == "mps":
        nan_mask = torch.isnan(a) | torch.isnan(b)
        out = torch.where(nan_mask, torch.full_like(out, float("nan")), out)
    return out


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
    """MPS-, low-precision-, scale-, and overflow-safe open Poincaré ball projection keeping sqrt(c) * ||x|| <= max_scaled."""
    orig_dtype = x.dtype
    x_c = _safe_upcast_lowp(x)
    eff_max_scaled = float(max_scaled)
    if orig_dtype in (torch.float16, torch.bfloat16) and eff_max_scaled < 1.0:
        eff_max_scaled = min(eff_max_scaled, 1.0 - 2.0 * float(torch.finfo(orig_dtype).eps))
    tiny = float(torch.finfo(x_c.dtype).tiny)
    max_n = eff_max_scaled / math.sqrt(c)
    scale = x_c.abs().amax(dim=-1, keepdim=True)
    is_zero = scale <= tiny
    safe_scale = torch.where(is_zero, torch.ones_like(scale), scale).detach()
    x_s = x_c / safe_scale
    x_s_nz = torch.where(is_zero, torch.ones_like(x_s), x_s)
    n_s = torch.linalg.vector_norm(x_s_nz, dim=-1, keepdim=True)
    exceeds = (~is_zero) & ((n_s * safe_scale) > max_n if max_n >= 1.0 else (n_s > max_n / safe_scale))
    out = torch.where(exceeds, (max_n / n_s) * x_s, x_c)
    return _cast_back_lowp(out, orig_dtype)


def poincare_euc_to_tangent(x: torch.Tensor, g: torch.Tensor, c: float) -> torch.Tensor:
    """MPS- and low-precision-safe exact Poincaré conformal Riemannian gradient scaling."""
    orig_dtype = torch.result_type(x, g)
    comp_dtype = _comp_dtype(orig_dtype)
    x_c = _safe_upcast_lowp(x).to(comp_dtype)
    g_c = _safe_upcast_lowp(g).to(comp_dtype)
    u2 = safe_clamp_max((math.sqrt(c) * x_c).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
    out = (((1.0 - u2) ** 2) * 0.25) * g_c
    return _cast_back_lowp(out, orig_dtype)


def poincare_mobius_add(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    """Cancellation- and overflow-free MPS- and low-precision-safe Möbius addition on B_c^d."""
    orig_dtype = torch.result_type(x, y)
    comp_dtype = _comp_dtype(orig_dtype)
    x_c = _safe_upcast_lowp(x).to(comp_dtype)
    y_c = _safe_upcast_lowp(y).to(comp_dtype)
    sqrt_c = math.sqrt(c)
    u = sqrt_c * x_c
    v = sqrt_c * y_c
    u_sc = safe_clamp_min(u.abs().amax(dim=-1, keepdim=True), 1.0).detach()
    v_sc = safe_clamp_min(v.abs().amax(dim=-1, keepdim=True), 1.0).detach()
    sc = safe_maximum(u_sc, v_sc).detach()
    u_s = u / sc
    v_s = v / sc
    s_s = u_s + v_s
    s_sq_s = s_s.square().sum(dim=-1, keepdim=True)
    inv_sc = 1.0 / sc
    inv_sc2 = inv_sc * inv_sc
    u_in = torch.where(u_sc > 1.0, torch.zeros_like(u), u)
    v_in = torch.where(v_sc > 1.0, torch.zeros_like(v), v)
    u2 = torch.where(u_sc > 1.0, torch.ones_like(u_sc), u_in.square().sum(dim=-1, keepdim=True))
    v2 = torch.where(v_sc > 1.0, torch.ones_like(v_sc), v_in.square().sum(dim=-1, keepdim=True))
    mx = safe_clamp_min(1.0 - u2, 0.0)
    my = safe_clamp_min(1.0 - v2, 0.0)
    den_eps = 1e-30 if comp_dtype == torch.float64 else 1e-20
    denom_s = safe_clamp_min((mx * my) * inv_sc2 + s_sq_s, den_eps)
    out = (((mx * inv_sc) / denom_s) * s_s + (s_sq_s / denom_s) * u) / sqrt_c
    return _cast_back_lowp(out, orig_dtype)


def poincare_expmap0(v: torch.Tensor, c: float) -> torch.Tensor:
    """MPS-, low-precision-, scale-, and overflow-safe exponential map at the origin of B_c^d."""
    orig_dtype = v.dtype
    v_c = _safe_upcast_lowp(v)
    eps = 1e-15 if v_c.dtype == torch.float64 else 1e-12
    tiny = float(torch.finfo(v_c.dtype).tiny)
    sqrt_c = math.sqrt(c)
    scale = v_c.abs().amax(dim=-1, keepdim=True)
    zero_v = scale <= tiny
    safe_scale = torch.where(zero_v, torch.ones_like(scale), scale).detach()
    v_s = v_c / safe_scale
    v_s_nz = torch.where(zero_v, torch.ones_like(v_s), v_s)
    n_s = torch.linalg.vector_norm(v_s_nz, dim=-1, keepdim=True)
    log_arg = math.log(sqrt_c) + torch.log(safe_scale) + torch.log(n_s)
    small = zero_v | (log_arg < math.log(eps))
    arg = torch.exp(safe_clamp_max(torch.where(small, torch.full_like(log_arg, -20.0), log_arg), math.log(15.0)))
    unit = v_s / n_s
    mapped = torch.where(small, v_c, (torch.tanh(arg) / sqrt_c) * unit)
    return _cast_back_lowp(poincare_project(mapped, c), orig_dtype)


def poincare_expmap(x: torch.Tensor, v: torch.Tensor, c: float, *, step_scale: float = 1.0) -> torch.Tensor:
    """MPS-, low-precision-, scale-, and overflow-safe exponential map on B_c^d (exact gradcheck at v=0)."""
    orig_dtype = torch.result_type(x, v)
    comp_dtype = _comp_dtype(orig_dtype)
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
    u2 = safe_clamp_max((sqrt_c * x_c).square().sum(dim=-1, keepdim=True), 1.0 - 1e-5)
    lambda_x = 2.0 / safe_clamp_min(1.0 - u2, 1e-5)
    scale = v_c.abs().amax(dim=-1, keepdim=True)
    zero_v = scale <= tiny
    safe_scale = torch.where(zero_v, torch.ones_like(scale), scale).detach()
    v_s = v_c / safe_scale
    v_s_nz = torch.where(zero_v, torch.ones_like(v_s), v_s)
    n_s = torch.linalg.vector_norm(v_s_nz, dim=-1, keepdim=True)
    coeff = 0.5 * sqrt_c * lambda_x
    log_arg = torch.log(coeff) + math.log(abs_step) + torch.log(safe_scale) + torch.log(n_s)
    max_step_lin = 1e290 if comp_dtype == torch.float64 else 1e30
    can_small = abs_step <= max_step_lin
    small = zero_v | ((log_arg < math.log(eps)) if can_small else zero_v)
    arg = torch.exp(safe_clamp_max(torch.where(small, torch.full_like(log_arg, -20.0), log_arg), math.log(15.0)))
    unit = v_s / n_s
    step_lin = step_f if can_small else sign_step
    v_small = torch.where(small, v_c, torch.zeros_like(v_c))
    second = torch.where(
        small,
        (0.5 * lambda_x * step_lin) * v_small,
        (sign_step * torch.tanh(arg) / sqrt_c) * unit,
    )
    out = poincare_project(poincare_mobius_add(x_c, second, c), c)
    return _cast_back_lowp(out, orig_dtype)


def validate_product_spec(block_slices, block_geoms, block_curvatures, block_weights, coord_width: int, *, dtype: torch.dtype | None = None):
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
                bc_f = _check_curvature(bc, dtype=dtype)
            except ValueError as error:
                raise ValueError(f"Product {bg_n} block curvature must be finite and positive ({error})") from error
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


def _unit_ball_distance(unit_chord, left_margin, right_margin, curvature):
    sqrt_c = curvature ** 0.5
    return (2 / sqrt_c) * torch.asinh(unit_chord / (left_margin.sqrt() * right_margin.sqrt()))


def _margin(points, curvature):
    u = (curvature ** 0.5) * points
    return 1 - u.square().sum(dim=-1)


def _asinh_safe(s: torch.Tensor) -> torch.Tensor:
    """Overflow-free asinh(s) for s >= 0 across full float32/float64 range."""
    big_thresh = 1e14 if s.dtype == torch.float64 else 1e7
    is_big = s > big_thresh
    s_small = torch.where(is_big, torch.zeros_like(s), s)
    s_big = torch.where(is_big, s, torch.ones_like(s))
    return torch.where(is_big, torch.log(s_big) + math.log(2.0), torch.asinh(s_small))


def _asinh_scaled(s_k: torch.Tensor, log_k: torch.Tensor) -> torch.Tensor:
    """Overflow-free asinh(s_k * exp(log_k)) for s_k >= 0 and log_k >= 0."""
    big_log = math.log(1e14 if s_k.dtype == torch.float64 else 1e7)
    tiny = float(torch.finfo(s_k.dtype).tiny)
    s_pos = safe_clamp_min(s_k, tiny)
    log_s = torch.log(s_pos) + log_k
    is_big = log_s > big_log
    s_small = torch.where(is_big, torch.zeros_like(s_k), s_k * torch.exp(torch.where(is_big, torch.zeros_like(log_k), log_k)))
    return torch.where(is_big, log_s + math.log(2.0), torch.asinh(s_small))


def _safe_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Overflow- and eps-bias-free L2 distance between matching tensors with finite zero-diff gradient and NaN propagation."""
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    l_c = _safe_upcast_lowp(left).to(comp_dtype)
    r_c = _safe_upcast_lowp(right).to(comp_dtype)
    diff = l_c - r_c
    scale = diff.detach().abs().amax(dim=-1, keepdim=True)
    bad = (~torch.isfinite(diff.detach())).any(dim=-1)
    nz = (scale > 0) & (~bad.unsqueeze(-1))
    safe_scale = torch.where(nz, scale, torch.ones_like(scale))
    d_s = torch.where(nz, diff / safe_scale, torch.zeros_like(diff))
    sq_s = d_s.square().sum(dim=-1)
    nz_1 = nz.squeeze(-1)
    out = torch.where(nz_1, safe_scale.squeeze(-1) * torch.sqrt(torch.where(nz_1, sq_s, torch.ones_like(sq_s))), torch.zeros_like(sq_s))
    out = torch.where(bad, diff.abs().sum(dim=-1), out)
    return _cast_back_lowp(out, orig_dtype)


def _weighted_hypot(terms: list[torch.Tensor]) -> torch.Tensor:
    """Overflow- and eps-bias-free sqrt(sum_k terms[k]^2) with NaN/inf propagation."""
    if len(terms) == 1:
        return terms[0].abs()
    stacked = torch.stack(terms, dim=-1)
    scale = stacked.detach().abs().amax(dim=-1, keepdim=True)
    bad = (~torch.isfinite(stacked.detach())).any(dim=-1)
    nz = (scale > 0) & (~bad.unsqueeze(-1))
    safe_scale = torch.where(nz, scale, torch.ones_like(scale))
    t_s = torch.where(nz, stacked / safe_scale, torch.zeros_like(stacked))
    sq_s = t_s.square().sum(dim=-1)
    nz_1 = nz.squeeze(-1)
    out = torch.where(nz_1, safe_scale.squeeze(-1) * torch.sqrt(torch.where(nz_1, sq_s, torch.ones_like(sq_s))), torch.zeros_like(sq_s))
    return torch.where(bad, stacked.abs().sum(dim=-1), out)


def lorentz_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Elementwise exact geodesic distance on the Lorentz hyperboloid L_c^d from unconstrained space coords."""
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    inv_c = 1.0 / c
    left = _safe_upcast_lowp(left).to(comp_dtype)
    right = _safe_upcast_lowp(right).to(comp_dtype)
    tiny = float(torch.finfo(comp_dtype).tiny)
    su = safe_clamp_min(left.abs().amax(dim=-1, keepdim=True), 1.0).detach()
    sv = safe_clamp_min(right.abs().amax(dim=-1, keepdim=True), 1.0).detach()
    l_s = left / su
    r_s = right / sv
    u_s_sq = l_s.square().sum(dim=-1)
    v_s_sq = r_s.square().sum(dim=-1)
    su_1 = su.squeeze(-1)
    sv_1 = sv.squeeze(-1)
    inv_su = 1.0 / su_1
    inv_sv = 1.0 / sv_1
    tl_s = torch.sqrt((inv_c * inv_su) * inv_su + u_s_sq)
    tr_s = torch.sqrt((inv_c * inv_sv) * inv_sv + v_s_sq)
    far_u = (sqrt_c * su_1) * torch.sqrt(u_s_sq.detach()) > 0.1
    far_v = (sqrt_c * sv_1) * torch.sqrt(v_s_sq.detach()) > 0.1
    use_polar = far_u & far_v
    both_near = (~far_u) & (~far_v)

    # (A) Polar regime (both far): exact log-space radial sinh & angular norm, zero overflow/underflow/eps bias
    thresh_r = 0.1 / sqrt_c
    u_s_sq_far = torch.where(far_u, u_s_sq, torch.ones_like(u_s_sq))
    v_s_sq_far = torch.where(far_v, v_s_sq, torch.ones_like(v_s_sq))
    ru_s = torch.where(far_u, torch.sqrt(u_s_sq_far), torch.full_like(su_1, thresh_r) * inv_su)
    rv_s = torch.where(far_v, torch.sqrt(v_s_sq_far), torch.full_like(sv_1, thresh_r) * inv_sv)
    a_s = safe_clamp_min(tl_s + ru_s, tiny)
    b_s = safe_clamp_min(tr_s + rv_s, tiny)
    log_au = torch.log(su_1) + torch.log(a_s)
    log_bv = torch.log(sv_1) + torch.log(b_s)
    half_diff = 0.5 * (log_au - log_bv)
    u_hat = l_s / ru_s.unsqueeze(-1)
    v_hat = r_s / rv_s.unsqueeze(-1)
    ang_unit = _safe_l2(u_hat, v_hat)
    log_ang_pref = math.log(0.5 * sqrt_c) + 0.5 * (
        torch.log(su_1) + torch.log(safe_clamp_min(ru_s, tiny))
        + torch.log(sv_1) + torch.log(safe_clamp_min(rv_s, tiny))
    )
    ang_nz = (ang_unit.detach() > tiny) | torch.isnan(ang_unit.detach())
    safe_ang = torch.where(ang_nz, ang_unit, torch.ones_like(ang_unit))
    log_ang_exact = torch.where(
        ang_nz,
        log_ang_pref + torch.log(safe_ang),
        torch.full_like(log_ang_pref, -1e30),
    )
    log_k = safe_clamp_min(safe_maximum(half_diff.detach().abs(), log_ang_exact.detach()) - 10.0, 0.0).detach()
    use_exp_rad = log_k > 0
    s_rad_small = torch.sinh(torch.where(use_exp_rad, torch.zeros_like(half_diff), half_diff))
    s_rad_exp = 0.5 * (
        torch.exp(safe_clamp_max(half_diff - log_k, 30.0))
        - torch.exp(safe_clamp_max(-half_diff - log_k, 30.0))
    )
    s_rad_k = torch.where(use_exp_rad, s_rad_exp, s_rad_small)
    s_ang_k = torch.where(ang_nz, torch.exp(safe_clamp_max(log_ang_exact - log_k, 30.0)), torch.zeros_like(log_ang_pref))
    s_polar_k = _weighted_hypot([s_rad_k, s_ang_k])
    d_polar = (2.0 / sqrt_c) * _asinh_scaled(s_polar_k, log_k)

    # (B) Near-origin regime (both near): coordinate-unit distance with exact Euclidean small-c limit
    zero_l = torch.zeros_like(left)
    zero_r = torch.zeros_like(right)
    lc = torch.where(both_near.unsqueeze(-1), left, zero_l)
    rc = torch.where(both_near.unsqueeze(-1), right, zero_r)
    u_sq_c = lc.square().sum(dim=-1)
    v_sq_c = rc.square().sum(dim=-1)
    tlc = torch.sqrt(inv_c + u_sq_c)
    trc = torch.sqrt(inv_c + v_sq_c)
    dt_c = (u_sq_c - v_sq_c) / (tlc + trc)
    cart_sq = safe_clamp_min((lc - rc).square().sum(dim=-1) - dt_c.square(), 0.0)
    nz_c = (cart_sq.detach() > 0) | torch.isnan(cart_sq.detach())
    d_cart_raw = torch.where(nz_c, torch.sqrt(torch.where(nz_c, cart_sq, torch.ones_like(cart_sq))), torch.zeros_like(cart_sq))
    s_cart = 0.5 * sqrt_c * d_cart_raw
    small_cart = s_cart < (1e-6 if comp_dtype == torch.float64 else 1e-3)
    d_cart = torch.where(small_cart, d_cart_raw, (2.0 / sqrt_c) * torch.asinh(s_cart))

    # (C) Mixed regime (one near, one far): keep far point normalized (l_s, tl_s) to avoid su * tl_s overflow
    near_u = ~far_u
    near_v = ~far_v
    ln = torch.where(near_u.unsqueeze(-1), left, zero_l)
    rn = torch.where(near_v.unsqueeze(-1), right, zero_r)
    tln = torch.where(near_u, su_1 * tl_s, torch.zeros_like(tl_s))
    trn = torch.where(near_v, sv_1 * tr_s, torch.zeros_like(tr_s))
    lf_s = torch.where(far_u.unsqueeze(-1), l_s, zero_l)
    rf_s = torch.where(far_v.unsqueeze(-1), r_s, zero_r)
    tlf_s = torch.where(far_u, tl_s, torch.zeros_like(tl_s))
    trf_s = torch.where(far_v, tr_s, torch.zeros_like(tr_s))
    sm = torch.where(far_u, su_1, sv_1).detach()
    prod_t_s = tlf_s * trn + tln * trf_s
    dot_s = (lf_s * rn).sum(dim=-1) + (ln * rf_s).sum(dim=-1)
    half_dir_s = safe_clamp_min(0.5 * (c * (prod_t_s - dot_s) - 1.0 / sm), 0.0)
    nz_d = (half_dir_s.detach() > 0) | torch.isnan(half_dir_s.detach())
    s_dir_k = torch.where(nz_d, torch.sqrt(torch.where(nz_d, half_dir_s, torch.ones_like(half_dir_s))), torch.zeros_like(half_dir_s))
    d_direct = (2.0 / sqrt_c) * _asinh_scaled(s_dir_k, 0.5 * torch.log(sm))

    out = torch.where(use_polar, d_polar, torch.where(both_near, d_cart, d_direct))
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


def _pairwise_l2_unit(u_hat: torch.Tensor, v_hat: torch.Tensor) -> torch.Tensor:
    """Exact eps-bias-free pairwise L2 norm between unit-scale vectors with NaN propagation."""
    sq = safe_clamp_min(_pairwise_sq_l2(u_hat, v_hat), 0.0)
    nz = (sq.detach() > 0) | torch.isnan(sq.detach())
    return torch.where(nz, torch.sqrt(torch.where(nz, sq, torch.ones_like(sq))), torch.zeros_like(sq))


def _pairwise_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Expected 2-D coordinate matrices with matching widths")
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    l_c = _safe_upcast_lowp(left).to(comp_dtype)
    r_c = _safe_upcast_lowp(right).to(comp_dtype)
    if torch.is_grad_enabled() and l_c.device.type == "mps":
        scale = safe_clamp_min(
            safe_maximum(l_c.detach().abs().amax(), r_c.detach().abs().amax()),
            1.0,
        )
        sq = safe_clamp_min(_pairwise_sq_l2(l_c / scale, r_c / scale), 0.0)
        nz = (sq.detach() > 0) | torch.isnan(sq.detach())
        out = scale * torch.where(nz, torch.sqrt(torch.where(nz, sq, torch.ones_like(sq))), torch.zeros_like(sq))
    else:
        out = torch.cdist(l_c, r_c, compute_mode="donot_use_mm_for_euclid_dist")
    return _cast_back_lowp(out, orig_dtype)


def lorentz_pairwise_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0) -> torch.Tensor:
    """Pairwise exact Lorentz geodesic distance matrix between left (B, d) and right (N, d)."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Expected 2-D coordinate matrices with matching widths")
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    inv_c = 1.0 / c
    left = _safe_upcast_lowp(left).to(comp_dtype)
    right = _safe_upcast_lowp(right).to(comp_dtype)
    tiny = float(torch.finfo(comp_dtype).tiny)
    su = safe_clamp_min(left.abs().amax(dim=-1, keepdim=True), 1.0).detach()
    sv = safe_clamp_min(right.abs().amax(dim=-1, keepdim=True), 1.0).detach()
    l_s = left / su
    r_s = right / sv
    u_s_sq = l_s.square().sum(dim=-1, keepdim=True)
    v_s_sq = r_s.square().sum(dim=-1).unsqueeze(0)
    sv_row = sv.transpose(0, 1)
    inv_su = 1.0 / su
    inv_sv = 1.0 / sv_row
    tl_s = torch.sqrt((inv_c * inv_su) * inv_su + u_s_sq)
    tr_s = torch.sqrt((inv_c * inv_sv) * inv_sv + v_s_sq)
    far_u = (sqrt_c * su) * torch.sqrt(u_s_sq.detach()) > 0.1
    far_v = (sqrt_c * sv_row) * torch.sqrt(v_s_sq.detach()) > 0.1
    use_polar = far_u & far_v
    both_near = (~far_u) & (~far_v)

    thresh_r = 0.1 / sqrt_c
    u_s_sq_far = torch.where(far_u, u_s_sq, torch.ones_like(u_s_sq))
    v_s_sq_far = torch.where(far_v, v_s_sq, torch.ones_like(v_s_sq))
    ru_s = torch.where(far_u, torch.sqrt(u_s_sq_far), torch.full_like(su, thresh_r) * inv_su)
    rv_s = torch.where(far_v, torch.sqrt(v_s_sq_far), torch.full_like(sv_row, thresh_r) * inv_sv)
    a_s = safe_clamp_min(tl_s + ru_s, tiny)
    b_s = safe_clamp_min(tr_s + rv_s, tiny)
    log_au = torch.log(su) + torch.log(a_s)
    log_bv = torch.log(sv_row) + torch.log(b_s)
    half_diff = 0.5 * (log_au - log_bv)
    u_hat = l_s / ru_s
    v_hat = r_s / rv_s.transpose(0, 1)
    ang_unit = _pairwise_l2_unit(u_hat, v_hat)
    log_ang_pref = math.log(0.5 * sqrt_c) + 0.5 * (
        torch.log(su) + torch.log(safe_clamp_min(ru_s, tiny))
        + torch.log(sv_row) + torch.log(safe_clamp_min(rv_s, tiny))
    )
    ang_nz = (ang_unit.detach() > tiny) | torch.isnan(ang_unit.detach())
    safe_ang = torch.where(ang_nz, ang_unit, torch.ones_like(ang_unit))
    log_ang_exact = torch.where(
        ang_nz,
        log_ang_pref + torch.log(safe_ang),
        torch.full_like(log_ang_pref, -1e30),
    )
    log_k = safe_clamp_min(safe_maximum(half_diff.detach().abs(), log_ang_exact.detach()) - 10.0, 0.0).detach()
    use_exp_rad = log_k > 0
    s_rad_small = torch.sinh(torch.where(use_exp_rad, torch.zeros_like(half_diff), half_diff))
    s_rad_exp = 0.5 * (
        torch.exp(safe_clamp_max(half_diff - log_k, 30.0))
        - torch.exp(safe_clamp_max(-half_diff - log_k, 30.0))
    )
    s_rad_k = torch.where(use_exp_rad, s_rad_exp, s_rad_small)
    s_ang_k = torch.where(ang_nz, torch.exp(safe_clamp_max(log_ang_exact - log_k, 30.0)), torch.zeros_like(log_ang_pref))
    s_polar_k = _weighted_hypot([s_rad_k, s_ang_k])
    d_polar = (2.0 / sqrt_c) * _asinh_scaled(s_polar_k, log_k)

    zero_l = torch.zeros_like(left)
    zero_r = torch.zeros_like(right)
    near_u = ~far_u
    near_v_col = ~far_v.transpose(0, 1)
    lc = torch.where(near_u, left, zero_l)
    rc = torch.where(near_v_col, right, zero_r)
    u_sq_c = lc.square().sum(dim=-1, keepdim=True)
    v_sq_c = rc.square().sum(dim=-1).unsqueeze(0)
    tlc = torch.sqrt(inv_c + u_sq_c)
    trc = torch.sqrt(inv_c + v_sq_c)
    dt_c = (u_sq_c - v_sq_c) / (tlc + trc)
    cart_sq = safe_clamp_min(_pairwise_sq_l2(lc, rc) - dt_c.square(), 0.0)
    nz_c = (cart_sq.detach() > 0) | torch.isnan(cart_sq.detach())
    d_cart_raw = torch.where(nz_c, torch.sqrt(torch.where(nz_c, cart_sq, torch.ones_like(cart_sq))), torch.zeros_like(cart_sq))
    s_cart = 0.5 * sqrt_c * d_cart_raw
    small_cart = s_cart < (1e-6 if comp_dtype == torch.float64 else 1e-3)
    d_cart = torch.where(small_cart, d_cart_raw, (2.0 / sqrt_c) * torch.asinh(s_cart))

    lf_s = torch.where(far_u, l_s, zero_l)
    rf_s = torch.where(far_v.transpose(0, 1), r_s, zero_r)
    tlf_s = torch.where(far_u, tl_s, torch.zeros_like(tl_s))
    trf_s = torch.where(far_v, tr_s, torch.zeros_like(tr_s))
    tln = torch.where(near_u, su * tl_s, torch.zeros_like(tl_s))
    trn = torch.where(near_v_col.transpose(0, 1), sv_row * tr_s, torch.zeros_like(tr_s))
    sm = torch.where(far_u, su, sv_row).detach()
    dot_mixed_s = (lf_s @ rc.T) + (lc @ rf_s.T)
    prod_t_mixed_s = (tlf_s * trn) + (tln * trf_s)
    half_dir_s = safe_clamp_min(0.5 * (c * (prod_t_mixed_s - dot_mixed_s) - 1.0 / sm), 0.0)
    nz_d = (half_dir_s.detach() > 0) | torch.isnan(half_dir_s.detach())
    s_dir_k = torch.where(nz_d, torch.sqrt(torch.where(nz_d, half_dir_s, torch.ones_like(half_dir_s))), torch.zeros_like(half_dir_s))
    d_direct = (2.0 / sqrt_c) * _asinh_scaled(s_dir_k, 0.5 * torch.log(sm))

    out = torch.where(use_polar, d_polar, torch.where(both_near, d_cart, d_direct))
    return _cast_back_lowp(out, orig_dtype)


def poincare_to_lorentz(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Isometric diffeomorphism from Poincaré ball B_c^d to Lorentz spatial coordinates z in R^d."""
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    points = _safe_upcast_lowp(points).to(comp_dtype)
    u2 = safe_clamp_max((math.sqrt(c) * points).square().sum(dim=-1, keepdim=True), 1.0 - eps)
    out = (2.0 * points) / safe_clamp_min(1.0 - u2, eps)
    return _cast_back_lowp(out, orig_dtype)


def lorentz_to_poincare(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric diffeomorphism from Lorentz spatial coordinates z in R^d to Poincaré ball B_c^d."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    pts = _safe_upcast_lowp(points).to(comp_dtype)
    sqrt_c = math.sqrt(c)
    tiny_floor = float(torch.finfo(comp_dtype).tiny) * 16.0
    scale = safe_clamp_min(pts.abs().amax(dim=-1, keepdim=True), 1.0).detach()
    p_s = pts / scale
    inv_scale = 1.0 / scale
    t_s = torch.sqrt(((1.0 / c) * inv_scale) * inv_scale + p_s.square().sum(dim=-1, keepdim=True))
    out = p_s / safe_clamp_min(inv_scale + sqrt_c * t_s, tiny_floor)
    return _cast_back_lowp(out, orig_dtype)


def poincare_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric logarithmic map at origin from Poincaré ball B_c^d to unit-metric tangent space (||v||_2 = d(0, x))."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    pts = _safe_upcast_lowp(points).to(comp_dtype)
    eps_s = 1e-15 if comp_dtype == torch.float64 else 1e-6
    bnd_eps = 1e-15 if comp_dtype == torch.float64 else 1e-5
    u = sqrt_c * pts
    scaled = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    scaled_clamped = safe_clamp(scaled, 0.0, 1.0 - bnd_eps)
    small = scaled < eps_s
    s_safe = torch.where(small, torch.ones_like(scaled_clamped), scaled_clamped)
    factor = torch.where(small, torch.full_like(scaled_clamped, 2.0), 2.0 * torch.atanh(s_safe) / s_safe)
    out = factor * pts
    return _cast_back_lowp(out, orig_dtype)


def lorentz_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Exact overflow-free logarithmic map at origin from Lorentz spatial coordinates to tangent space T_0 L_c^d."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    pts = _safe_upcast_lowp(points).to(comp_dtype)
    eps_s = 1e-15 if comp_dtype == torch.float64 else 1e-6
    tiny = float(torch.finfo(comp_dtype).tiny)
    scale = pts.abs().amax(dim=-1, keepdim=True)
    zero_p = scale <= tiny
    safe_scale = torch.where(zero_p, torch.ones_like(scale), scale).detach()
    p_s = pts / safe_scale
    p_s_nz = torch.where(zero_p, torch.ones_like(p_s), p_s)
    n_s = torch.linalg.vector_norm(p_s_nz, dim=-1, keepdim=True)
    log_s = math.log(sqrt_c) + torch.log(safe_scale) + torch.log(n_s)
    small = zero_p | (log_s < math.log(eps_s))
    log_k = safe_clamp_min(log_s - 10.0, 0.0).detach()
    s_k = torch.exp(torch.where(small, torch.full_like(log_s, -20.0), log_s - log_k))
    asinh_val = _asinh_scaled(s_k, log_k)
    unit = p_s / n_s
    out = torch.where(small, pts, (asinh_val / sqrt_c) * unit)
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
        comp_dtype = _comp_dtype(orig_dtype)
        c = _check_curvature(curvature, dtype=comp_dtype)
        sqrt_c = math.sqrt(c)
        l_u = sqrt_c * _safe_upcast_lowp(left).to(comp_dtype)
        r_u = sqrt_c * _safe_upcast_lowp(right).to(comp_dtype)
        unit_chord = _pairwise_l2(l_u, r_u)
        m_eps = 1e-12 if comp_dtype == torch.float64 else 1e-6
        ml = safe_clamp_min(1.0 - l_u.square().sum(dim=-1), m_eps)
        mr = safe_clamp_min(1.0 - r_u.square().sum(dim=-1), m_eps)
        out = _unit_ball_distance(unit_chord, ml[:, None], mr[None, :], c)
        return _cast_back_lowp(out, orig_dtype)
    if g == "lorentz":
        return lorentz_pairwise_distance(left, right, curvature=curvature)
    if g == "product":
        if block_spec is None or not isinstance(block_spec, (list, tuple)) or len(block_spec) != 4:
            raise ValueError("Product geometry pairwise_distance requires block_spec=(slices, geoms, curvs, weights)")
        if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
            raise ValueError("Expected 2-D coordinate matrices with matching widths")
        orig_dtype = torch.result_type(left, right)
        comp_dtype = _comp_dtype(orig_dtype)
        l_c = _safe_upcast_lowp(left).to(comp_dtype)
        r_c = _safe_upcast_lowp(right).to(comp_dtype)
        slices, geoms, curvs, weights = validate_product_spec(*block_spec, l_c.shape[1], dtype=comp_dtype)
        terms = []
        for (s, e), bg, bc, bw in zip(slices, geoms, curvs, weights):
            dk = pairwise_distance(l_c[:, s:e], r_c[:, s:e], curvature=bc if bg != "euclidean" else None, geometry=bg)
            terms.append(math.sqrt(float(bw)) * dk)
        out = _weighted_hypot(terms)
        return _cast_back_lowp(out, orig_dtype)
    raise ValueError(f"Unknown embedding geometry {g!r}")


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
        comp_dtype = _comp_dtype(orig_dtype)
        l_c = _safe_upcast_lowp(left).to(comp_dtype)
        r_c = _safe_upcast_lowp(right).to(comp_dtype)
        m_eps = 1e-12 if comp_dtype == torch.float64 else 1e-6
        if self.geometry == "product":
            terms = []
            for (s, e), bg, bc, bw in zip(self.block_slices, self.block_geoms, self.block_curvatures, self.block_weights):
                lb, rb = l_c[..., s:e], r_c[..., s:e]
                if bg == "lorentz":
                    dk = lorentz_distance(lb, rb, bc)
                elif bg == "hyperbolic":
                    bc_f = _check_curvature(bc, dtype=comp_dtype)
                    sqrt_bc = math.sqrt(bc_f)
                    lu, ru = sqrt_bc * lb, sqrt_bc * rb
                    dk = _unit_ball_distance(
                        _safe_l2(lu, ru),
                        safe_clamp_min(1.0 - lu.square().sum(dim=-1), m_eps),
                        safe_clamp_min(1.0 - ru.square().sum(dim=-1), m_eps),
                        bc_f,
                    )
                else:
                    dk = _safe_l2(lb, rb)
                terms.append(math.sqrt(float(bw)) * dk)
            return _cast_back_lowp(_weighted_hypot(terms), orig_dtype)
        c = self.curvature
        if c is None:
            chord = _safe_l2(l_c, r_c)
            out = chord if self.distance_scale == 1.0 else chord * self.distance_scale
            return _cast_back_lowp(out, orig_dtype)
        c_f = _check_curvature(float(c.item()), dtype=comp_dtype)
        sqrt_c = math.sqrt(c_f)
        lu, ru = sqrt_c * l_c, sqrt_c * r_c
        out = _unit_ball_distance(
            _safe_l2(lu, ru),
            safe_clamp_min(1.0 - lu.square().sum(dim=-1), m_eps),
            safe_clamp_min(1.0 - ru.square().sum(dim=-1), m_eps),
            c_f,
        )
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

    def __init__(self, num_embeddings, embedding_dim, curvature=1.0, root_concept_index=None, *, has_radius_column=False, dtype=None):
        eff_dtype = torch.float32 if dtype is None else dtype
        check_dtype = torch.float32 if eff_dtype in (torch.float16, torch.bfloat16) else eff_dtype
        c_raw = _check_curvature(curvature, dtype=check_dtype)
        c = torch.tensor(c_raw, dtype=check_dtype).item()
        self.distance_scale = 1.0
        self.has_radius_column = bool(has_radius_column)
        self._init_c = c
        super().__init__(num_embeddings, embedding_dim, dtype=eff_dtype)
        self.register_buffer("_curvature", torch.tensor(c, dtype=check_dtype))
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            c = float(getattr(self, "_init_c", 1.0))
            has_rad = getattr(self, "has_radius_column", False)
            coord_dim = max(1, self.weight.shape[1] - (1 if has_rad else 0))
            scale = min(0.01, 0.01 / math.sqrt(c * coord_dim))
            self.weight.uniform_(-scale, scale)
            if has_rad:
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
        dtype=None,
    ):
        eff_dtype = torch.float32 if dtype is None else dtype
        check_dtype = torch.float32 if eff_dtype in (torch.float16, torch.bfloat16) else eff_dtype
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
            raw_slices, raw_geoms, raw_curvs, raw_weights, coord_width, dtype=check_dtype
        )
        super().__init__(num_embeddings, embedding_dim, dtype=eff_dtype)
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.uniform_(-0.005, 0.005)
            for (s, e), bg, bc in zip(self.block_slices, self.block_geoms, self.block_curvatures):
                blk = self.weight[:, s:e]
                width = max(1, e - s)
                if bg == "hyperbolic":
                    scale = min(0.005, 0.005 / math.sqrt(bc * width))
                    blk.uniform_(-scale, scale)
                    blk.copy_(poincare_project(blk, bc, max_scaled=0.985))
                elif bg == "lorentz":
                    scale = min(0.005, 0.005 / math.sqrt(bc * width))
                    blk.uniform_(-scale, scale)
            if getattr(self, "has_radius_column", False):
                self.weight[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    def coordinates(self):
        return self.weight


class EuclideanEmbedding(_EdgeDistances, torch.nn.Embedding):
    geometry = "euclidean"
    curvature = None

    def __init__(self, num_embeddings, embedding_dim, root_concept_index=None, distance_scale=1.0, *, has_radius_column=False, dtype=None):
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
        super().__init__(num_embeddings, embedding_dim, dtype=torch.float32 if dtype is None else dtype)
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
    dtype=None,
):
    if (
        _is_bool(num_embeddings) or _is_bool(embedding_dim)
        or not isinstance(num_embeddings, int) or not isinstance(embedding_dim, int)
        or num_embeddings < 1 or embedding_dim < 1
    ):
        raise ValueError("Embedding table dimensions must be positive integers")
    if has_radius_column and embedding_dim < 2:
        raise ValueError("Disk representation requires embedding_dim >= 2 (center + radius)")
    eff_dtype = torch.float32 if dtype is None else dtype
    check_dtype = torch.float32 if eff_dtype in (torch.float16, torch.bfloat16) else eff_dtype
    g = normalize_geometry(geometry)
    if g == "euclidean":
        model = EuclideanEmbedding(
            num_embeddings, embedding_dim, root_concept_index, euclidean_distance_scale,
            has_radius_column=has_radius_column, dtype=eff_dtype,
        )
    elif g == "lorentz":
        model = LorentzEmbedding(
            num_embeddings, embedding_dim, curvature, root_concept_index,
            has_radius_column=has_radius_column, dtype=eff_dtype,
        )
    elif g == "product":
        model = ProductManifoldEmbedding(
            num_embeddings, embedding_dim, block_slices, block_geoms, block_curvatures, block_weights,
            root_concept_index, has_radius_column=has_radius_column, dtype=eff_dtype,
        )
    elif g == "hyperbolic":
        c_raw = _check_curvature(curvature, dtype=check_dtype)
        curvature_val = torch.tensor(c_raw, dtype=check_dtype).item()
        curv_obj = Curvature(curvature_val, constraining_strategy=torch.nn.Identity())
        if check_dtype == torch.float64:
            curv_obj.value = torch.nn.Parameter(torch.tensor(curvature_val, dtype=torch.float64), requires_grad=False)
        manifold = PoincareBall(c=curv_obj)
        model = PoincareEmbedding(
            num_embeddings, embedding_dim, manifold, root_concept_index,
            has_radius_column=has_radius_column,
        )
        if eff_dtype != torch.float32:
            model = model.to(dtype=eff_dtype)
            model.manifold.c.value.data = torch.tensor(curvature_val, dtype=check_dtype)
    else:
        raise ValueError(f"Unknown embedding geometry {geometry!r}")
    return model
