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


def _unwrap_0d(value):
    for _ in range(8):
        if isinstance(value, np.ndarray) and value.ndim == 0:
            if value.dtype.kind in ("M", "m"):
                return value[()]
            value = value.item()
        else:
            break
    return value


def _is_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)) or str(getattr(value, "dtype", "")) in ("bool", "torch.bool"):
        return True
    u = _unwrap_0d(value)
    return isinstance(u, (bool, np.bool_)) or str(getattr(u, "dtype", "")) in ("bool", "torch.bool")


def _is_complex(value) -> bool:
    if isinstance(value, (complex, np.complexfloating)) or "complex" in str(getattr(value, "dtype", "")):
        return True
    u = _unwrap_0d(value)
    return isinstance(u, (complex, np.complexfloating)) or "complex" in str(getattr(u, "dtype", ""))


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
        out = torch.where(torch.isfinite(out), safe_clamp(out, -fmax, fmax), out)
    return out.to(orig_dtype)


def _mul_by_pos_float_safe(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Multiply tensor by positive finite float without dtype overflow, 0*inf=NaN, or Metal FTZ."""
    if scale == 1.0 or x.numel() == 0:
        return x
    finfo = torch.finfo(x.dtype)
    hi_step = float(finfo.max) * 0.25
    lo_step = float(finfo.tiny) * 16.0
    if lo_step <= scale <= hi_step:
        return x * scale
    out = x
    rem = float(scale)
    if rem > hi_step:
        for _ in range(12):
            if rem <= hi_step:
                break
            out = out * hi_step
            rem /= hi_step
        return out * (hi_step if rem > hi_step else rem)
    for _ in range(12):
        if rem >= lo_step:
            break
        out = out * lo_step
        rem /= lo_step
    return out * (lo_step if rem < lo_step else rem)


def _mul_by_log_scale_safe(x: torch.Tensor, log_scale: float) -> torch.Tensor:
    """Multiply tensor by exp(log_scale) without float64 exp overflow/underflow, float32 overflow, or Metal FTZ."""
    if log_scale == 0.0 or x.numel() == 0:
        return x
    if -700.0 <= log_scale <= 700.0:
        return _mul_by_pos_float_safe(x, math.exp(log_scale))
    steps = max(2, int(math.ceil(abs(log_scale) / 350.0)))
    step_s = math.exp(log_scale / steps)
    out = x
    for _ in range(steps):
        out = _mul_by_pos_float_safe(out, step_s)
    return out


def _div_by_pos_float_safe(x: torch.Tensor, divisor: float) -> torch.Tensor:
    """Divide tensor by positive finite float without dtype overflow, 0*inf=NaN, or Metal FTZ."""
    if divisor == 1.0 or x.numel() == 0:
        return x
    finfo = torch.finfo(x.dtype)
    hi_step = float(finfo.max) * 0.25
    lo_step = float(finfo.tiny) * 16.0
    if lo_step <= divisor <= hi_step:
        return x / divisor
    out = x
    rem = float(divisor)
    if rem > hi_step:
        for _ in range(12):
            if rem <= hi_step:
                break
            out = out / hi_step
            rem /= hi_step
        return out / (hi_step if rem > hi_step else rem)
    for _ in range(12):
        if rem >= lo_step:
            break
        out = out / lo_step
        rem /= lo_step
    return out / (lo_step if rem < lo_step else rem)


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


def _is_temporal(value) -> bool:
    if isinstance(value, (np.timedelta64, np.datetime64)):
        return True
    dt = getattr(value, "dtype", None)
    if getattr(dt, "kind", None) in ("m", "M"):
        return True
    u = _unwrap_0d(value)
    return isinstance(u, (np.timedelta64, np.datetime64)) or getattr(getattr(u, "dtype", None), "kind", None) in ("m", "M")


def _check_curvature(curvature, *, dtype: torch.dtype | None = None) -> float:
    if curvature is None or _is_bool(curvature) or _is_complex(curvature) or _is_temporal(curvature) or getattr(curvature, "ndim", 0) != 0:
        raise ValueError("Curvature magnitude must be finite and positive")
    try:
        c = float(curvature)
    except (TypeError, ValueError, OverflowError) as error:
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


def _clamp_lowp_open_ball(out: torch.Tensor, c: float) -> torch.Tensor:
    """Guarantee float16/bfloat16 coordinates lie strictly inside the open ball even under subnormal rounding."""
    if out.dtype not in (torch.float16, torch.bfloat16) or out.numel() == 0:
        return out
    log_c = math.log(c)
    sqrt_c = math.sqrt(c)
    d_dim = max(1, int(out.shape[-1]))
    safety = min(1e-3, max(1e-5, 1e-6 * d_dim))
    with torch.no_grad():
        cur = out.detach().contiguous()
        changed = torch.zeros(cur.shape[:-1], dtype=torch.bool, device=cur.device)
        for _ in range(16):
            cur_f = cur.float()
            fin_row = torch.isfinite(cur_f).all(dim=-1)
            scale = torch.where(fin_row, cur_f.abs().amax(dim=-1), torch.zeros_like(cur_f[..., 0]))
            nz = fin_row & (scale > 0)
            if not nz.any():
                break
            safe_sc = torch.where(nz, scale, torch.ones_like(scale))
            n_s_sq = (cur_f / safe_sc.unsqueeze(-1)).square().sum(dim=-1)
            log_r = 0.5 * log_c + torch.log(safe_sc) + 0.5 * torch.log(safe_clamp_min(n_s_sq, 1e-30))
            def_out = log_r > 0.5
            near_bnd = (log_r >= -0.5) & (~def_out)
            # In the near-boundary band |log(sqrt(c)*||x||)| <= 0.5, safe_sc * sqrt_c is strictly O(1) normal float32
            # (zero log cancellation, zero Metal FTZ, zero overflow).
            sc_prod = torch.where(near_bnd, safe_sc * sqrt_c, torch.zeros_like(safe_sc))
            u_sq = sc_prod.square() * n_s_sq
            escaped = nz & (def_out | (near_bnd & (u_sq >= 1.0 - safety)))
            if not escaped.any():
                break
            changed = changed | escaped
            # IEEE-754 float16 & bfloat16 are sign-magnitude 16-bit formats: (int16_bits - 1) steps any finite
            # non-zero value (positive or negative, normal or subnormal) exactly 1 ULP toward zero on CPU & MPS.
            step_mask = escaped.unsqueeze(-1) & (cur != 0)
            stepped = (cur.view(torch.int16) - 1).view(cur.dtype)
            cur = torch.where(step_mask, stepped, cur)
    if not changed.any():
        return out
    return torch.where(changed.unsqueeze(-1), out + (cur - out.detach()), out)


def poincare_project(x: torch.Tensor, c: float, max_scaled: float = 0.995) -> torch.Tensor:
    """MPS-, low-precision-, scale-, and overflow-safe open Poincaré ball projection keeping sqrt(c) * ||x|| <= max_scaled."""
    if _is_bool(max_scaled) or _is_complex(max_scaled) or _is_temporal(max_scaled) or getattr(max_scaled, "ndim", 0) != 0:
        raise ValueError(f"max_scaled must be a finite positive real scalar, got {max_scaled!r}")
    try:
        eff_max_scaled = float(max_scaled)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"max_scaled must be a finite positive real scalar, got {max_scaled!r}") from error
    if not math.isfinite(eff_max_scaled) or eff_max_scaled <= 0.0:
        raise ValueError(f"max_scaled must be a finite positive real scalar, got {max_scaled!r}")
    orig_dtype = x.dtype
    x_raw = _safe_upcast_lowp(x)
    if x_raw.shape[-1] == 0:
        return _cast_back_lowp(x_raw, orig_dtype)
    bad = (~torch.isfinite(x_raw.detach())).any(dim=-1, keepdim=True)
    x_c = torch.where(bad, torch.zeros_like(x_raw), x_raw)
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
    out_clean = torch.where(exceeds, (max_n / n_s) * x_s, x_c)
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, x_raw)
    res = _cast_back_lowp(out, orig_dtype)
    if orig_dtype in (torch.float16, torch.bfloat16) and float(max_scaled) < 1.0:
        res = _clamp_lowp_open_ball(res, c)
    return res


def _poincare_u2_clamped(x_c: torch.Tensor, c: float, max_u2: float, *, keepdim: bool = True) -> torch.Tensor:
    """Overflow-free clamped ||sqrt(c) * x||_2^2 <= max_u2 (< 1) with exact zero grad outside the ball."""
    sqrt_c = math.sqrt(c)
    log_half_c = 0.5 * math.log(c)
    tiny = float(torch.finfo(x_c.dtype).tiny)
    x_am = x_c.detach().abs().amax(dim=-1, keepdim=True)
    # Threshold at log(sqrt(c)*x_am) >= 1.0 (sqrt(c)*x_am >= e) avoids float32 log-cancellation near 1.0
    outside = (x_am > tiny) & (log_half_c + torch.log(safe_clamp_min(x_am, tiny)) >= 1.0)
    u_in = sqrt_c * torch.where(outside, torch.zeros_like(x_c), x_c)
    u2_in = safe_clamp_max(u_in.square().sum(dim=-1, keepdim=True), max_u2)
    out = torch.where(outside, torch.full_like(u2_in, max_u2), u2_in)
    return out if keepdim else out.squeeze(-1)


def _poincare_overflow_rows(x_raw: torch.Tensor, sqrt_c: float, *, keepdim: bool = True) -> torch.Tensor:
    """Flag finite rows whose sqrt(c) * x would overflow safe float arithmetic."""
    fmax = float(torch.finfo(x_raw.dtype).max)
    tiny = float(torch.finfo(x_raw.dtype).tiny)
    x_d = x_raw.detach()
    non_fin = (~torch.isfinite(x_d)).any(dim=-1, keepdim=True)
    x_fin = torch.where(non_fin, torch.zeros_like(x_d), x_d)
    x_am = x_fin.abs().amax(dim=-1, keepdim=True)
    log_u_lim = math.log(fmax * 0.25 / math.sqrt(max(1, int(x_raw.shape[-1]))))
    over_u = (x_am > tiny) & (math.log(sqrt_c) + torch.log(safe_clamp_min(x_am, tiny)) > log_u_lim)
    return over_u if keepdim else over_u.squeeze(-1)


def poincare_euc_to_tangent(x: torch.Tensor, g: torch.Tensor, c: float) -> torch.Tensor:
    """MPS- and low-precision-safe exact Poincaré conformal Riemannian gradient scaling."""
    orig_dtype = torch.result_type(x, g)
    comp_dtype = _comp_dtype(orig_dtype)
    x_raw = _safe_upcast_lowp(x).to(comp_dtype)
    g_raw = _safe_upcast_lowp(g).to(comp_dtype)
    if x_raw.shape[-1] == 0:
        return _cast_back_lowp(x_raw + g_raw, orig_dtype)
    bad = (~torch.isfinite(x_raw.detach())).any(dim=-1, keepdim=True) | (~torch.isfinite(g_raw.detach())).any(dim=-1, keepdim=True)
    x_c = torch.where(bad, torch.zeros_like(x_raw), x_raw)
    g_c = torch.where(bad, torch.zeros_like(g_raw), g_raw)
    u2 = _poincare_u2_clamped(x_c, c, 1.0 - 1e-5)
    out_clean = (((1.0 - u2) ** 2) * 0.25) * g_c
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, x_raw, g_raw)
    return _cast_back_lowp(out, orig_dtype)


def poincare_mobius_add(x: torch.Tensor, y: torch.Tensor, c: float) -> torch.Tensor:
    """Cancellation- and overflow-free MPS- and low-precision-safe Möbius addition on B_c^d."""
    orig_dtype = torch.result_type(x, y)
    comp_dtype = _comp_dtype(orig_dtype)
    x_raw = _safe_upcast_lowp(x).to(comp_dtype)
    y_raw = _safe_upcast_lowp(y).to(comp_dtype)
    if x_raw.shape[-1] == 0:
        return _cast_back_lowp(x_raw + y_raw, orig_dtype)
    bad = (~torch.isfinite(x_raw.detach())).any(dim=-1, keepdim=True) | (~torch.isfinite(y_raw.detach())).any(dim=-1, keepdim=True)
    x_c = torch.where(bad, torch.zeros_like(x_raw), x_raw)
    y_c = torch.where(bad, torch.zeros_like(y_raw), y_raw)
    sqrt_c = math.sqrt(c)
    log_half_c = 0.5 * math.log(c)
    tiny = float(torch.finfo(comp_dtype).tiny)
    eps_flat = 1e-12 if comp_dtype == torch.float64 else 1e-6
    x_am = x_c.detach().abs().amax(dim=-1, keepdim=True)
    y_am = y_c.detach().abs().amax(dim=-1, keepdim=True)
    xy_am = safe_maximum(x_am, y_am)
    small_m = (xy_am <= tiny) | (log_half_c + torch.log(safe_clamp_min(xy_am, tiny)) < math.log(eps_flat))
    safe_xy = torch.where(xy_am <= tiny, torch.ones_like(xy_am), xy_am).detach()
    log_sc = log_half_c + torch.log(safe_xy)
    over_unit = (xy_am > tiny) & (log_sc > 0.0)
    # Pre-scale without ever forming overflowing u = sqrt_c * x_c when sqrt_c * xy_am > 1
    x_in = torch.where(over_unit, torch.zeros_like(x_c), x_c)
    y_in = torch.where(over_unit, torch.zeros_like(y_c), y_c)
    u_s = torch.where(over_unit, x_c / safe_xy, sqrt_c * x_in)
    v_s = torch.where(over_unit, y_c / safe_xy, sqrt_c * y_in)
    s_s = u_s + v_s
    s_sq_s = s_s.square().sum(dim=-1, keepdim=True)
    inv_sc = torch.where(over_unit, torch.exp(safe_clamp_max(-log_sc, 0.0)), torch.ones_like(log_sc))
    inv_sc2 = inv_sc * inv_sc
    u2 = _poincare_u2_clamped(x_c, c, 1.0)
    v2 = _poincare_u2_clamped(y_c, c, 1.0)
    mx = safe_clamp_min(1.0 - u2, 0.0)
    my = safe_clamp_min(1.0 - v2, 0.0)
    den_eps = 1e-30 if comp_dtype == torch.float64 else 1e-20
    denom_s = safe_clamp_min((mx * my) * inv_sc2 + s_sq_s, den_eps)
    term1 = _div_by_pos_float_safe(((mx * inv_sc) / denom_s) * s_s, sqrt_c)
    both_out_cancel = over_unit & (mx.detach() <= 0.0) & (my.detach() <= 0.0)
    ratio_t2 = torch.where(both_out_cancel, (s_sq_s / denom_s).detach(), s_sq_s / denom_s)
    term2 = ratio_t2 * x_c
    out_gen = term1 + term2
    out_clean = torch.where(small_m, x_c + y_c, out_gen)
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, x_raw, y_raw)
    res = _cast_back_lowp(out, orig_dtype)
    if orig_dtype in (torch.float16, torch.bfloat16):
        res = _clamp_lowp_open_ball(res, c)
    return res


def poincare_expmap0(v: torch.Tensor, c: float) -> torch.Tensor:
    """MPS-, low-precision-, scale-, and overflow-safe exponential map at the origin of B_c^d."""
    orig_dtype = v.dtype
    v_raw = _safe_upcast_lowp(v)
    if v_raw.shape[-1] == 0:
        return _cast_back_lowp(v_raw, orig_dtype)
    bad = (~torch.isfinite(v_raw.detach())).any(dim=-1, keepdim=True)
    v_c = torch.where(bad, torch.zeros_like(v_raw), v_raw)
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
    out_clean = poincare_project(mapped, c)
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, v_raw)
    res = _cast_back_lowp(out, orig_dtype)
    if orig_dtype in (torch.float16, torch.bfloat16):
        res = _clamp_lowp_open_ball(res, c)
    return res


def poincare_expmap(x: torch.Tensor, v: torch.Tensor, c: float, *, step_scale: float = 1.0, max_scaled: float = 0.995) -> torch.Tensor:
    """MPS-, low-precision-, scale-, and overflow-safe exponential map on B_c^d (exact gradcheck at v=0)."""
    if _is_bool(step_scale) or _is_complex(step_scale) or _is_temporal(step_scale) or getattr(step_scale, "ndim", 0) != 0:
        raise ValueError(f"step_scale must be a finite real scalar, got {step_scale!r}")
    try:
        step_f = float(step_scale)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"step_scale must be a finite real scalar, got {step_scale!r}") from error
    if not math.isfinite(step_f):
        raise ValueError(f"step_scale must be a finite real scalar, got {step_scale!r}")
    if _is_bool(max_scaled) or _is_complex(max_scaled) or _is_temporal(max_scaled) or getattr(max_scaled, "ndim", 0) != 0:
        raise ValueError(f"max_scaled must be a finite positive real scalar, got {max_scaled!r}")
    try:
        max_sc_f = float(max_scaled)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"max_scaled must be a finite positive real scalar, got {max_scaled!r}") from error
    if not math.isfinite(max_sc_f) or max_sc_f <= 0.0:
        raise ValueError(f"max_scaled must be a finite positive real scalar, got {max_scaled!r}")
    orig_dtype = torch.result_type(x, v)
    comp_dtype = _comp_dtype(orig_dtype)
    x_raw = _safe_upcast_lowp(x).to(comp_dtype)
    v_raw = _safe_upcast_lowp(v).to(comp_dtype)
    if x_raw.shape[-1] == 0:
        return _cast_back_lowp(x_raw + 0.0 * v_raw, orig_dtype)
    if step_f == 0.0:
        x_b, _ = torch.broadcast_tensors(x_raw, v_raw)
        bad_x = (~torch.isfinite(x_b.detach())).any(dim=-1, keepdim=True)
        x_clean = torch.where(bad_x, torch.zeros_like(x_b), x_b)
        out_clean = poincare_project(x_clean, c, max_scaled=max_scaled)
        bad_mask = bad_x.expand_as(out_clean)
        out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, x_raw, v_raw)
        res = _cast_back_lowp(out, orig_dtype)
        if orig_dtype in (torch.float16, torch.bfloat16) and float(max_scaled) < 1.0:
            res = _clamp_lowp_open_ball(res, c)
        return res
    bad = (~torch.isfinite(x_raw.detach())).any(dim=-1, keepdim=True) | (~torch.isfinite(v_raw.detach())).any(dim=-1, keepdim=True)
    x_c = torch.where(bad, torch.zeros_like(x_raw), x_raw)
    v_c = torch.where(bad, torch.zeros_like(v_raw), v_raw)
    abs_step = abs(step_f)
    sign_step = 1.0 if step_f > 0.0 else -1.0
    eps = 1e-15 if comp_dtype == torch.float64 else 1e-12
    tiny = float(torch.finfo(comp_dtype).tiny)
    sqrt_c = math.sqrt(c)
    u2 = _poincare_u2_clamped(x_c, c, 1.0 - 1e-5)
    lambda_x = 2.0 / safe_clamp_min(1.0 - u2, 1e-5)
    scale = v_c.abs().amax(dim=-1, keepdim=True)
    zero_v = scale <= tiny
    safe_scale = torch.where(zero_v, torch.ones_like(scale), scale).detach()
    v_s = v_c / safe_scale
    v_s_nz = torch.where(zero_v, torch.ones_like(v_s), v_s)
    n_s = torch.linalg.vector_norm(v_s_nz, dim=-1, keepdim=True)
    log_arg = math.log(0.5 * sqrt_c) + torch.log(lambda_x) + math.log(abs_step) + torch.log(safe_scale) + torch.log(n_s)
    max_step_lin = 1e290 if comp_dtype == torch.float64 else 1e30
    can_small = abs_step <= max_step_lin
    small = zero_v | ((log_arg < math.log(eps)) if can_small else zero_v)
    arg = torch.exp(safe_clamp_max(torch.where(small, torch.full_like(log_arg, -20.0), log_arg), math.log(15.0)))
    unit = v_s / n_s
    v_small = torch.where(small, v_c, torch.zeros_like(v_c))
    if can_small:
        half_lam = 0.5 * lambda_x
        if abs_step < 1.0:
            s1 = max(abs_step, 1e-5)
            s2 = abs_step / s1
            step_small = ((half_lam * s1) * _mul_by_pos_float_safe(v_small, s2)) * sign_step
        else:
            step_small = (half_lam * _mul_by_pos_float_safe(v_small, abs_step)) * sign_step
    else:
        step_small = sign_step * v_small
    second = torch.where(
        small,
        step_small,
        (sign_step * torch.tanh(arg) / sqrt_c) * unit,
    )
    out_clean = poincare_project(poincare_mobius_add(x_c, second, c), c, max_scaled=max_scaled)
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, x_raw, v_raw)
    res = _cast_back_lowp(out, orig_dtype)
    if orig_dtype in (torch.float16, torch.bfloat16) and float(max_scaled) < 1.0:
        res = _clamp_lowp_open_ball(res, c)
    return res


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
        if (
            _is_bool(s) or _is_bool(e) or _is_temporal(s) or _is_temporal(e)
            or not (isinstance(s, (int, np.integer)) and isinstance(e, (int, np.integer)))
        ):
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
            if bc is None or _is_bool(bc) or _is_complex(bc) or _is_temporal(bc) or getattr(bc, "ndim", 0) != 0:
                raise ValueError("Euclidean product block curvature must be 0.0")
            try:
                bc_f = float(bc)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError("Euclidean product block curvature must be 0.0") from error
            if not math.isfinite(bc_f) or bc_f != 0.0:
                raise ValueError(f"Euclidean product block curvature must be 0.0, got {bc!r}")
        if bw is None or _is_bool(bw) or _is_complex(bw) or _is_temporal(bw) or getattr(bw, "ndim", 0) != 0:
            raise ValueError("Product block weights must be finite and positive")
        try:
            bw_f = float(bw)
        except (TypeError, ValueError, OverflowError) as error:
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


def _raw_ball_distance(raw_chord, left_margin, right_margin, curvature):
    """Exact Metal-FTZ-free Poincaré distance for c < 1.0 using unscaled chord ||x - y||."""
    sqrt_c = curvature ** 0.5
    denom = left_margin.sqrt() * right_margin.sqrt()
    unit_chord = _mul_by_pos_float_safe(raw_chord, sqrt_c)
    s_raw = unit_chord / denom
    tiny_thr = 1e-8 if raw_chord.dtype == torch.float64 else 1e-4
    is_tiny = s_raw.detach() < tiny_thr
    rc_t = torch.where(is_tiny, raw_chord, torch.zeros_like(raw_chord))
    dn_t = torch.where(is_tiny, denom, torch.ones_like(denom))
    d_tiny = 2.0 * (rc_t / dn_t)
    d_gen = _unit_ball_distance(torch.where(is_tiny, torch.zeros_like(unit_chord), unit_chord), left_margin, right_margin, curvature, unit_scale=False)
    return torch.where(is_tiny, d_tiny, d_gen)


def _unit_ball_distance(unit_chord, left_margin, right_margin, curvature, *, unit_scale: bool = False):
    sqrt_c = curvature ** 0.5
    denom = left_margin.sqrt() * right_margin.sqrt()
    fmax = float(torch.finfo(unit_chord.dtype).max)
    big_thr = 1e14 if unit_chord.dtype == torch.float64 else 1e7
    is_big = (unit_chord.detach() > big_thr * denom.detach()) | (unit_chord.detach() > fmax * 1e-6)
    uc_small = torch.where(is_big, torch.zeros_like(unit_chord), unit_chord)
    uc_big = torch.where(is_big, unit_chord, torch.ones_like(unit_chord))
    dn_small = torch.where(is_big, torch.ones_like(denom), denom)
    dn_big = torch.where(is_big, denom, torch.ones_like(denom))
    asinh_val = torch.where(is_big, torch.log(uc_big) - torch.log(dn_big) + math.log(2.0), torch.asinh(uc_small / dn_small))
    return (2.0 * asinh_val) if unit_scale else ((2.0 / sqrt_c) * asinh_val)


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


def _reduce_mask_to_shape(mask: torch.Tensor, target_shape: tuple[int, ...]) -> torch.Tensor:
    """Reduce a boolean mask along broadcasted axes to match target_shape without CPU-GPU sync."""
    while mask.ndim > len(target_shape):
        if mask.shape[0] == 0:
            mask = torch.zeros(mask.shape[1:], dtype=torch.bool, device=mask.device)
        else:
            mask = mask.any(dim=0)
    for dim, size in enumerate(target_shape):
        if size == 1 and mask.shape[dim] != 1:
            if mask.shape[dim] == 0:
                new_shape = list(mask.shape)
                new_shape[dim] = 1
                mask = torch.zeros(new_shape, dtype=torch.bool, device=mask.device)
            else:
                mask = mask.any(dim=dim, keepdim=True)
    return mask.expand(target_shape)


class _IsolateBadRows(torch.autograd.Function):
    """Replace bad rows in forward with `bad_val`; isolate unselected (`grad_out == 0`) bad rows in backward."""

    @staticmethod
    def forward(
        ctx,
        out_clean: torch.Tensor,
        bad_val: torch.Tensor,
        is_bad: torch.Tensor,
        nan_grad_mask: torch.Tensor,
        reduced_last: bool,
        *inputs: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(is_bad, nan_grad_mask)
        ctx.reduced_last = bool(reduced_last)
        ctx.input_meta = tuple((inp.shape, inp.dtype, inp.device, inp.requires_grad) for inp in inputs)
        return torch.where(is_bad, bad_val, out_clean)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        is_bad, nan_grad_mask = ctx.saved_tensors
        grad_clean = torch.where(is_bad, torch.zeros_like(grad_out), grad_out)
        sel_nan = nan_grad_mask & (grad_out != 0)
        if ctx.reduced_last:
            row_sel = sel_nan.unsqueeze(-1)
        elif sel_nan.ndim >= 1 and sel_nan.shape[-1] > 0:
            row_sel = sel_nan.any(dim=-1, keepdim=True)
        else:
            row_sel = sel_nan
        in_grads = []
        for shape, dtype, device, req_grad in ctx.input_meta:
            if not req_grad:
                in_grads.append(None)
                continue
            mask = _reduce_mask_to_shape(row_sel, shape)
            zeros = torch.zeros(shape, dtype=dtype, device=device)
            in_grads.append(torch.where(mask, torch.full(shape, torch.nan, dtype=dtype, device=device), zeros))
        return (grad_clean, None, None, None, None, *in_grads)


class _IsolateBadPairs(torch.autograd.Function):
    """Pairwise (M, N) counterpart to `_IsolateBadRows` for (M, d) and (N, d) coordinate matrices."""

    @staticmethod
    def forward(
        ctx,
        out_clean: torch.Tensor,
        bad_val: torch.Tensor,
        is_bad: torch.Tensor,
        nan_grad_mask: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(is_bad, nan_grad_mask)
        ctx.left_meta = (left.shape, left.dtype, left.device, left.requires_grad)
        ctx.right_meta = (right.shape, right.dtype, right.device, right.requires_grad)
        return torch.where(is_bad, bad_val, out_clean)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        is_bad, nan_grad_mask = ctx.saved_tensors
        grad_clean = torch.where(is_bad, torch.zeros_like(grad_out), grad_out)
        sel_nan = nan_grad_mask & (grad_out != 0)
        l_shape, l_dtype, l_dev, l_req = ctx.left_meta
        r_shape, r_dtype, r_dev, r_req = ctx.right_meta
        g_left = None
        if l_req:
            l_any = (
                sel_nan.any(dim=1, keepdim=True)
                if sel_nan.shape[1] > 0
                else torch.zeros((sel_nan.shape[0], 1), dtype=torch.bool, device=l_dev)
            )
            l_mask = l_any.expand(l_shape)
            g_left = torch.where(
                l_mask,
                torch.full(l_shape, torch.nan, dtype=l_dtype, device=l_dev),
                torch.zeros(l_shape, dtype=l_dtype, device=l_dev),
            )
        g_right = None
        if r_req:
            r_any = (
                sel_nan.any(dim=0).unsqueeze(1)
                if sel_nan.shape[0] > 0
                else torch.zeros((sel_nan.shape[1], 1), dtype=torch.bool, device=r_dev)
            )
            r_mask = r_any.expand(r_shape)
            g_right = torch.where(
                r_mask,
                torch.full(r_shape, torch.nan, dtype=r_dtype, device=r_dev),
                torch.zeros(r_shape, dtype=r_dtype, device=r_dev),
            )
        return grad_clean, None, None, None, g_left, g_right


def _lorentz_half_diff(
    su: torch.Tensor, ru_s: torch.Tensor, tl_s: torch.Tensor,
    sv: torch.Tensor, rv_s: torch.Tensor, tr_s: torch.Tensor,
    tiny: float,
) -> torch.Tensor:
    """Exact Sterbenz-cancellation-free 0.5 * (asinh(sqrt(c)*r_u) - asinh(sqrt(c)*r_v)) across all scales & curvatures."""
    su_d = su.detach()
    sv_d = sv.detach()
    hi_s = safe_maximum(su_d, sv_d)
    lo_s = safe_minimum(su_d, sv_d)
    near_scale = (lo_s > 0) & (0.5 * hi_s < lo_s)
    safe_sv = torch.where(near_scale, sv_d, torch.ones_like(sv_d))
    r_s = torch.where(near_scale, su_d / safe_sv, torch.ones_like(su_d))
    # Sterbenz-exact difference (su - sv) / sv * ru_s + (ru_s - rv_s) == r_s * ru_s - rv_s without losing mantissa bits
    delta_r = torch.where(near_scale, ((su_d - sv_d) / safe_sv) * ru_s + (ru_s - rv_s), torch.zeros_like(ru_s))
    ru_sc = r_s * ru_s
    tu_sc = r_s * tl_s
    den_near = safe_clamp_min(ru_sc * tr_s + rv_s * tu_sc, tiny)
    sinh_diff = torch.where(near_scale, (delta_r * (ru_sc + rv_s)) / den_near, torch.zeros_like(ru_s))
    hd_near = 0.5 * torch.asinh(sinh_diff)
    a_s = safe_clamp_min(tl_s + ru_s, tiny)
    b_s = safe_clamp_min(tr_s + rv_s, tiny)
    hd_far = 0.5 * ((torch.log(su) - torch.log(sv)) + (torch.log(a_s) - torch.log(b_s)))
    return torch.where(near_scale, hd_near, hd_far)


class _ScaledL2Norm(torch.autograd.Function):
    """Overflow-, underflow-, and backward-grad_out*scale-overflow-free L2 norm with NaN/inf row isolation."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] == 0:
            out = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
            ctx.save_for_backward(torch.empty_like(x), torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device), x)
            return out
        scale = x.abs().amax(dim=-1, keepdim=True)
        bad = (~torch.isfinite(x)).any(dim=-1)
        nz = (scale > 0) & (~bad.unsqueeze(-1))
        safe_scale = torch.where(nz, scale, torch.ones_like(scale))
        x_s = torch.where(nz, x / safe_scale, torch.zeros_like(x))
        sq_s = x_s.square().sum(dim=-1)
        nz_1 = nz.squeeze(-1)
        norm_s = torch.sqrt(torch.where(nz_1, sq_s, torch.ones_like(sq_s)))
        out = torch.where(nz_1, safe_scale.squeeze(-1) * norm_s, torch.zeros_like(sq_s))
        out = torch.where(bad, x.abs().sum(dim=-1), out)
        unit = torch.where(nz, x_s / norm_s.unsqueeze(-1), torch.zeros_like(x))
        ctx.save_for_backward(unit, bad, x)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        unit, bad, x = ctx.saved_tensors
        if x.shape[-1] == 0:
            return torch.empty_like(x)
        go = grad_out.unsqueeze(-1)
        g = torch.where((unit != 0) | torch.isnan(go), go * unit, torch.zeros_like(unit))
        nz_go = (grad_out != 0).unsqueeze(-1)
        has_nan_row = torch.isnan(x).any(dim=-1, keepdim=True)
        inf_grad = torch.where(torch.isinf(x), torch.sign(x) * go, torch.zeros_like(x))
        bad_grad = torch.where(nz_go, torch.where(has_nan_row, torch.full_like(x, torch.nan), inf_grad), torch.zeros_like(x))
        return torch.where(bad.unsqueeze(-1), bad_grad, g)


def _safe_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Overflow- and eps-bias-free L2 distance between matching tensors with finite zero-diff gradient and NaN propagation."""
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    l_c = _safe_upcast_lowp(left).to(comp_dtype)
    r_c = _safe_upcast_lowp(right).to(comp_dtype)
    out = _ScaledL2Norm.apply(l_c - r_c)
    return _cast_back_lowp(out, orig_dtype)


def _scaled_euc_dist(left: torch.Tensor, right: torch.Tensor, scale: float) -> torch.Tensor:
    """Compute scale * ||left - right||_2 without float32 overflow (scale < 1, huge coords) or Metal FTZ (huge scale, tiny coords)."""
    if scale == 1.0:
        return _safe_l2(left, right)
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    l_c = _safe_upcast_lowp(left).to(comp_dtype)
    r_c = _safe_upcast_lowp(right).to(comp_dtype)
    if l_c.shape[-1] == 0:
        return _cast_back_lowp((l_c + r_c).sum(dim=-1), orig_dtype)
    lo_thr = 1e-140 if comp_dtype == torch.float64 else 1e-15
    finfo = torch.finfo(comp_dtype)
    hi_lim = float(finfo.max) * 0.25 / math.sqrt(max(1, int(l_c.shape[-1])))
    tiny = float(finfo.tiny)
    if scale < lo_thr:
        out = _ScaledL2Norm.apply(_mul_by_pos_float_safe(l_c, scale) - _mul_by_pos_float_safe(r_c, scale))
    elif scale < 1.0:
        l_fin = torch.isfinite(l_c.detach()).all(dim=-1, keepdim=True)
        r_fin = torch.isfinite(r_c.detach()).all(dim=-1, keepdim=True)
        rmax = safe_maximum(l_c.detach().abs().amax(dim=-1, keepdim=True), r_c.detach().abs().amax(dim=-1, keepdim=True))
        need_pre = l_fin & r_fin & (rmax > hi_lim)
        l_pre = torch.where(need_pre, l_c, torch.zeros_like(l_c))
        r_pre = torch.where(need_pre, r_c, torch.zeros_like(r_c))
        l_post = torch.where(need_pre, torch.zeros_like(l_c), l_c)
        r_post = torch.where(need_pre, torch.zeros_like(r_c), r_c)
        out_pre = _ScaledL2Norm.apply(_mul_by_pos_float_safe(l_pre, scale) - _mul_by_pos_float_safe(r_pre, scale))
        out_post = _mul_by_pos_float_safe(_ScaledL2Norm.apply(l_post - r_post), scale)
        out = torch.where(need_pre.squeeze(-1), out_pre, out_post)
    else:
        l_fin = torch.isfinite(l_c.detach()).all(dim=-1, keepdim=True)
        r_fin = torch.isfinite(r_c.detach()).all(dim=-1, keepdim=True)
        rmax = safe_maximum(l_c.detach().abs().amax(dim=-1, keepdim=True), r_c.detach().abs().amax(dim=-1, keepdim=True))
        log_hi_s = math.log(hi_lim) - math.log(scale)
        can_pre = l_fin & r_fin & (rmax > tiny) & (torch.log(safe_clamp_min(rmax, tiny)) <= log_hi_s)
        l_pre = torch.where(can_pre, l_c, torch.zeros_like(l_c))
        r_pre = torch.where(can_pre, r_c, torch.zeros_like(r_c))
        l_post = torch.where(can_pre, torch.zeros_like(l_c), l_c)
        r_post = torch.where(can_pre, torch.zeros_like(r_c), r_c)
        out_pre = _ScaledL2Norm.apply(_mul_by_pos_float_safe(l_pre, scale) - _mul_by_pos_float_safe(r_pre, scale))
        out_post = _mul_by_pos_float_safe(_ScaledL2Norm.apply(l_post - r_post), scale)
        out = torch.where(can_pre.squeeze(-1), out_pre, out_post)
    return _cast_back_lowp(out, orig_dtype)


def _weighted_hypot(terms: list[torch.Tensor]) -> torch.Tensor:
    """Overflow- and eps-bias-free sqrt(sum_k terms[k]^2) with NaN/inf propagation."""
    if len(terms) == 1:
        return terms[0].abs()
    return _ScaledL2Norm.apply(torch.stack(terms, dim=-1))


def lorentz_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0, *, unit_scale: bool = False) -> torch.Tensor:
    """Elementwise exact geodesic distance on the Lorentz hyperboloid L_c^d (hysteresis-safe & Metal-FTZ-free)."""
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    log_half_c = 0.5 * math.log(c)
    left_raw = _safe_upcast_lowp(left).to(comp_dtype)
    right_raw = _safe_upcast_lowp(right).to(comp_dtype)
    if left_raw.shape[-1] == 0:
        return _cast_back_lowp((left_raw + right_raw).sum(dim=-1), orig_dtype)
    tiny = float(torch.finfo(comp_dtype).tiny)

    nan_l = torch.isnan(left_raw.detach()).any(dim=-1)
    nan_r = torch.isnan(right_raw.detach()).any(dim=-1)
    inf_l = torch.isinf(left_raw.detach()).any(dim=-1) & (~nan_l)
    inf_r = torch.isinf(right_raw.detach()).any(dim=-1) & (~nan_r)
    bad_l = nan_l | inf_l
    bad_r = nan_r | inf_r
    is_bad = bad_l | bad_r
    pair_nan = nan_l | nan_r | (inf_l & inf_r)
    left = torch.where(bad_l.unsqueeze(-1), torch.zeros_like(left_raw), left_raw)
    right = torch.where(bad_r.unsqueeze(-1), torch.zeros_like(right_raw), right_raw)

    su_raw = left.abs().amax(dim=-1, keepdim=True).detach()
    sv_raw = right.abs().amax(dim=-1, keepdim=True).detach()
    zero_u = (su_raw <= tiny).squeeze(-1)
    zero_v = (sv_raw <= tiny).squeeze(-1)
    su = torch.where(zero_u.unsqueeze(-1), torch.ones_like(su_raw), su_raw)
    sv = torch.where(zero_v.unsqueeze(-1), torch.ones_like(sv_raw), sv_raw)
    l_s = torch.where(zero_u.unsqueeze(-1), torch.zeros_like(left), left / su)
    r_s = torch.where(zero_v.unsqueeze(-1), torch.zeros_like(right), right / sv)
    u_s_sq = l_s.square().sum(dim=-1)
    v_s_sq = r_s.square().sum(dim=-1)
    su_1 = su.squeeze(-1)
    sv_1 = sv.squeeze(-1)
    ru_s_raw = torch.sqrt(torch.where(zero_u, torch.ones_like(u_s_sq), u_s_sq))
    rv_s_raw = torch.sqrt(torch.where(zero_v, torch.ones_like(v_s_sq), v_s_sq))
    log_su_c = torch.log(su_1) + log_half_c
    log_sv_c = torch.log(sv_1) + log_half_c
    log_ru_c = log_su_c + torch.log(safe_clamp_min(ru_s_raw.detach(), tiny))
    log_rv_c = log_sv_c + torch.log(safe_clamp_min(rv_s_raw.detach(), tiny))

    # Hysteresis regimes:
    # (B) both_near: max(sqrt(c)*r_u, sqrt(c)*r_v) <= 1.0  (exact scaled Cartesian, zero cancellation at 0.1)
    # (A) use_polar: min(sqrt(c)*r_u, sqrt(c)*r_v) > 0.1 and not both_near
    # (C) mixed:     one <= 0.1 and the other > 1.0         (guaranteed delta >= 0.41, zero cancellation)
    very_far_u = (~zero_u) & (log_ru_c > 0.0)
    very_far_v = (~zero_v) & (log_rv_c > 0.0)
    far_u = (~zero_u) & (log_ru_c > math.log(0.1))
    far_v = (~zero_v) & (log_rv_c > math.log(0.1))
    both_near = (~very_far_u) & (~very_far_v)
    use_polar = far_u & far_v & (~both_near)

    # Dimensionless normalized time component t / (sqrt(c) * su) = sqrt(1/(su*sqrt(c))^2 + ||l_s||^2) (zero FTZ & zero log_half_c cancellation)
    mid_u = (log_su_c >= -30.0) & (log_su_c <= 30.0)
    mid_v = (log_sv_c >= -30.0) & (log_sv_c <= 30.0)
    su_mid = torch.where(mid_u, su_1, torch.ones_like(su_1))
    sv_mid = torch.where(mid_v, sv_1, torch.ones_like(sv_1))
    inv_su_c = torch.where(mid_u, 1.0 / safe_clamp_min(su_mid * sqrt_c, tiny), torch.exp(safe_clamp_max(-log_su_c, 30.0)))
    inv_sv_c = torch.where(mid_v, 1.0 / safe_clamp_min(sv_mid * sqrt_c, tiny), torch.exp(safe_clamp_max(-log_sv_c, 30.0)))
    tl_s = torch.sqrt(inv_su_c.square() + u_s_sq)
    tr_s = torch.sqrt(inv_sv_c.square() + v_s_sq)

    # (A) Polar regime
    ru_s = torch.where(far_u, ru_s_raw, torch.ones_like(ru_s_raw))
    rv_s = torch.where(far_v, rv_s_raw, torch.ones_like(rv_s_raw))
    half_diff = _lorentz_half_diff(su_1, ru_s, tl_s, sv_1, rv_s, tr_s, tiny)
    u_hat = l_s / ru_s.unsqueeze(-1)
    v_hat = r_s / rv_s.unsqueeze(-1)
    ang_unit = _safe_l2(u_hat, v_hat)
    log_ang_pref = math.log(0.5) + 0.5 * (
        log_su_c + torch.log(safe_clamp_min(ru_s, tiny))
        + log_sv_c + torch.log(safe_clamp_min(rv_s, tiny))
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
    asinh_polar = _asinh_scaled(s_polar_k, log_k)
    d_polar = (2.0 * asinh_polar) if unit_scale else ((2.0 / sqrt_c) * asinh_polar)

    # (B) Near-origin regime (max(sqrt(c)*r) <= 1.0): amax-scaled Cartesian chord (unit-scaled for sqrt_c >= 1 to avoid Metal FTZ)
    zero_l = torch.zeros_like(left)
    zero_r = torch.zeros_like(right)
    lc = torch.where(both_near.unsqueeze(-1), left, zero_l)
    rc = torch.where(both_near.unsqueeze(-1), right, zero_r)
    u_n = lc * sqrt_c
    v_n = rc * sqrt_c
    tu_n = torch.sqrt(1.0 + u_n.square().sum(dim=-1))
    tv_n = torch.sqrt(1.0 + v_n.square().sum(dim=-1))
    if sqrt_c >= 1.0:
        diff_c = u_n - v_n
    else:
        diff_c = lc - rc
    sd_c = diff_c.detach().abs().amax(dim=-1, keepdim=True)
    bad_c = (~torch.isfinite(diff_c.detach())).any(dim=-1)
    nz_c = (sd_c > 0) & (~bad_c.unsqueeze(-1))
    safe_sd_c = torch.where(nz_c, sd_c, torch.ones_like(sd_c))
    diff_cs = torch.where(nz_c, diff_c / safe_sd_c, torch.zeros_like(diff_c))
    dt_cs = (diff_cs * (u_n + v_n)).sum(dim=-1) / (tu_n + tv_n)
    cart_sq_s = safe_clamp_min(diff_cs.square().sum(dim=-1) - dt_cs.square(), 0.0)
    nz_c1 = nz_c.squeeze(-1)
    d_cart_raw = torch.where(
        nz_c1,
        safe_sd_c.squeeze(-1) * torch.sqrt(torch.where(nz_c1, cart_sq_s, torch.ones_like(cart_sq_s))),
        torch.zeros_like(cart_sq_s),
    )
    d_cart_raw = torch.where(bad_c, diff_c.abs().sum(dim=-1), d_cart_raw)
    if sqrt_c >= 1.0:
        s_cart = 0.5 * d_cart_raw
        small_cart = s_cart < (1e-6 if comp_dtype == torch.float64 else 1e-3)
        d_cart_unit = torch.where(small_cart, d_cart_raw, 2.0 * torch.asinh(s_cart))
        d_cart = d_cart_unit if unit_scale else _div_by_pos_float_safe(d_cart_unit, sqrt_c)
    else:
        s_cart = 0.5 * sqrt_c * d_cart_raw
        small_cart = s_cart < (1e-6 if comp_dtype == torch.float64 else 1e-3)
        if unit_scale:
            d_cart = torch.where(small_cart, _mul_by_pos_float_safe(d_cart_raw, sqrt_c), 2.0 * torch.asinh(s_cart))
        else:
            d_cart = torch.where(small_cart, d_cart_raw, (2.0 / sqrt_c) * torch.asinh(s_cart))

    # (C) Mixed regime (one <= 0.1, one > 1.0): dimensionless normalized far point + unit-curvature near point
    u_sm = torch.where((~far_u).unsqueeze(-1), left, zero_l) * sqrt_c
    v_sm = torch.where((~far_v).unsqueeze(-1), right, zero_r) * sqrt_c
    t_un = torch.where(~far_u, torch.sqrt(1.0 + u_sm.square().sum(dim=-1)), torch.zeros_like(tl_s))
    t_vn = torch.where(~far_v, torch.sqrt(1.0 + v_sm.square().sum(dim=-1)), torch.zeros_like(tr_s))
    lf_s = torch.where(very_far_u.unsqueeze(-1), l_s, zero_l)
    rf_s = torch.where(very_far_v.unsqueeze(-1), r_s, zero_r)
    tlf_s = torch.where(very_far_u, tl_s, torch.zeros_like(tl_s))
    trf_s = torch.where(very_far_v, tr_s, torch.zeros_like(tr_s))
    log_sm_u = torch.where(very_far_u, log_su_c, torch.where(very_far_v, log_sv_c, torch.zeros_like(log_su_c))).detach()
    inv_sm_u = torch.exp(safe_clamp_max(-log_sm_u, 30.0))
    prod_t_s = tlf_s * t_vn + t_un * trf_s
    dot_s = (lf_s * v_sm).sum(dim=-1) + (u_sm * rf_s).sum(dim=-1)
    half_dir_s = safe_clamp_min(0.5 * (prod_t_s - dot_s - inv_sm_u), 0.0)
    nz_d = (half_dir_s.detach() > 0) | torch.isnan(half_dir_s.detach())
    s_dir_k = torch.where(nz_d, torch.sqrt(torch.where(nz_d, half_dir_s, torch.ones_like(half_dir_s))), torch.zeros_like(half_dir_s))
    asinh_dir = _asinh_scaled(s_dir_k, 0.5 * log_sm_u)
    d_direct = (2.0 * asinh_dir) if unit_scale else ((2.0 / sqrt_c) * asinh_dir)

    out_clean = torch.where(both_near, d_cart, torch.where(use_polar, d_polar, d_direct))
    bad_val = torch.where(pair_nan, torch.full_like(out_clean, torch.nan), torch.full_like(out_clean, torch.inf))
    out = _IsolateBadRows.apply(out_clean, bad_val, is_bad, pair_nan, True, left_raw, right_raw)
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
    """Exact underflow- and Metal-FTZ-free pairwise L2 norm between unit-scale vectors with NaN propagation."""
    return _pairwise_l2_scaled(u_hat, v_hat)


def _pairwise_l2_scaled(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Per-pair row-isolated chunked overflow/underflow-free pairwise L2 norm with native MPS autograd."""
    if left.shape[0] == 0 or right.shape[0] == 0 or left.shape[1] == 0:
        return torch.zeros((left.shape[0], right.shape[0]), dtype=left.dtype, device=left.device)
    b_n = right.shape[0]
    d = left.shape[1]
    chunk = max(1, 16_000_000 // max(1, b_n * d))
    parts = []
    for start in range(0, left.shape[0], chunk):
        diff = left[start:start + chunk].unsqueeze(1) - right.unsqueeze(0)
        parts.append(_ScaledL2Norm.apply(diff))
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def _pairwise_l2(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Expected 2-D coordinate matrices with matching widths")
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    l_c = _safe_upcast_lowp(left).to(comp_dtype)
    r_c = _safe_upcast_lowp(right).to(comp_dtype)
    if l_c.shape[0] == 0 or r_c.shape[0] == 0 or l_c.shape[1] == 0:
        return _cast_back_lowp(l_c.sum(dim=-1, keepdim=True) + r_c.sum(dim=-1).unsqueeze(0), orig_dtype)
    if l_c.device.type == "mps" or (l_c.shape[0] * r_c.shape[0] * l_c.shape[1] <= 4_000_000):
        out = _pairwise_l2_scaled(l_c, r_c)
    else:
        hi_thr = 1e140 if comp_dtype == torch.float64 else 1e15
        lo_thr = 1e-140 if comp_dtype == torch.float64 else 1e-15
        l_abs = l_c.detach().abs()
        r_abs = r_c.detach().abs()
        needs_scaled = bool(
            (~torch.isfinite(l_abs)).any().item()
            or (~torch.isfinite(r_abs)).any().item()
            or (l_abs > hi_thr).any().item()
            or (r_abs > hi_thr).any().item()
            or ((l_abs > 0) & (l_abs < lo_thr)).any().item()
            or ((r_abs > 0) & (r_abs < lo_thr)).any().item()
        )
        if needs_scaled:
            out = _pairwise_l2_scaled(l_c, r_c)
        else:
            out = torch.cdist(l_c, r_c, compute_mode="donot_use_mm_for_euclid_dist")
            if not torch.is_grad_enabled():
                under = (out >= 0) & (out < lo_thr)
                if under.any():
                    ii, jj = torch.nonzero(under, as_tuple=True)
                    chunk = max(1, 2_000_000 // max(1, l_c.shape[1]))
                    for st in range(0, len(ii), chunk):
                        ci = ii[st:st + chunk]
                        cj = jj[st:st + chunk]
                        out[ci, cj] = _ScaledL2Norm.apply(l_c[ci] - r_c[cj])
    return _cast_back_lowp(out, orig_dtype)


def _pairwise_scaled_l2(left: torch.Tensor, right: torch.Tensor, scale: float) -> torch.Tensor:
    """Pairwise scale * ||left - right||_2 avoiding overflow (scale < 1, huge coords) and Metal FTZ (scale > 1, tiny coords)."""
    if scale == 1.0:
        return _pairwise_l2(left, right)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Expected 2-D coordinate matrices with matching widths")
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    l_c = _safe_upcast_lowp(left).to(comp_dtype)
    r_c = _safe_upcast_lowp(right).to(comp_dtype)
    if l_c.shape[0] == 0 or r_c.shape[0] == 0 or l_c.shape[1] == 0:
        return _cast_back_lowp(l_c.sum(dim=-1, keepdim=True) + r_c.sum(dim=-1).unsqueeze(0), orig_dtype)
    lo_thr = 1e-140 if comp_dtype == torch.float64 else 1e-15
    finfo = torch.finfo(comp_dtype)
    hi_lim = float(finfo.max) * 0.25 / math.sqrt(max(1, int(l_c.shape[1])))
    tiny = float(finfo.tiny)
    if scale < lo_thr:
        out = _pairwise_l2(_mul_by_pos_float_safe(l_c, scale), _mul_by_pos_float_safe(r_c, scale))
    elif scale < 1.0:
        l_fin = torch.isfinite(l_c.detach()).all(dim=-1)
        r_fin = torch.isfinite(r_c.detach()).all(dim=-1)
        l_am = torch.where(l_fin, l_c.detach().abs().amax(dim=-1), torch.zeros_like(l_c[:, 0]))
        r_am = torch.where(r_fin, r_c.detach().abs().amax(dim=-1), torch.zeros_like(r_c[:, 0]))
        need_pre = (l_fin[:, None] & r_fin[None, :]) & ((l_am[:, None] > hi_lim) | (r_am[None, :] > hi_lim))
        if not need_pre.any():
            out = _mul_by_pos_float_safe(_pairwise_l2(l_c, r_c), scale)
        elif need_pre.all():
            out = _pairwise_l2(_mul_by_pos_float_safe(l_c, scale), _mul_by_pos_float_safe(r_c, scale))
        else:
            l_any_pre = need_pre.any(dim=1, keepdim=True)
            r_any_pre = need_pre.any(dim=0).unsqueeze(1)
            out_pre = _pairwise_l2(
                _mul_by_pos_float_safe(torch.where(l_any_pre, l_c, torch.zeros_like(l_c)), scale),
                _mul_by_pos_float_safe(torch.where(r_any_pre, r_c, torch.zeros_like(r_c)), scale),
            )
            l_any_post = (~need_pre).any(dim=1, keepdim=True)
            r_any_post = (~need_pre).any(dim=0).unsqueeze(1)
            out_post = _mul_by_pos_float_safe(
                _pairwise_l2(
                    torch.where(l_any_post, l_c, torch.zeros_like(l_c)),
                    torch.where(r_any_post, r_c, torch.zeros_like(r_c)),
                ),
                scale,
            )
            out = torch.where(need_pre, out_pre, out_post)
    else:
        l_fin = torch.isfinite(l_c.detach()).all(dim=-1)
        r_fin = torch.isfinite(r_c.detach()).all(dim=-1)
        l_am = torch.where(l_fin, l_c.detach().abs().amax(dim=-1), torch.zeros_like(l_c[:, 0]))
        r_am = torch.where(r_fin, r_c.detach().abs().amax(dim=-1), torch.zeros_like(r_c[:, 0]))
        log_hi_s = math.log(hi_lim) - math.log(scale)
        l_ok = l_fin & ((l_am <= tiny) | (torch.log(safe_clamp_min(l_am, tiny)) <= log_hi_s))
        r_ok = r_fin & ((r_am <= tiny) | (torch.log(safe_clamp_min(r_am, tiny)) <= log_hi_s))
        can_pre = l_ok[:, None] & r_ok[None, :]
        if can_pre.all():
            out = _pairwise_l2(_mul_by_pos_float_safe(l_c, scale), _mul_by_pos_float_safe(r_c, scale))
        elif not can_pre.any():
            out = _mul_by_pos_float_safe(_pairwise_l2(l_c, r_c), scale)
        else:
            l_any_pre = can_pre.any(dim=1, keepdim=True)
            r_any_pre = can_pre.any(dim=0).unsqueeze(1)
            out_pre = _pairwise_l2(
                _mul_by_pos_float_safe(torch.where(l_any_pre, l_c, torch.zeros_like(l_c)), scale),
                _mul_by_pos_float_safe(torch.where(r_any_pre, r_c, torch.zeros_like(r_c)), scale),
            )
            l_any_post = (~can_pre).any(dim=1, keepdim=True)
            r_any_post = (~can_pre).any(dim=0).unsqueeze(1)
            out_post = _mul_by_pos_float_safe(
                _pairwise_l2(
                    torch.where(l_any_post, l_c, torch.zeros_like(l_c)),
                    torch.where(r_any_post, r_c, torch.zeros_like(r_c)),
                ),
                scale,
            )
            out = torch.where(can_pre, out_pre, out_post)
    return _cast_back_lowp(out, orig_dtype)


def lorentz_pairwise_distance(left: torch.Tensor, right: torch.Tensor, curvature: float = 1.0, *, unit_scale: bool = False) -> torch.Tensor:
    """Pairwise exact Lorentz geodesic distance matrix between left (B, d) and right (N, d) (hysteresis-safe & Metal-FTZ-free)."""
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError("Expected 2-D coordinate matrices with matching widths")
    orig_dtype = torch.result_type(left, right)
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    log_half_c = 0.5 * math.log(c)
    left_raw = _safe_upcast_lowp(left).to(comp_dtype)
    right_raw = _safe_upcast_lowp(right).to(comp_dtype)
    if left_raw.shape[0] == 0 or right_raw.shape[0] == 0 or left_raw.shape[1] == 0:
        return _cast_back_lowp(
            left_raw.sum(dim=-1, keepdim=True) + right_raw.sum(dim=-1).unsqueeze(0),
            orig_dtype,
        )
    tiny = float(torch.finfo(comp_dtype).tiny)

    nan_l = torch.isnan(left_raw.detach()).any(dim=-1)
    nan_r = torch.isnan(right_raw.detach()).any(dim=-1)
    inf_l = torch.isinf(left_raw.detach()).any(dim=-1) & (~nan_l)
    inf_r = torch.isinf(right_raw.detach()).any(dim=-1) & (~nan_r)
    bad_l = nan_l | inf_l
    bad_r = nan_r | inf_r
    is_bad = bad_l.unsqueeze(1) | bad_r.unsqueeze(0)
    pair_nan = nan_l.unsqueeze(1) | nan_r.unsqueeze(0) | (inf_l.unsqueeze(1) & inf_r.unsqueeze(0))
    left = torch.where(bad_l.unsqueeze(-1), torch.zeros_like(left_raw), left_raw)
    right = torch.where(bad_r.unsqueeze(-1), torch.zeros_like(right_raw), right_raw)

    su_raw = left.abs().amax(dim=-1, keepdim=True).detach() if left.shape[1] else torch.zeros((left.shape[0], 1), dtype=comp_dtype, device=left.device)
    sv_raw = right.abs().amax(dim=-1, keepdim=True).detach() if right.shape[1] else torch.zeros((right.shape[0], 1), dtype=comp_dtype, device=right.device)
    zero_u = su_raw <= tiny
    zero_v_col = sv_raw <= tiny
    su = torch.where(zero_u, torch.ones_like(su_raw), su_raw)
    sv_col = torch.where(zero_v_col, torch.ones_like(sv_raw), sv_raw)
    l_s = torch.where(zero_u, torch.zeros_like(left), left / su)
    r_s = torch.where(zero_v_col, torch.zeros_like(right), right / sv_col)
    u_s_sq = l_s.square().sum(dim=-1, keepdim=True)
    v_s_sq = r_s.square().sum(dim=-1).unsqueeze(0)
    sv_row = sv_col.transpose(0, 1)
    zero_v = zero_v_col.transpose(0, 1)
    ru_s_raw = torch.sqrt(torch.where(zero_u, torch.ones_like(u_s_sq), u_s_sq))
    rv_s_raw = torch.sqrt(torch.where(zero_v, torch.ones_like(v_s_sq), v_s_sq))
    log_su_c = torch.log(su) + log_half_c
    log_sv_c = torch.log(sv_row) + log_half_c
    log_ru_c = log_su_c + torch.log(safe_clamp_min(ru_s_raw.detach(), tiny))
    log_rv_c = log_sv_c + torch.log(safe_clamp_min(rv_s_raw.detach(), tiny))

    very_far_u = (~zero_u) & (log_ru_c > 0.0)
    very_far_v = (~zero_v) & (log_rv_c > 0.0)
    far_u = (~zero_u) & (log_ru_c > math.log(0.1))
    far_v = (~zero_v) & (log_rv_c > math.log(0.1))
    both_near = (~very_far_u) & (~very_far_v)
    use_polar = far_u & far_v & (~both_near)

    mid_u = (log_su_c >= -30.0) & (log_su_c <= 30.0)
    mid_v = (log_sv_c >= -30.0) & (log_sv_c <= 30.0)
    su_mid = torch.where(mid_u, su, torch.ones_like(su))
    sv_mid = torch.where(mid_v, sv_row, torch.ones_like(sv_row))
    inv_su_c = torch.where(mid_u, 1.0 / safe_clamp_min(su_mid * sqrt_c, tiny), torch.exp(safe_clamp_max(-log_su_c, 30.0)))
    inv_sv_c = torch.where(mid_v, 1.0 / safe_clamp_min(sv_mid * sqrt_c, tiny), torch.exp(safe_clamp_max(-log_sv_c, 30.0)))
    tl_s = torch.sqrt(inv_su_c.square() + u_s_sq)
    tr_s = torch.sqrt(inv_sv_c.square() + v_s_sq)

    # (A) Polar regime
    ru_s = torch.where(far_u, ru_s_raw, torch.ones_like(ru_s_raw))
    rv_s = torch.where(far_v, rv_s_raw, torch.ones_like(rv_s_raw))
    half_diff = _lorentz_half_diff(su, ru_s, tl_s, sv_row, rv_s, tr_s, tiny)
    u_hat = l_s / ru_s
    v_hat = r_s / rv_s.transpose(0, 1)
    ang_unit = _pairwise_l2_unit(u_hat, v_hat)
    log_ang_pref = math.log(0.5) + 0.5 * (
        log_su_c + torch.log(safe_clamp_min(ru_s, tiny))
        + log_sv_c + torch.log(safe_clamp_min(rv_s, tiny))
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
    asinh_polar = _asinh_scaled(s_polar_k, log_k)
    d_polar = (2.0 * asinh_polar) if unit_scale else ((2.0 / sqrt_c) * asinh_polar)

    # (B) Near-origin regime (max(sqrt(c)*r) <= 1.0): exact chunked scaled Cartesian chord (unit-scaled for sqrt_c >= 1 to avoid Metal FTZ)
    zero_l = torch.zeros_like(left)
    zero_r = torch.zeros_like(right)
    near_u_1 = ~very_far_u
    near_v_1_col = ~very_far_v.transpose(0, 1)
    lc = torch.where(near_u_1, left, zero_l)
    rc = torch.where(near_v_1_col, right, zero_r)
    u_n = lc * sqrt_c
    v_n = rc * sqrt_c
    tu_n = torch.sqrt(1.0 + u_n.square().sum(dim=-1, keepdim=True))
    tv_n = torch.sqrt(1.0 + v_n.square().sum(dim=-1).unsqueeze(0))
    b_n = right.shape[0]
    d_dim = left.shape[1]
    if d_dim == 0:
        d_cart_raw = torch.zeros((left.shape[0], b_n), dtype=comp_dtype, device=left.device)
    else:
        col_chunk = b_n if b_n * d_dim <= 16_000_000 else max(1, 16_000_000 // max(1, d_dim))
        row_chunk = max(1, 16_000_000 // max(1, col_chunk * d_dim))
        use_unit_diff = sqrt_c >= 1.0
        row_parts = []
        for r0 in range(0, left.shape[0], row_chunk):
            r1 = min(r0 + row_chunk, left.shape[0])
            lc_blk = u_n[r0:r1] if use_unit_diff else lc[r0:r1]
            un_blk = u_n[r0:r1]
            tu_blk = tu_n[r0:r1]
            col_parts = []
            for c0 in range(0, b_n, col_chunk):
                c1 = min(c0 + col_chunk, b_n)
                rc_blk = v_n[c0:c1] if use_unit_diff else rc[c0:c1]
                diff_c = lc_blk.unsqueeze(1) - rc_blk.unsqueeze(0)
                sd_c = diff_c.detach().abs().amax(dim=-1, keepdim=True)
                bad_c = (~torch.isfinite(diff_c.detach())).any(dim=-1)
                nz_c = (sd_c > 0) & (~bad_c.unsqueeze(-1))
                safe_sd_c = torch.where(nz_c, sd_c, torch.ones_like(sd_c))
                diff_cs = torch.where(nz_c, diff_c / safe_sd_c, torch.zeros_like(diff_c))
                dt_cs = (diff_cs * (un_blk.unsqueeze(1) + v_n[c0:c1].unsqueeze(0))).sum(dim=-1) / (tu_blk + tv_n[:, c0:c1])
                cart_sq_s = safe_clamp_min(diff_cs.square().sum(dim=-1) - dt_cs.square(), 0.0)
                nz_c1 = nz_c.squeeze(-1)
                blk_raw = torch.where(
                    nz_c1,
                    safe_sd_c.squeeze(-1) * torch.sqrt(torch.where(nz_c1, cart_sq_s, torch.ones_like(cart_sq_s))),
                    torch.zeros_like(cart_sq_s),
                )
                blk_raw = torch.where(bad_c, diff_c.abs().sum(dim=-1), blk_raw)
                col_parts.append(blk_raw)
            row_parts.append(torch.cat(col_parts, dim=1) if len(col_parts) > 1 else col_parts[0])
        d_cart_raw = torch.cat(row_parts, dim=0) if len(row_parts) > 1 else row_parts[0]
    if sqrt_c >= 1.0:
        s_cart = 0.5 * d_cart_raw
        small_cart = s_cart < (1e-6 if comp_dtype == torch.float64 else 1e-3)
        d_cart_unit = torch.where(small_cart, d_cart_raw, 2.0 * torch.asinh(s_cart))
        d_cart = d_cart_unit if unit_scale else _div_by_pos_float_safe(d_cart_unit, sqrt_c)
    else:
        s_cart = 0.5 * sqrt_c * d_cart_raw
        small_cart = s_cart < (1e-6 if comp_dtype == torch.float64 else 1e-3)
        if unit_scale:
            d_cart = torch.where(small_cart, _mul_by_pos_float_safe(d_cart_raw, sqrt_c), 2.0 * torch.asinh(s_cart))
        else:
            d_cart = torch.where(small_cart, d_cart_raw, (2.0 / sqrt_c) * torch.asinh(s_cart))

    # (C) Mixed regime (one <= 0.1, one > 1.0)
    small_u = ~far_u
    small_v_col = ~far_v.transpose(0, 1)
    u_sm = torch.where(small_u, left, zero_l) * sqrt_c
    v_sm = torch.where(small_v_col, right, zero_r) * sqrt_c
    t_un = torch.where(small_u, torch.sqrt(1.0 + u_sm.square().sum(dim=-1, keepdim=True)), torch.zeros_like(tl_s))
    t_vn = torch.where(small_v_col.transpose(0, 1), torch.sqrt(1.0 + v_sm.square().sum(dim=-1).unsqueeze(0)), torch.zeros_like(tr_s))
    lf_s = torch.where(very_far_u, l_s, zero_l)
    rf_s = torch.where(very_far_v.transpose(0, 1), r_s, zero_r)
    tlf_s = torch.where(very_far_u, tl_s, torch.zeros_like(tl_s))
    trf_s = torch.where(very_far_v, tr_s, torch.zeros_like(tr_s))
    log_sm_u = torch.where(very_far_u, log_su_c, torch.where(very_far_v, log_sv_c, torch.zeros_like(log_su_c))).detach()
    inv_sm_u = torch.exp(safe_clamp_max(-log_sm_u, 30.0))
    dot_mixed_s = (lf_s @ v_sm.T) + (u_sm @ rf_s.T)
    prod_t_mixed_s = (tlf_s * t_vn) + (t_un * trf_s)
    half_dir_s = safe_clamp_min(0.5 * (prod_t_mixed_s - dot_mixed_s - inv_sm_u), 0.0)
    nz_d = (half_dir_s.detach() > 0) | torch.isnan(half_dir_s.detach())
    s_dir_k = torch.where(nz_d, torch.sqrt(torch.where(nz_d, half_dir_s, torch.ones_like(half_dir_s))), torch.zeros_like(half_dir_s))
    asinh_dir = _asinh_scaled(s_dir_k, 0.5 * log_sm_u)
    d_direct = (2.0 * asinh_dir) if unit_scale else ((2.0 / sqrt_c) * asinh_dir)

    out_clean = torch.where(both_near, d_cart, torch.where(use_polar, d_polar, d_direct))
    bad_val = torch.where(pair_nan, torch.full_like(out_clean, torch.nan), torch.full_like(out_clean, torch.inf))
    out = _IsolateBadPairs.apply(out_clean, bad_val, is_bad, pair_nan, left_raw, right_raw)
    return _cast_back_lowp(out, orig_dtype)


def poincare_to_lorentz(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-5) -> torch.Tensor:
    """Isometric diffeomorphism from Poincaré ball B_c^d to Lorentz spatial coordinates z in R^d."""
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    pts_raw = _safe_upcast_lowp(points).to(comp_dtype)
    if pts_raw.shape[-1] == 0:
        return _cast_back_lowp(pts_raw, orig_dtype)
    bad = (~torch.isfinite(pts_raw.detach())).any(dim=-1, keepdim=True)
    pts = torch.where(bad, torch.zeros_like(pts_raw), pts_raw)
    u2 = _poincare_u2_clamped(pts, c, 1.0 - eps)
    denom = safe_clamp_min(1.0 - u2, eps)
    out_clean = (2.0 / denom) * pts
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, pts_raw)
    return _cast_back_lowp(out, orig_dtype)


def lorentz_to_poincare(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric diffeomorphism from Lorentz spatial coordinates z in R^d to Poincaré ball B_c^d (Metal-FTZ-free)."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    pts_raw = _safe_upcast_lowp(points).to(comp_dtype)
    if pts_raw.shape[-1] == 0:
        return _cast_back_lowp(pts_raw, orig_dtype)
    sqrt_c = math.sqrt(c)
    log_half_c = 0.5 * math.log(c)
    tiny = float(torch.finfo(comp_dtype).tiny)
    bad = (~torch.isfinite(pts_raw.detach())).any(dim=-1, keepdim=True)
    pts = torch.where(bad, torch.zeros_like(pts_raw), pts_raw)
    scale = pts.abs().amax(dim=-1, keepdim=True).detach()
    zero_p = scale <= tiny
    safe_sc = torch.where(zero_p, torch.ones_like(scale), scale)
    p_s = torch.where(zero_p, torch.zeros_like(pts), pts / safe_sc)
    log_sc_c = torch.log(safe_sc) + log_half_c
    small = zero_p | (log_sc_c <= 0.0)
    # Regime 1 (sqrt(c) * scale <= 1.0): sc_c = sqrt(c) * scale in (0, 1], zero 1/c FTZ
    sc_c = torch.exp(torch.where(small, safe_clamp_max(log_sc_c, 0.0), torch.zeros_like(log_sc_c)))
    u_sq = (sc_c * p_s).square().sum(dim=-1, keepdim=True)
    out_small = pts / (1.0 + torch.sqrt(1.0 + u_sq))
    # Regime 2 (sqrt(c) * scale > 1.0): inv_sc_c = 1 / (sqrt(c) * scale) in [0, 1), ||p_s|| >= 1
    inv_sc_c = torch.exp(torch.where(small, torch.zeros_like(log_sc_c), safe_clamp_max(-log_sc_c, 0.0)))
    t_s = torch.sqrt(inv_sc_c.square() + p_s.square().sum(dim=-1, keepdim=True))
    out_big = (p_s / safe_clamp_min(inv_sc_c + t_s, 1.0)) / sqrt_c
    out_clean = torch.where(small, out_small, out_big)
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, pts_raw)
    res = _cast_back_lowp(out, orig_dtype)
    if orig_dtype in (torch.float16, torch.bfloat16):
        res = _clamp_lowp_open_ball(res, c)
    return res


def poincare_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Isometric logarithmic map at origin from Poincaré ball B_c^d to unit-metric tangent space (||v||_2 = d(0, x))."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    pts_raw = _safe_upcast_lowp(points).to(comp_dtype)
    if pts_raw.shape[-1] == 0:
        return _cast_back_lowp(pts_raw, orig_dtype)
    bad = (~torch.isfinite(pts_raw.detach())).any(dim=-1, keepdim=True)
    pts = torch.where(bad, torch.zeros_like(pts_raw), pts_raw)
    eps_s = 1e-15 if comp_dtype == torch.float64 else 1e-6
    bnd_eps = 1e-15 if comp_dtype == torch.float64 else 1e-5
    tiny = float(torch.finfo(comp_dtype).tiny)
    pts_am = pts.detach().abs().amax(dim=-1, keepdim=True)
    outside = (pts_am > tiny) & (0.5 * math.log(c) + torch.log(safe_clamp_min(pts_am, tiny)) >= 1.0)
    u_in = sqrt_c * torch.where(outside, torch.zeros_like(pts), pts)
    scaled_in = _ScaledL2Norm.apply(u_in).unsqueeze(-1)
    scaled_clamped = torch.where(outside, torch.full_like(scaled_in, 1.0 - bnd_eps), safe_clamp(scaled_in, 0.0, 1.0 - bnd_eps))
    small = (~outside) & (scaled_in < eps_s)
    s_safe = torch.where(small, torch.ones_like(scaled_clamped), scaled_clamped)
    factor = torch.where(small, torch.full_like(scaled_clamped, 2.0), 2.0 * torch.atanh(s_safe) / s_safe)
    out_clean = factor * pts
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, pts_raw)
    return _cast_back_lowp(out, orig_dtype)


def lorentz_logmap0(points: torch.Tensor, curvature: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    """Exact overflow-free logarithmic map at origin from Lorentz spatial coordinates to tangent space T_0 L_c^d."""
    del eps
    orig_dtype = points.dtype
    comp_dtype = _comp_dtype(orig_dtype)
    c = _check_curvature(curvature, dtype=comp_dtype)
    sqrt_c = math.sqrt(c)
    pts_raw = _safe_upcast_lowp(points).to(comp_dtype)
    if pts_raw.shape[-1] == 0:
        return _cast_back_lowp(pts_raw, orig_dtype)
    bad = (~torch.isfinite(pts_raw.detach())).any(dim=-1, keepdim=True)
    pts = torch.where(bad, torch.zeros_like(pts_raw), pts_raw)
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
    out_clean = torch.where(small, pts, (asinh_val / sqrt_c) * unit)
    bad_mask = bad.expand_as(out_clean)
    out = _IsolateBadRows.apply(out_clean, torch.full_like(out_clean, torch.nan), bad_mask, bad_mask, False, pts_raw)
    return _cast_back_lowp(out, orig_dtype)


def pairwise_distance(left, right, curvature=None, *, geometry=None, block_spec=None, unit_scale: bool = False):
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
        l_raw = _safe_upcast_lowp(left).to(comp_dtype)
        r_raw = _safe_upcast_lowp(right).to(comp_dtype)
        if l_raw.shape[0] == 0 or r_raw.shape[0] == 0 or l_raw.shape[1] == 0:
            return _cast_back_lowp(l_raw.sum(dim=-1, keepdim=True) + r_raw.sum(dim=-1).unsqueeze(0), orig_dtype)
        non_fin_l = (~torch.isfinite(l_raw.detach())).any(dim=-1)
        non_fin_r = (~torch.isfinite(r_raw.detach())).any(dim=-1)
        over_l = _poincare_overflow_rows(l_raw, sqrt_c, keepdim=False)
        over_r = _poincare_overflow_rows(r_raw, sqrt_c, keepdim=False)
        bad_l = non_fin_l | over_l
        bad_r = non_fin_r | over_r
        is_bad = bad_l[:, None] | bad_r[None, :]
        pair_nan = non_fin_l[:, None] | non_fin_r[None, :]
        l_clean = torch.where(bad_l.unsqueeze(-1), torch.zeros_like(l_raw), l_raw)
        r_clean = torch.where(bad_r.unsqueeze(-1), torch.zeros_like(r_raw), r_raw)
        m_eps = 1e-12 if comp_dtype == torch.float64 else 1e-6
        ml = safe_clamp_min(1.0 - _poincare_u2_clamped(l_clean, c, 1.0 - m_eps, keepdim=False), m_eps)
        mr = safe_clamp_min(1.0 - _poincare_u2_clamped(r_clean, c, 1.0 - m_eps, keepdim=False), m_eps)
        if (not unit_scale) and c < 1.0:
            raw_chord = _pairwise_l2(l_clean, r_clean)
            out_clean = _raw_ball_distance(raw_chord, ml[:, None], mr[None, :], c)
        else:
            unit_chord = _pairwise_scaled_l2(l_clean, r_clean, sqrt_c)
            out_clean = _unit_ball_distance(unit_chord, ml[:, None], mr[None, :], c, unit_scale=unit_scale)
        bad_val = torch.where(pair_nan, torch.full_like(out_clean, torch.nan), torch.full_like(out_clean, torch.inf))
        out = _IsolateBadPairs.apply(out_clean, bad_val, is_bad, pair_nan, l_raw, r_raw)
        return _cast_back_lowp(out, orig_dtype)
    if g == "lorentz":
        return lorentz_pairwise_distance(left, right, curvature=curvature, unit_scale=unit_scale)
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
            if bg == "euclidean":
                terms.append(_pairwise_scaled_l2(l_c[:, s:e], r_c[:, s:e], math.sqrt(float(bw))))
            elif float(bc) >= 1.0:
                dk_u = pairwise_distance(l_c[:, s:e], r_c[:, s:e], curvature=bc, geometry=bg, unit_scale=True)
                log_eff = 0.5 * math.log(float(bw)) - 0.5 * math.log(float(bc))
                terms.append(_mul_by_log_scale_safe(dk_u, log_eff))
            else:
                dk = pairwise_distance(l_c[:, s:e], r_c[:, s:e], curvature=bc, geometry=bg, unit_scale=False)
                terms.append(_mul_by_log_scale_safe(dk, 0.5 * math.log(float(bw))))
        out = _weighted_hypot(terms)
        return _cast_back_lowp(out, orig_dtype)
    raise ValueError(f"Unknown embedding geometry {g!r}")


class _EdgeDistances:
    has_radius_column: bool = False

    def forward(self, edges: torch.Tensor, targets=None, *, weight_scale: float = 1.0, unit_scale: bool = False) -> torch.Tensor:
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
            return lorentz_distance(left, right, float(self.curvature.item()), unit_scale=unit_scale)
        orig_dtype = torch.result_type(left, right)
        comp_dtype = _comp_dtype(orig_dtype)
        l_c = _safe_upcast_lowp(left).to(comp_dtype)
        r_c = _safe_upcast_lowp(right).to(comp_dtype)
        m_eps = 1e-12 if comp_dtype == torch.float64 else 1e-6
        if self.geometry == "product":
            ws_f = float(weight_scale)
            log_ws = math.log(ws_f) if ws_f != 1.0 else 0.0
            terms = []
            for (s, e), bg, bc, bw in zip(self.block_slices, self.block_geoms, self.block_curvatures, self.block_weights):
                lb, rb = l_c[..., s:e], r_c[..., s:e]
                log_sw = log_ws + 0.5 * math.log(float(bw))
                if bg == "lorentz":
                    bc_f = _check_curvature(bc, dtype=comp_dtype)
                    if bc_f >= 1.0:
                        dk_u = lorentz_distance(lb, rb, bc_f, unit_scale=True)
                        terms.append(_mul_by_log_scale_safe(dk_u, log_sw - 0.5 * math.log(bc_f)))
                    else:
                        dk = lorentz_distance(lb, rb, bc_f, unit_scale=False)
                        terms.append(_mul_by_log_scale_safe(dk, log_sw))
                elif bg == "hyperbolic":
                    if lb.shape[-1] == 0:
                        dk_u = (lb + rb).sum(dim=-1)
                        terms.append(dk_u)
                    else:
                        bc_f = _check_curvature(bc, dtype=comp_dtype)
                        sqrt_bc = math.sqrt(bc_f)
                        non_fin_b = (~torch.isfinite(lb.detach())).any(dim=-1) | (~torch.isfinite(rb.detach())).any(dim=-1)
                        over_b = _poincare_overflow_rows(lb, sqrt_bc, keepdim=False) | _poincare_overflow_rows(rb, sqrt_bc, keepdim=False)
                        bad_b = non_fin_b | over_b
                        lb_c = torch.where(bad_b.unsqueeze(-1), torch.zeros_like(lb), lb)
                        rb_c = torch.where(bad_b.unsqueeze(-1), torch.zeros_like(rb), rb)
                        ml_b = safe_clamp_min(1.0 - _poincare_u2_clamped(lb_c, bc_f, 1.0 - m_eps, keepdim=False), m_eps)
                        mr_b = safe_clamp_min(1.0 - _poincare_u2_clamped(rb_c, bc_f, 1.0 - m_eps, keepdim=False), m_eps)
                        if bc_f >= 1.0:
                            dk_clean = _unit_ball_distance(_scaled_euc_dist(lb_c, rb_c, sqrt_bc), ml_b, mr_b, bc_f, unit_scale=True)
                            bad_val_b = torch.where(non_fin_b, torch.full_like(dk_clean, torch.nan), torch.full_like(dk_clean, torch.inf))
                            dk_u = _IsolateBadRows.apply(dk_clean, bad_val_b, bad_b, non_fin_b, True, lb, rb)
                            terms.append(_mul_by_log_scale_safe(dk_u, log_sw - 0.5 * math.log(bc_f)))
                        else:
                            dk_clean = _raw_ball_distance(_safe_l2(lb_c, rb_c), ml_b, mr_b, bc_f)
                            bad_val_b = torch.where(non_fin_b, torch.full_like(dk_clean, torch.nan), torch.full_like(dk_clean, torch.inf))
                            dk_b = _IsolateBadRows.apply(dk_clean, bad_val_b, bad_b, non_fin_b, True, lb, rb)
                            terms.append(_mul_by_log_scale_safe(dk_b, log_sw))
                else:
                    if -700.0 <= log_sw <= 700.0:
                        terms.append(_scaled_euc_dist(lb, rb, math.exp(log_sw) if ws_f != 1.0 else math.sqrt(float(bw))))
                    else:
                        terms.append(_mul_by_pos_float_safe(_scaled_euc_dist(lb, rb, math.sqrt(float(bw))), ws_f))
            return _cast_back_lowp(_weighted_hypot(terms), orig_dtype)
        c = self.curvature
        if c is None:
            out = _scaled_euc_dist(l_c, r_c, float(self.distance_scale))
            return _cast_back_lowp(out, orig_dtype)
        if l_c.shape[-1] == 0:
            return _cast_back_lowp((l_c + r_c).sum(dim=-1), orig_dtype)
        c_f = _check_curvature(float(c.item()), dtype=comp_dtype)
        sqrt_c = math.sqrt(c_f)
        non_fin_h = (~torch.isfinite(l_c.detach())).any(dim=-1) | (~torch.isfinite(r_c.detach())).any(dim=-1)
        over_h = _poincare_overflow_rows(l_c, sqrt_c, keepdim=False) | _poincare_overflow_rows(r_c, sqrt_c, keepdim=False)
        bad_h = non_fin_h | over_h
        l_clean = torch.where(bad_h.unsqueeze(-1), torch.zeros_like(l_c), l_c)
        r_clean = torch.where(bad_h.unsqueeze(-1), torch.zeros_like(r_c), r_c)
        ml_h = safe_clamp_min(1.0 - _poincare_u2_clamped(l_clean, c_f, 1.0 - m_eps, keepdim=False), m_eps)
        mr_h = safe_clamp_min(1.0 - _poincare_u2_clamped(r_clean, c_f, 1.0 - m_eps, keepdim=False), m_eps)
        if (not unit_scale) and c_f < 1.0:
            out_clean = _raw_ball_distance(_safe_l2(l_clean, r_clean), ml_h, mr_h, c_f)
        else:
            out_clean = _unit_ball_distance(_scaled_euc_dist(l_clean, r_clean, sqrt_c), ml_h, mr_h, c_f, unit_scale=unit_scale)
        bad_val_h = torch.where(non_fin_h, torch.full_like(out_clean, torch.nan), torch.full_like(out_clean, torch.inf))
        out = _IsolateBadRows.apply(out_clean, bad_val_h, bad_h, non_fin_h, True, l_c, r_c)
        return _cast_back_lowp(out, orig_dtype)

    def _lookup(self, indices):
        w = self.coordinates()
        if indices.numel() == 0:
            # Avoid PyTorch 2.5 MPS embedding_dense_backward crash on empty index tensors while preserving autograd graph
            out = w.new_zeros((*indices.shape, w.shape[-1]))
            return out + (w[:1].sum() * 0.0) if (w.requires_grad and w.shape[0] > 0) else out
        has_radius = getattr(self, "has_radius_column", False)
        pad = None if has_radius else self.root_concept_index
        points = F.embedding(indices, w, padding_idx=pad,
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
            if _is_bool(root_concept_index) or _is_temporal(root_concept_index) or not isinstance(root_concept_index, (int, np.integer)):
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
            finfo = torch.finfo(w.dtype)
            lo_init = float(finfo.tiny) * 16.0
            hi_init = float(finfo.max) * 0.25
            scale = max(lo_init, min(hi_init, min(0.001, 0.005 / (math.sqrt(c) * math.sqrt(coord_dim)))))
            raw = _mul_by_pos_float_safe(torch.empty_like(w).uniform_(-1.0, 1.0), scale)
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
            finfo = torch.finfo(self.weight.dtype)
            lo_init = float(finfo.tiny) * 16.0
            hi_init = float(finfo.max) * 0.25
            scale = max(lo_init, min(hi_init, min(0.01, 0.01 / (math.sqrt(c) * math.sqrt(coord_dim)))))
            self.weight.uniform_(-1.0, 1.0)
            self.weight.copy_(_mul_by_pos_float_safe(self.weight, scale))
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
            finfo = torch.finfo(self.weight.dtype)
            lo_init = float(finfo.tiny) * 16.0
            hi_init = float(finfo.max) * 0.25
            self.weight.zero_()
            curved_scales = [
                math.sqrt(float(bc)) / math.sqrt(float(bw))
                for bg, bc, bw in zip(self.block_geoms, self.block_curvatures, self.block_weights)
                if bg in ("hyperbolic", "lorentz")
            ]
            if curved_scales:
                alpha_m = min(curved_scales)
            else:
                max_bw = max((float(bw) for bw in self.block_weights), default=1.0)
                alpha_m = (1.0 / math.sqrt(max_bw)) if max_bw > 0.0 else 1.0
            for (s, e), bg, bc, bw in zip(self.block_slices, self.block_geoms, self.block_curvatures, self.block_weights):
                blk = self.weight[:, s:e]
                width = max(1, e - s)
                if bg == "hyperbolic":
                    scale = max(lo_init, min(hi_init, 0.005 / (math.sqrt(bc) * math.sqrt(width))))
                    blk.uniform_(-1.0, 1.0)
                    blk.copy_(_mul_by_pos_float_safe(blk, scale))
                    blk.copy_(poincare_project(blk, bc, max_scaled=0.985))
                elif bg == "lorentz":
                    scale = max(lo_init, min(hi_init, 0.005 / (math.sqrt(bc) * math.sqrt(width))))
                    blk.uniform_(-1.0, 1.0)
                    blk.copy_(_mul_by_pos_float_safe(blk, scale))
                else:
                    log_sw = math.log(alpha_m) + 0.5 * math.log(float(bw))
                    log_init = math.log(0.005) - log_sw
                    init_sc = max(lo_init, min(hi_init, math.exp(max(-700.0, min(700.0, log_init)))))
                    blk.uniform_(-1.0, 1.0)
                    blk.copy_(_mul_by_pos_float_safe(blk, init_sc))
            if getattr(self, "has_radius_column", False):
                self.weight[:, -1].fill_(1.0)
            self._anchor(getattr(self, "root_concept_index", None))

    def coordinates(self):
        return self.weight


class EuclideanEmbedding(_EdgeDistances, torch.nn.Embedding):
    geometry = "euclidean"
    curvature = None

    def __init__(self, num_embeddings, embedding_dim, root_concept_index=None, distance_scale=1.0, *, has_radius_column=False, dtype=None):
        if _is_bool(distance_scale) or _is_complex(distance_scale) or _is_temporal(distance_scale) or distance_scale is None or getattr(distance_scale, "ndim", 0) != 0:
            raise ValueError("Euclidean distance scale must be finite and positive")
        try:
            ds_f = float(distance_scale)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Euclidean distance scale must be finite and positive") from error
        if not math.isfinite(ds_f) or ds_f <= 0:
            raise ValueError("Euclidean distance scale must be finite and positive")
        self.distance_scale = ds_f
        self.has_radius_column = bool(has_radius_column)
        super().__init__(num_embeddings, embedding_dim, dtype=torch.float32 if dtype is None else dtype)
        self._anchor(root_concept_index)

    def reset_parameters(self):
        with torch.no_grad():
            finfo = torch.finfo(self.weight.dtype)
            lo_init = float(finfo.tiny) * 16.0
            hi_init = float(finfo.max) * 0.25
            ds = float(getattr(self, "distance_scale", 1.0))
            init_sc = hi_init if ds <= 0.001 / hi_init else max(lo_init, min(hi_init, 0.001 / ds))
            self.weight.uniform_(-1.0, 1.0)
            self.weight.copy_(_mul_by_pos_float_safe(self.weight, init_sc))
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
            if eff_dtype == torch.float64:
                model.reset_parameters()
    else:
        raise ValueError(f"Unknown embedding geometry {geometry!r}")
    return model
