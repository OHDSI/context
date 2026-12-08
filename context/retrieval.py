import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist


def edge_index(edges, num_nodes):
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(edges) and (edges.min() < 0 or edges.max() >= num_nodes):
        raise ValueError("Edge index outside the coordinate table")
    result = csr_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(num_nodes, num_nodes))
    result.sort_indices()
    return result


def _unwrap_0d_scalar(value):
    for _ in range(8):
        if isinstance(value, np.ndarray) and value.ndim == 0:
            if value.dtype.kind in ("M", "m"):
                return value[()]
            value = value.item()
        else:
            break
    return value


def _is_bool_scalar(value) -> bool:
    if isinstance(value, (bool, np.bool_)) or str(getattr(value, "dtype", "")) in ("bool", "torch.bool"):
        return True
    u = _unwrap_0d_scalar(value)
    return isinstance(u, (bool, np.bool_)) or str(getattr(u, "dtype", "")) in ("bool", "torch.bool")


def _is_complex_scalar(value) -> bool:
    if isinstance(value, (complex, np.complexfloating)) or "complex" in str(getattr(value, "dtype", "")):
        return True
    u = _unwrap_0d_scalar(value)
    return isinstance(u, (complex, np.complexfloating)) or "complex" in str(getattr(u, "dtype", ""))


def _is_temporal_scalar(value) -> bool:
    if isinstance(value, (np.timedelta64, np.datetime64)):
        return True
    dt = getattr(value, "dtype", None)
    if getattr(dt, "kind", None) in ("m", "M"):
        return True
    u = _unwrap_0d_scalar(value)
    return isinstance(u, (np.timedelta64, np.datetime64)) or getattr(getattr(u, "dtype", None), "kind", None) in ("m", "M")


def _finite_real_scalar(value) -> float:
    if value is None or _is_bool_scalar(value) or _is_complex_scalar(value) or _is_temporal_scalar(value) or getattr(value, "ndim", 0) != 0:
        raise ValueError("Expected a finite real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Expected a finite real scalar") from error
    if not np.isfinite(out):
        raise ValueError("Expected a finite real scalar")
    return out


def query_rows(adjacency, limit, seed):
    if (
        _is_bool_scalar(limit) or _is_bool_scalar(seed)
        or _is_temporal_scalar(limit) or _is_temporal_scalar(seed)
        or not isinstance(limit, (int, np.integer)) or not isinstance(seed, (int, np.integer))
    ):
        raise ValueError("Query limit and seed must be non-bool integers")
    limit = int(limit)
    seed = int(seed)
    eligible = np.flatnonzero(np.diff(adjacency.indptr))
    if limit < 0:
        raise ValueError("Query limit must be nonnegative")
    if seed < 0:
        raise ValueError("Query seed must be nonnegative")
    if limit and limit < len(eligible):
        return np.sort(np.random.default_rng(seed).choice(eligible, limit, replace=False))
    return eligible


def _neighbors(adjacency, source):
    start, stop = adjacency.indptr[source:source + 2]
    return adjacency.indices[start:stop]


def _score_counts(scores, thresholds):
    if len(thresholds) == 1:
        return np.count_nonzero(scores < thresholds[0]), np.count_nonzero(scores <= thresholds[0])
    if len(thresholds) <= 12:
        less = np.fromiter((np.count_nonzero(scores < value) for value in thresholds), dtype=np.int64)
        through = np.fromiter((np.count_nonzero(scores <= value) for value in thresholds), dtype=np.int64)
        return less, through
    insertion_left = np.searchsorted(thresholds, scores, side="left")
    insertion_right = np.searchsorted(thresholds, scores, side="right")
    less = np.cumsum(np.bincount(insertion_right, minlength=len(thresholds) + 1))[:-1]
    through = np.cumsum(np.bincount(insertion_left, minlength=len(thresholds) + 1))[:-1]
    return less, through


from context.methods import normalize_geometry


def _lorentz_half_diff_np(su, ru_s, tl_s, sv, rv_s, tr_s):
    """Exact Sterbenz-cancellation-free 0.5 * (asinh(sqrt(c)*r_u) - asinh(sqrt(c)*r_v))."""
    hi_s = np.maximum(su, sv)
    lo_s = np.minimum(su, sv)
    near_scale = (lo_s > 0.0) & (0.5 * hi_s < lo_s)
    safe_sv = np.where(near_scale, sv, 1.0)
    r_s = np.where(near_scale, su / safe_sv, 1.0)
    delta_r = np.where(near_scale, ((su - sv) / safe_sv) * ru_s + (ru_s - rv_s), 0.0)
    ru_sc = r_s * ru_s
    tu_sc = r_s * tl_s
    den_near = np.maximum(ru_sc * tr_s + rv_s * tu_sc, 1e-300)
    hd_near = 0.5 * np.arcsinh(np.where(near_scale, (delta_r * (ru_sc + rv_s)) / den_near, 0.0))
    hd_far = 0.5 * ((np.log(su) - np.log(sv)) + (np.log(tl_s + ru_s) - np.log(tr_s + rv_s)))
    return np.where(near_scale, hd_near, hd_far)


def _lorentz_sinh_half_np(left, right, c, tl=None, tr=None):
    """3-regime hysteresis-safe, cancellation-free float64 s = sinh(sqrt(c)*d/2) >= 0."""
    n_l, n_r = len(left), len(right)
    if n_l == 0 or n_r == 0:
        return np.zeros((n_l, n_r), dtype=np.float64)
    sqrt_c = np.sqrt(c)
    log_half_c = 0.5 * np.log(c)
    nan_u = np.isnan(left).any(axis=1)
    nan_v = np.isnan(right).any(axis=1)
    inf_u = np.isinf(left).any(axis=1) & (~nan_u)
    inf_v = np.isinf(right).any(axis=1) & (~nan_v)
    bad_u = nan_u | inf_u
    bad_v = nan_v | inf_v
    has_bad = bool(np.any(bad_u) or np.any(bad_v))
    if np.any(bad_u):
        left = np.where(bad_u[:, None], 0.0, left)
    if np.any(bad_v):
        right = np.where(bad_v[:, None], 0.0, right)
    su_raw = np.max(np.abs(left), axis=1) if left.shape[1] else np.zeros(n_l, dtype=np.float64)
    sv_raw = np.max(np.abs(right), axis=1) if right.shape[1] else np.zeros(n_r, dtype=np.float64)
    zero_u = su_raw == 0.0
    zero_v = sv_raw == 0.0
    su = np.where(zero_u, 1.0, su_raw)
    sv = np.where(zero_v, 1.0, sv_raw)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        l_s = np.where(zero_u[:, None], 0.0, left / su[:, None])
        r_s = np.where(zero_v[:, None], 0.0, right / sv[:, None])
        u_s_sq = np.einsum("ij,ij->i", l_s, l_s)
        v_s_sq = np.einsum("ij,ij->i", r_s, r_s)
        ru_s = np.sqrt(np.where(zero_u, 1.0, u_s_sq))
        rv_s = np.sqrt(np.where(zero_v, 1.0, v_s_sq))
        log_su_c = np.log(su) + log_half_c
        log_sv_c = np.log(sv) + log_half_c
        log_ru_c = log_su_c + np.log(ru_s)
        log_rv_c = log_sv_c + np.log(rv_s)

        very_far_u = (~zero_u) & (log_ru_c > 0.0)
        very_far_v = (~zero_v) & (log_rv_c > 0.0)
        far_u = (~zero_u) & (log_ru_c > np.log(0.1))
        far_v = (~zero_v) & (log_rv_c > np.log(0.1))
        both_near = (~very_far_u)[:, None] & (~very_far_v)[None, :]
        use_polar = far_u[:, None] & far_v[None, :] & (~both_near)
        use_mixed = (~both_near) & (~use_polar)

        mid_u = (log_su_c >= -300.0) & (log_su_c <= 300.0)
        mid_v = (log_sv_c >= -300.0) & (log_sv_c <= 300.0)
        inv_su_c = np.where(mid_u, 1.0 / np.where(mid_u, su * sqrt_c, 1.0), np.exp(np.minimum(-log_su_c, 300.0)))
        inv_sv_c = np.where(mid_v, 1.0 / np.where(mid_v, sv * sqrt_c, 1.0), np.exp(np.minimum(-log_sv_c, 300.0)))
        tl_s = np.sqrt(inv_su_c * inv_su_c + u_s_sq)
        tr_s = np.sqrt(inv_sv_c * inv_sv_c + v_s_sq)

        s_polar = None
        if np.any(use_polar):
            half_diff = _lorentz_half_diff_np(
                su[:, None], ru_s[:, None], tl_s[:, None], sv[None, :], rv_s[None, :], tr_s[None, :]
            )
            s_rad = np.sinh(half_diff)
            u_hat = l_s / ru_s[:, None]
            v_hat = r_s / rv_s[:, None]
            ang_unit = _euclidean_cdist(u_hat, v_hat)
            s_ang = 0.5 * np.exp(0.5 * (log_ru_c[:, None] + log_rv_c[None, :])) * ang_unit
            s_polar = np.hypot(s_rad, s_ang)
            if (not has_bad) and np.all(use_polar):
                return s_polar

        s_cart = None
        if np.any(both_near):
            near_u = ~very_far_u
            near_v = ~very_far_v
            lc = np.where(near_u[:, None], left, 0.0)
            rc = np.where(near_v[:, None], right, 0.0)
            ru_n = np.where(near_u & (~zero_u), (su * sqrt_c) * ru_s, 0.0)
            rv_n = np.where(near_v & (~zero_v), (sv * sqrt_c) * rv_s, 0.0)
            tu_n = np.sqrt(1.0 + ru_n * ru_n)
            tv_n = np.sqrt(1.0 + rv_n * rv_n)
            d_euc = _euclidean_cdist(lc, rc)
            d_euc_n = d_euc * sqrt_c
            dt_n = ((ru_n[:, None] - rv_n[None, :]) * (ru_n[:, None] + rv_n[None, :])) / (tu_n[:, None] + tv_n[None, :])
            close_pairs = both_near & (d_euc_n > 0.0) & (d_euc_n < 1e-4 * np.maximum(ru_n[:, None], rv_n[None, :]))
            if np.any(close_pairs):
                ii, jj = np.nonzero(close_pairs)
                u_ij = lc[ii] * sqrt_c
                v_ij = rc[jj] * sqrt_c
                diff_ij = (lc[ii] - rc[jj]) * sqrt_c
                dt_n[ii, jj] = np.einsum("ij,ij->i", diff_ij, u_ij + v_ij) / (tu_n[ii] + tv_n[jj])
            nz_e = (d_euc_n > 0.0) & np.isfinite(d_euc_n)
            ratio = np.where(nz_e, np.clip(dt_n / np.where(nz_e, d_euc_n, 1.0), -1.0, 1.0), 0.0)
            s_cart = 0.5 * d_euc_n * np.sqrt(np.maximum(1.0 - ratio * ratio, 0.0))
            if (not has_bad) and np.all(both_near):
                return s_cart

        s_direct = None
        if np.any(use_mixed):
            small_u = ~far_u
            small_v = ~far_v
            u_sm = np.where(small_u[:, None], left, 0.0) * sqrt_c
            v_sm = np.where(small_v[:, None], right, 0.0) * sqrt_c
            t_un = np.where(small_u, np.sqrt(1.0 + np.einsum("ij,ij->i", u_sm, u_sm)), 0.0)
            t_vn = np.where(small_v, np.sqrt(1.0 + np.einsum("ij,ij->i", v_sm, v_sm)), 0.0)
            lf_s = np.where(very_far_u[:, None], l_s, 0.0)
            rf_s = np.where(very_far_v[:, None], r_s, 0.0)
            tlf_s = np.where(very_far_u, tl_s, 0.0)
            trf_s = np.where(very_far_v, tr_s, 0.0)
            log_sm_u = np.where(very_far_u[:, None], log_su_c[:, None], np.where(very_far_v[None, :], log_sv_c[None, :], 0.0))
            inv_sm_u = np.exp(np.minimum(-log_sm_u, 600.0))
            dot_mixed_s = np.einsum("ik,jk->ij", lf_s, v_sm) + np.einsum("ik,jk->ij", u_sm, rf_s)
            prod_t_mixed_s = (tlf_s[:, None] * t_vn[None, :]) + (t_un[:, None] * trf_s[None, :])
            half_dir_s = np.maximum(0.5 * (prod_t_mixed_s - dot_mixed_s - inv_sm_u), 0.0)
            s_direct = np.exp(0.5 * log_sm_u) * np.sqrt(half_dir_s)

        out = np.zeros((n_l, n_r), dtype=np.float64)
        if s_direct is not None:
            out = np.where(use_mixed, s_direct, out)
        if s_polar is not None:
            out = np.where(use_polar, s_polar, out)
        if s_cart is not None:
            out = np.where(both_near, s_cart, out)
        if has_bad:
            pair_bad = bad_u[:, None] | bad_v[None, :]
            pair_nan = nan_u[:, None] | nan_v[None, :] | (inf_u[:, None] & inf_v[None, :])
            out = np.where(pair_bad, np.where(pair_nan, np.nan, np.inf), out)
    return out


def _lorentz_dist_np(left, right, c):
    """Exact overflow-free, underflow-free, batch-independent float64 Lorentz geodesic distance d >= 0."""
    n_l, n_r = len(left), len(right)
    if n_l == 0 or n_r == 0:
        return np.zeros((n_l, n_r), dtype=np.float64)
    sqrt_c = math.sqrt(float(c))
    log_half_c = 0.5 * math.log(float(c))
    nan_u = np.isnan(left).any(axis=1)
    nan_v = np.isnan(right).any(axis=1)
    inf_u = np.isinf(left).any(axis=1) & (~nan_u)
    inf_v = np.isinf(right).any(axis=1) & (~nan_v)
    bad_u = nan_u | inf_u
    bad_v = nan_v | inf_v
    has_bad = bool(np.any(bad_u) or np.any(bad_v))
    if np.any(bad_u):
        left = np.where(bad_u[:, None], 0.0, left)
    if np.any(bad_v):
        right = np.where(bad_v[:, None], 0.0, right)
    su_raw = np.max(np.abs(left), axis=1) if left.shape[1] else np.zeros(n_l, dtype=np.float64)
    sv_raw = np.max(np.abs(right), axis=1) if right.shape[1] else np.zeros(n_r, dtype=np.float64)
    zero_u = su_raw == 0.0
    zero_v = sv_raw == 0.0
    su = np.where(zero_u, 1.0, su_raw)
    sv = np.where(zero_v, 1.0, sv_raw)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        l_s = np.where(zero_u[:, None], 0.0, left / su[:, None])
        r_s = np.where(zero_v[:, None], 0.0, right / sv[:, None])
        u_s_sq = np.einsum("ij,ij->i", l_s, l_s)
        v_s_sq = np.einsum("ij,ij->i", r_s, r_s)
        ru_s = np.sqrt(np.where(zero_u, 1.0, u_s_sq))
        rv_s = np.sqrt(np.where(zero_v, 1.0, v_s_sq))
        log_su_c = np.log(su) + log_half_c
        log_sv_c = np.log(sv) + log_half_c
        log_ru_c = log_su_c + np.log(ru_s)
        log_rv_c = log_sv_c + np.log(rv_s)

        very_far_u = (~zero_u) & (log_ru_c > 0.0)
        very_far_v = (~zero_v) & (log_rv_c > 0.0)
        far_u = (~zero_u) & (log_ru_c > math.log(0.1))
        far_v = (~zero_v) & (log_rv_c > math.log(0.1))
        both_near = (~very_far_u)[:, None] & (~very_far_v)[None, :]
        use_polar = far_u[:, None] & far_v[None, :] & (~both_near)
        use_mixed = (~both_near) & (~use_polar)

        mid_u = (log_su_c >= -300.0) & (log_su_c <= 300.0)
        mid_v = (log_sv_c >= -300.0) & (log_sv_c <= 300.0)
        inv_su_c = np.where(mid_u, 1.0 / np.where(mid_u, su * sqrt_c, 1.0), np.exp(np.minimum(-log_su_c, 300.0)))
        inv_sv_c = np.where(mid_v, 1.0 / np.where(mid_v, sv * sqrt_c, 1.0), np.exp(np.minimum(-log_sv_c, 300.0)))
        tl_s = np.sqrt(inv_su_c * inv_su_c + u_s_sq)
        tr_s = np.sqrt(inv_sv_c * inv_sv_c + v_s_sq)

        d_polar = None
        if np.any(use_polar):
            half_diff = _lorentz_half_diff_np(
                su[:, None], ru_s[:, None], tl_s[:, None], sv[None, :], rv_s[None, :], tr_s[None, :]
            )
            u_hat = l_s / ru_s[:, None]
            v_hat = r_s / rv_s[:, None]
            ang_unit = _euclidean_cdist(u_hat, v_hat)
            ang_nz = (ang_unit > 0.0) & np.isfinite(ang_unit)
            log_s_ang = np.where(
                ang_nz,
                math.log(0.5) + 0.5 * (log_ru_c[:, None] + log_rv_c[None, :]) + np.log(np.where(ang_nz, ang_unit, 1.0)),
                -np.inf,
            )
            a_hd = np.abs(half_diff)
            b_ang = log_s_ang + math.log(2.0)
            is_big = (a_hd > 30.0) | (ang_nz & (log_s_ang > 30.0))
            s_rad_sm = np.sinh(np.where(is_big, 0.0, half_diff))
            s_ang_sm = np.where((~is_big) & ang_nz, np.exp(np.where((~is_big) & ang_nz, log_s_ang, -1000.0)), 0.0)
            asinh_sm = np.arcsinh(np.hypot(s_rad_sm, s_ang_sm))
            asinh_big = np.where(ang_nz, 0.5 * np.logaddexp(2.0 * a_hd, 2.0 * b_ang), a_hd)
            asinh_p = np.where(is_big, asinh_big, asinh_sm)
            d_polar = _scale_np_by_log(2.0 * asinh_p, -log_half_c)
            if (not has_bad) and np.all(use_polar):
                return d_polar

        d_cart = None
        if np.any(both_near):
            near_u = ~very_far_u
            near_v = ~very_far_v
            lc = np.where(near_u[:, None], left, 0.0)
            rc = np.where(near_v[:, None], right, 0.0)
            ru_n = np.where(near_u & (~zero_u), (su * sqrt_c) * ru_s, 0.0)
            rv_n = np.where(near_v & (~zero_v), (sv * sqrt_c) * rv_s, 0.0)
            tu_n = np.sqrt(1.0 + ru_n * ru_n)
            tv_n = np.sqrt(1.0 + rv_n * rv_n)
            d_euc = _euclidean_cdist(lc, rc)
            d_euc_n = d_euc * sqrt_c
            dt_n = ((ru_n[:, None] - rv_n[None, :]) * (ru_n[:, None] + rv_n[None, :])) / (tu_n[:, None] + tv_n[None, :])
            close_pairs = both_near & (d_euc_n > 0.0) & (d_euc_n < 1e-4 * np.maximum(ru_n[:, None], rv_n[None, :]))
            if np.any(close_pairs):
                ii, jj = np.nonzero(close_pairs)
                u_ij = lc[ii] * sqrt_c
                v_ij = rc[jj] * sqrt_c
                diff_ij = (lc[ii] - rc[jj]) * sqrt_c
                dt_n[ii, jj] = np.einsum("ij,ij->i", diff_ij, u_ij + v_ij) / (tu_n[ii] + tv_n[jj])
            nz_e = (d_euc_n > 0.0) & np.isfinite(d_euc_n)
            ratio = np.where(nz_e, np.clip(dt_n / np.where(nz_e, d_euc_n, 1.0), -1.0, 1.0), 0.0)
            d_cart_raw = d_euc * np.sqrt(np.maximum(1.0 - ratio * ratio, 0.0))
            s_cart = 0.5 * d_cart_raw * sqrt_c
            # Exact flat-limit continuity: (2/sqrt_c)*arcsinh(0.5*sqrt_c*d_cart_raw) == d_cart_raw to 53 bits for s_cart < 1e-8
            d_cart = np.where(s_cart < 1e-8, d_cart_raw, _scale_np_by_log(2.0 * np.arcsinh(np.where(s_cart < 1e-8, 0.0, s_cart)), -log_half_c))
            if (not has_bad) and np.all(both_near):
                return d_cart

        d_direct = None
        if np.any(use_mixed):
            small_u = ~far_u
            small_v = ~far_v
            u_sm = np.where(small_u[:, None], left, 0.0) * sqrt_c
            v_sm = np.where(small_v[:, None], right, 0.0) * sqrt_c
            t_un = np.where(small_u, np.sqrt(1.0 + np.einsum("ij,ij->i", u_sm, u_sm)), 0.0)
            t_vn = np.where(small_v, np.sqrt(1.0 + np.einsum("ij,ij->i", v_sm, v_sm)), 0.0)
            lf_s = np.where(very_far_u[:, None], l_s, 0.0)
            rf_s = np.where(very_far_v[:, None], r_s, 0.0)
            tlf_s = np.where(very_far_u, tl_s, 0.0)
            trf_s = np.where(very_far_v, tr_s, 0.0)
            log_sm_u = np.where(very_far_u[:, None], log_su_c[:, None], np.where(very_far_v[None, :], log_sv_c[None, :], 0.0))
            inv_sm_u = np.exp(np.minimum(-log_sm_u, 600.0))
            dot_mixed_s = np.einsum("ik,jk->ij", lf_s, v_sm) + np.einsum("ik,jk->ij", u_sm, rf_s)
            prod_t_mixed_s = (tlf_s[:, None] * t_vn[None, :]) + (t_un[:, None] * trf_s[None, :])
            half_dir_s = np.maximum(0.5 * (prod_t_mixed_s - dot_mixed_s - inv_sm_u), 0.0)
            pos_d = half_dir_s > 0.0
            log_s_dir = np.where(pos_d, 0.5 * log_sm_u + 0.5 * np.log(np.where(pos_d, half_dir_s, 1.0)), -np.inf)
            is_big_m = pos_d & (log_s_dir > 30.0)
            asinh_dir = np.where(
                is_big_m,
                log_s_dir + math.log(2.0),
                np.arcsinh(np.where(is_big_m, 0.0, np.exp(np.where(is_big_m, 0.0, 0.5 * log_sm_u)) * np.sqrt(half_dir_s))),
            )
            d_direct = _scale_np_by_log(2.0 * asinh_dir, -log_half_c)

        out = np.zeros((n_l, n_r), dtype=np.float64)
        if d_direct is not None:
            out = np.where(use_mixed, d_direct, out)
        if d_polar is not None:
            out = np.where(use_polar, d_polar, out)
        if d_cart is not None:
            out = np.where(both_near, d_cart, out)
        if has_bad:
            pair_bad = bad_u[:, None] | bad_v[None, :]
            pair_nan = nan_u[:, None] | nan_v[None, :] | (inf_u[:, None] & inf_v[None, :])
            out = np.where(pair_bad, np.where(pair_nan, np.nan, np.inf), out)
    return out


def _poincare_dist_np(left, right, c):
    """Exact overflow-free, underflow-free, batch-independent float64 Poincaré geodesic distance d >= 0."""
    n_l, n_r = len(left), len(right)
    if n_l == 0 or n_r == 0:
        return np.zeros((n_l, n_r), dtype=np.float64)
    sc = math.sqrt(float(c))
    log_sc = 0.5 * math.log(float(c))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        lu, ru = left * sc, right * sc
        tiny_m = float(np.finfo(np.float64).tiny)
        ml = np.maximum(1.0 - np.einsum("ij,ij->i", lu, lu), tiny_m)
        mr = np.maximum(1.0 - np.einsum("ij,ij->i", ru, ru), tiny_m)
        denom = np.sqrt(ml)[:, None] * np.sqrt(mr)[None, :]
        d_euc = _euclidean_cdist(left, right)
        nz = (d_euc > 0.0) & np.isfinite(d_euc)
        log_s = np.where(nz, log_sc + np.log(np.where(nz, d_euc, 1.0)) - np.log(denom), -np.inf)
        is_big = nz & (log_s > 30.0)
        s_val = np.where(is_big, 0.0, _scale_np_by_log(d_euc, log_sc) / denom)
        is_tiny = (~is_big) & (s_val < 1e-8)
        d_big = _scale_np_by_log(2.0 * (log_s + math.log(2.0)), -log_sc)
        d_tiny = 2.0 * (d_euc / denom)
        d_mid = _scale_np_by_log(2.0 * np.arcsinh(np.where(is_big | is_tiny, 0.0, s_val)), -log_sc)
        return np.where(is_big, d_big, np.where(is_tiny, d_tiny, d_mid))


def _lorentz_delta_np(left, right, c, tl=None, tr=None):
    """Exact 3-regime float64 delta = 2 * sinh^2(sqrt(c)*d/2) >= 0."""
    s = _lorentz_sinh_half_np(left, right, c, tl, tr)
    return 2.0 * (s * s)


def _scaled_pair_euclidean(a, b):
    """Per-pair overflow- and underflow-free Euclidean distance matrix between a (M, D) and b (N, D)."""
    m, d = a.shape
    n = b.shape[0]
    if m == 0 or n == 0 or d == 0:
        return np.zeros((m, n), dtype=np.float64)
    chunk = max(1, 2_000_000 // max(1, n * d))
    out = np.empty((m, n), dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, m, chunk):
            stop = min(start + chunk, m)
            diff = a[start:stop, None, :] - b[None, :, :]
            sc = np.max(np.abs(diff), axis=-1)
            bad = ~np.isfinite(diff).all(axis=-1)
            nz = (sc > 0.0) & (~bad)
            safe_sc = np.where(nz, sc, 1.0)
            diff_s = np.where(nz[:, :, None], diff / safe_sc[:, :, None], 0.0)
            blk = np.where(nz, safe_sc * np.sqrt(np.einsum("ijk,ijk->ij", diff_s, diff_s)), 0.0)
            if np.any(bad):
                blk = np.where(bad, np.sum(np.abs(diff), axis=-1), blk)
            out[start:stop] = blk
    return out


def _scaled_indexed_euclidean(a, b, ii, jj):
    """Exact overflow/underflow-free Euclidean distance for selected pair indices (ii, jj)."""
    out = np.empty(len(ii), dtype=np.float64)
    d = a.shape[1]
    chunk = max(1, 2_000_000 // max(1, d))
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for start in range(0, len(ii), chunk):
            stop = min(start + chunk, len(ii))
            diff = a[ii[start:stop]] - b[jj[start:stop]]
            sc = np.max(np.abs(diff), axis=1)
            bad = ~np.isfinite(diff).all(axis=1)
            nz = (sc > 0.0) & (~bad)
            safe_sc = np.where(nz, sc, 1.0)
            diff_s = np.where(nz[:, None], diff / safe_sc[:, None], 0.0)
            blk = np.where(nz, safe_sc * np.sqrt(np.einsum("ij,ij->i", diff_s, diff_s)), 0.0)
            if np.any(bad):
                blk = np.where(bad, np.sum(np.abs(diff), axis=1), blk)
            out[start:stop] = blk
    return out


def _refine_small_cdist(a, b, dist):
    """Recompute pairs with dist < 1e-140 via scaled L2 so normal+tiny coordinate diffs never underflow to 0."""
    under = (dist >= 0.0) & (dist < 1e-140)
    if np.any(under):
        ii, jj = np.nonzero(under)
        dist[ii, jj] = _scaled_indexed_euclidean(a, b, ii, jj)
    return dist


def _euclidean_cdist(left, right):
    if left.shape[0] == 0 or right.shape[0] == 0 or left.shape[1] == 0:
        return np.zeros((left.shape[0], right.shape[0]), dtype=np.float64)
    l_max = np.max(np.abs(left), axis=1)
    r_max = np.max(np.abs(right), axis=1)
    l_ext = (~np.isfinite(l_max)) | (l_max > 1e140) | ((l_max > 0.0) & (l_max < 1e-140))
    r_ext = (~np.isfinite(r_max)) | (r_max > 1e140) | ((r_max > 0.0) & (r_max < 1e-140))
    if not np.any(l_ext) and not np.any(r_ext):
        return _refine_small_cdist(left, right, cdist(left, right, metric="euclidean"))
    out = np.empty((left.shape[0], right.shape[0]), dtype=np.float64)
    l_norm_idx = np.flatnonzero(~l_ext)
    r_norm_idx = np.flatnonzero(~r_ext)
    l_ext_idx = np.flatnonzero(l_ext)
    r_ext_idx = np.flatnonzero(r_ext)
    if len(l_norm_idx) and len(r_norm_idx):
        sub_l, sub_r = left[l_norm_idx], right[r_norm_idx]
        out[np.ix_(l_norm_idx, r_norm_idx)] = _refine_small_cdist(sub_l, sub_r, cdist(sub_l, sub_r, metric="euclidean"))
    if len(l_ext_idx):
        out[l_ext_idx, :] = _scaled_pair_euclidean(left[l_ext_idx], right)
    if len(r_ext_idx) and len(l_norm_idx):
        out[np.ix_(l_norm_idx, r_ext_idx)] = _scaled_pair_euclidean(left[l_norm_idx], right[r_ext_idx])
    return out


def _scale_np_by_log(arr, log_scale: float):
    """Multiply float64 ndarray by exp(log_scale) without exp overflow/underflow or clamping distortion."""
    if log_scale == 0.0:
        return arr
    if -700.0 <= log_scale <= 700.0:
        return arr * math.exp(log_scale)
    steps = max(2, int(math.ceil(abs(log_scale) / 350.0)))
    step_s = math.exp(log_scale / steps)
    out = arr
    for _ in range(steps):
        out = out * step_s
    return out


def _block_scores(left, right, geometry, curvature, left_meta, right_meta, block_spec=None, *, block_log_sw=None, block_prescale_euc=None):
    if geometry == "euclidean":
        return _euclidean_cdist(left, right)
    if geometry == "hyperbolic":
        c_f = float(curvature)
        if c_f < 1e-100 or c_f > 1e100:
            return _poincare_dist_np(left, right, c_f)
        scores = _euclidean_cdist(left, right)
        return scores / np.sqrt(right_meta)[None, :]
    if geometry == "lorentz":
        return _lorentz_dist_np(left, right, float(curvature))
    if geometry == "product":
        slices, geoms, curvs, weights = block_spec
        if block_log_sw is None:
            log_max_w = max(math.log(float(bw)) for bw in weights)
            log_sw_list = [0.5 * (math.log(float(bw)) - log_max_w) for bw in weights]
        else:
            log_sw_list = block_log_sw
        prescale_list = block_prescale_euc if block_prescale_euc is not None else (None,) * len(slices)
        terms = []
        for (s, e), bg, bc, log_sw, pre_euc in zip(slices, geoms, curvs, log_sw_list, prescale_list):
            bg_n = normalize_geometry(bg)
            lb, rb = left[:, s:e], right[:, s:e]
            if bg_n == "euclidean":
                if log_sw == 0.0:
                    terms.append(_euclidean_cdist(lb, rb))
                else:
                    if pre_euc is None:
                        hi_e = max(
                            float(np.abs(lb).max()) if lb.size else 0.0,
                            float(np.abs(rb).max()) if rb.size else 0.0,
                        )
                        do_pre = log_sw < -700.0 or (hi_e > 1e140 and log_sw < 0.0)
                    else:
                        do_pre = bool(pre_euc)
                    if do_pre:
                        terms.append(_euclidean_cdist(_scale_np_by_log(lb, log_sw), _scale_np_by_log(rb, log_sw)))
                    else:
                        terms.append(_scale_np_by_log(_euclidean_cdist(lb, rb), log_sw))
                continue
            elif bg_n == "hyperbolic":
                dk = _poincare_dist_np(lb, rb, float(bc))
            else:  # lorentz
                dk = _lorentz_dist_np(lb, rb, float(bc))
            terms.append(_scale_np_by_log(dk, log_sw))
        if len(terms) == 1:
            return terms[0]
        any_nan = np.zeros_like(terms[0], dtype=bool)
        any_inf = np.zeros_like(terms[0], dtype=bool)
        for t in terms:
            any_nan |= np.isnan(t)
            any_inf |= np.isinf(t)
        m = np.maximum.reduce([np.where(np.isfinite(t), t, 0.0) for t in terms])
        nz = (m > 0.0) & (~any_nan) & (~any_inf)
        safe_m = np.where(nz, m, 1.0)
        sq_s = np.zeros_like(m)
        for t in terms:
            r = np.where(nz, np.where(np.isfinite(t), t, 0.0) / safe_m, 0.0)
            sq_s += r * r
        out = np.where(nz, safe_m * np.sqrt(sq_s), 0.0)
        out = np.where(any_inf, np.inf, out)
        out = np.where(any_nan, np.nan, out)
        return out
    raise ValueError(f"Unknown geometry {geometry!r}")


def rank_neighbors(points, targets, queries, curvature=None, known=None, batch_size=32, candidate_block=32768,
                   *, geometry=None, block_spec=None):
    points = np.asarray(points, dtype=np.float64, order="C")
    queries = np.asarray(queries, dtype=np.int64)
    if points.ndim != 2 or not np.isfinite(points).all():
        raise ValueError("Expected a finite matrix of coordinates")
    if not len(queries) or queries.min() < 0 or queries.max() >= len(points):
        raise ValueError("Eligible query rows are required")
    if (
        _is_bool_scalar(batch_size) or _is_bool_scalar(candidate_block)
        or _is_temporal_scalar(batch_size) or _is_temporal_scalar(candidate_block)
        or not isinstance(batch_size, (int, np.integer)) or not isinstance(candidate_block, (int, np.integer))
        or int(batch_size) < 1 or int(candidate_block) < 1
    ):
        raise ValueError("Ranking block sizes must be positive")
    batch_size = int(batch_size)
    candidate_block = int(candidate_block)
    if geometry is None:
        geometry = "hyperbolic" if curvature is not None else "euclidean"
    else:
        geometry = normalize_geometry(geometry)
    aux = None
    if geometry == "hyperbolic":
        try:
            curvature = _finite_real_scalar(curvature)
        except ValueError as error:
            raise ValueError("Curvature must be finite and positive") from error
        if curvature <= 0:
            raise ValueError("Curvature must be finite and positive")
        sc_p = np.sqrt(curvature)
        with np.errstate(over="ignore", invalid="ignore"):
            pu = points * sc_p
            aux = 1.0 - np.einsum("ij,ij->i", pu, pu)
        if not np.isfinite(aux).all() or (aux <= 0).any():
            raise ValueError("Coordinates lie outside the open Poincaré ball")
    elif geometry == "lorentz":
        try:
            curvature = _finite_real_scalar(curvature)
        except ValueError as error:
            raise ValueError("Curvature must be finite and positive") from error
        if curvature <= 0:
            raise ValueError("Curvature must be finite and positive")
        inv_sc = 1.0 / math.sqrt(float(curvature))
        p_max = np.max(np.abs(points), axis=1) if points.shape[1] else np.zeros(len(points), dtype=np.float64)
        s_ref = np.maximum(p_max, inv_sc)
        nz_s = s_ref > 0.0
        safe_s = np.where(nz_s, s_ref, 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            p_s = np.where(nz_s[:, None], points / safe_s[:, None], 0.0)
            aux = safe_s * np.sqrt((inv_sc / safe_s) ** 2 + np.einsum("ij,ij->i", p_s, p_s))
        if not np.isfinite(aux).all():
            raise ValueError("Lorentz coordinates overflow finite float64 hyperboloid time coordinate")
    elif geometry == "product":
        if block_spec is None or not isinstance(block_spec, (list, tuple)) or len(block_spec) != 4:
            raise ValueError("Product geometry retrieval requires block_spec=(slices, geoms, curvs, weights)")
        slices, geoms, curvs, weights = block_spec
        if (
            not isinstance(slices, (list, tuple)) or not isinstance(geoms, (list, tuple))
            or not isinstance(curvs, (list, tuple)) or not isinstance(weights, (list, tuple))
            or not slices or not (len(slices) == len(geoms) == len(curvs) == len(weights))
        ):
            raise ValueError("Product block_spec entries (slices, geoms, curvs, weights) must be non-empty and of equal length")
        norm_slices = []
        norm_curvs = []
        norm_weights = []
        for sl, bg, bc, bw in zip(slices, geoms, curvs, weights):
            if not isinstance(sl, (list, tuple)) or len(sl) != 2:
                raise ValueError(f"Invalid product block slice {sl!r}")
            s, e = sl
            if (
                _is_bool_scalar(s) or _is_bool_scalar(e)
                or _is_temporal_scalar(s) or _is_temporal_scalar(e)
                or not (isinstance(s, (int, np.integer)) and isinstance(e, (int, np.integer)) and 0 <= int(s) < int(e) <= points.shape[1])
            ):
                raise ValueError(f"Product block slice {(s, e)!r} is out of bounds for width {points.shape[1]}")
            norm_slices.append((int(s), int(e)))
            try:
                bw_f = _finite_real_scalar(bw)
            except ValueError as error:
                raise ValueError("Product block weights must be finite and positive") from error
            if bw_f <= 0:
                raise ValueError("Product block weights must be finite and positive")
            norm_weights.append(bw_f)
            if not isinstance(bg, str):
                raise ValueError(f"Unsupported product block geometry {bg!r}")
            bg_n = normalize_geometry(bg)
            if bg_n not in ("euclidean", "hyperbolic", "lorentz"):
                raise ValueError(f"Unsupported product block geometry {bg!r}")
            if bg_n == "euclidean":
                try:
                    bc_f = _finite_real_scalar(bc)
                except ValueError as error:
                    raise ValueError(f"Euclidean product block curvature must be 0.0, got {bc!r}") from error
                if bc_f != 0.0:
                    raise ValueError(f"Euclidean product block curvature must be 0.0, got {bc!r}")
                norm_curvs.append(0.0)
            elif bg_n == "hyperbolic":
                try:
                    bc_f = _finite_real_scalar(bc)
                except ValueError as error:
                    raise ValueError("Poincaré product block curvature must be finite and positive") from error
                if bc_f <= 0:
                    raise ValueError("Poincaré product block curvature must be finite and positive")
                norm_curvs.append(bc_f)
                blk = points[:, int(s):int(e)]
                sc_b = np.sqrt(bc_f)
                with np.errstate(over="ignore", invalid="ignore"):
                    bu = blk * sc_b
                    m_blk = 1.0 - np.einsum("ij,ij->i", bu, bu)
                if not np.isfinite(m_blk).all() or (m_blk <= 0).any():
                    raise ValueError("Poincaré product block coordinates lie outside the open Poincaré ball")
            elif bg_n == "lorentz":
                try:
                    bc_f = _finite_real_scalar(bc)
                except ValueError as error:
                    raise ValueError("Lorentz product block curvature must be finite and positive") from error
                if bc_f <= 0:
                    raise ValueError("Lorentz product block curvature must be finite and positive")
                norm_curvs.append(bc_f)
                blk = points[:, int(s):int(e)]
                inv_sc_b = 1.0 / math.sqrt(bc_f)
                b_max = np.max(np.abs(blk), axis=1) if blk.shape[1] else np.zeros(len(blk), dtype=np.float64)
                sb_ref = np.maximum(b_max, inv_sc_b)
                nz_sb = sb_ref > 0.0
                safe_sb = np.where(nz_sb, sb_ref, 1.0)
                with np.errstate(over="ignore", invalid="ignore"):
                    b_s = np.where(nz_sb[:, None], blk / safe_sb[:, None], 0.0)
                    t_blk = safe_sb * np.sqrt((inv_sc_b / safe_sb) ** 2 + np.einsum("ij,ij->i", b_s, b_s))
                if not np.isfinite(t_blk).all():
                    raise ValueError("Lorentz product block coordinates overflow finite float64 hyperboloid time coordinate")
        sorted_sl = sorted(norm_slices)
        for (_, pe), (cs, _) in zip(sorted_sl, sorted_sl[1:]):
            if pe > cs:
                raise ValueError(f"Product block_slices must not overlap: {norm_slices!r}")
        block_spec = (tuple(norm_slices), tuple(geoms), tuple(norm_curvs), tuple(norm_weights))
        log_max_w = max(math.log(w) for w in norm_weights)
        log_scale = -0.5 * log_max_w
        max_log_euc = -math.inf
        for (s, e), bg, bw in zip(norm_slices, geoms, norm_weights):
            if normalize_geometry(bg) == "euclidean":
                blk = points[:, s:e]
                hi_b = float(np.abs(blk).max()) if blk.size else 0.0
                if hi_b > 0.0:
                    max_log_euc = max(max_log_euc, 0.5 * math.log(bw) + log_scale + math.log(hi_b) + 0.5 * math.log(max(1, e - s)))
        if max_log_euc > math.log(1e300):
            log_scale -= (max_log_euc - math.log(1e290))
        product_log_sw = tuple(0.5 * math.log(w) + log_scale for w in norm_weights)
        product_prescale_euc = tuple(
            (log_sw < -700.0) or (log_sw < 0.0 and points[:, s:e].size > 0 and float(np.abs(points[:, s:e]).max()) > 1e140)
            if normalize_geometry(bg) == "euclidean"
            else False
            for (s, e), bg, log_sw in zip(norm_slices, geoms, product_log_sw)
        )
    elif geometry != "euclidean":
        raise ValueError(f"Unsupported embedding geometry {geometry!r}")
    else:
        product_log_sw = None
        product_prescale_euc = None
    if geometry != "product":
        product_log_sw = None
        product_prescale_euc = None
    edge_rank_sum = macro_rank_sum = ap_sum = 0.0
    positives_count = 0
    for first in range(0, len(queries), batch_size):
        sources = queries[first:first + batch_size]
        groups = []
        for source in sources:
            relevant = _neighbors(targets, source)
            if not len(relevant) or np.any(relevant == source):
                raise ValueError("Each query requires non-self positive targets")
            excluded = np.array([source]) if known is None else np.union1d(
                np.setdiff1d(_neighbors(known, source), relevant, assume_unique=True), [source])
            l_meta = aux[source:source + 1] if aux is not None else None
            r_meta = aux[relevant] if aux is not None else None
            scores = _block_scores(points[source:source + 1], points[relevant], geometry, curvature, l_meta, r_meta, block_spec, block_log_sw=product_log_sw, block_prescale_euc=product_prescale_euc)[0]
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite retrieval distances")
            thresholds, counts = np.unique(scores, return_counts=True)
            groups.append((thresholds, counts, excluded, np.zeros_like(counts), np.zeros_like(counts)))
        for start in range(0, len(points), candidate_block):
            stop = min(start + candidate_block, len(points))
            l_meta = aux[sources] if aux is not None else None
            r_meta = aux[start:stop] if aux is not None else None
            scores = _block_scores(points[sources], points[start:stop], geometry, curvature, l_meta, r_meta, block_spec, block_log_sw=product_log_sw, block_prescale_euc=product_prescale_euc)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite retrieval distances")
            for row, (thresholds, _, excluded, less, through) in zip(scores, groups):
                left, right = excluded.searchsorted([start, stop])
                row[excluded[left:right] - start] = np.inf
                below, at_or_below = _score_counts(row, thresholds)
                less += below
                through += at_or_below
        for _, counts, _, less, through in groups:
            positive_through = np.cumsum(counts)
            positives = positive_through[-1]
            midpoint = (less + through + 1) / 2
            filtered_rank = 1 + (less + through - 2 * positive_through + counts) / 2
            edge_rank_sum += counts @ filtered_rank
            macro_rank_sum += (counts @ midpoint) / positives
            ap_sum += (counts @ (positive_through / through)) / positives
            positives_count += positives
    return {"mean_rank": float(edge_rank_sum / positives_count), "macro_average_precision": float(ap_sum / len(queries)),
            "macro_mean_positive_midrank": float(macro_rank_sum / len(queries)), "queries": len(queries),
            "eligible_queries": int(np.count_nonzero(np.diff(targets.indptr))), "candidates": len(points),
            "positive_edges_evaluated": int(positives_count)}


def evaluate(points, geometry, targets, known, queries, curvature=1.0, distance_scale=1.0, *, block_spec=None):
    g = normalize_geometry(geometry)
    try:
        ds = _finite_real_scalar(distance_scale)
    except ValueError as error:
        raise ValueError("Expected a supported geometry and a positive distance scale") from error
    if g not in ("euclidean", "hyperbolic", "lorentz", "product") or ds <= 0:
        raise ValueError("Expected a supported geometry and a positive distance scale")
    curv = curvature if g in ("hyperbolic", "lorentz") else None
    return rank_neighbors(points, edge_index(targets, len(points)), queries,
                          curv, edge_index(known, len(points)), geometry=g, block_spec=block_spec)
