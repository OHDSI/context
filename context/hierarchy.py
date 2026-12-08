from decimal import Decimal
from fractions import Fraction
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components


def _parse_int_id(value, *, lo: int, hi: int) -> int:
    for _ in range(8):
        if getattr(value, "ndim", 0) != 0:
            raise ValueError(f"Expected a scalar integer concept ID, got {value!r}")
        dtype_name = str(getattr(value, "dtype", "")).lower()
        if "bool" in dtype_name or "complex" in dtype_name or "datetime" in dtype_name or "timedelta" in dtype_name:
            raise ValueError(f"Expected an integer concept ID, got {value!r}")
        if isinstance(value, np.ndarray):
            value = value[()] if value.dtype.kind in ("M", "m") else value.item()
        elif hasattr(value, "item") and dtype_name.startswith("torch."):
            value = value.item()
        else:
            break
    if isinstance(value, np.ndarray) or getattr(value, "ndim", 0) != 0 or str(getattr(value, "dtype", "")).lower().startswith("torch."):
        raise ValueError(f"Expected a scalar integer concept ID, got {value!r}")
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, np.datetime64, np.timedelta64)):
        raise ValueError(f"Expected an integer concept ID, got {value!r}")
    try:
        number = int(value)
        if not isinstance(value, str) and number != value:
            raise ValueError(f"Expected an integer concept ID, got {value!r}")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Expected an integer concept ID, got {value!r}") from error
    if not (lo <= number <= hi):
        raise ValueError(f"Concept ID outside 64-bit integer range: {value!r}")
    return number


def integer_id(value):
    return _parse_int_id(value, lo=-(1 << 63), hi=(1 << 63) - 1)


def _ancestor_rows(adjacency, seeds):
    parents = adjacency.T.tocsr()
    node_count = parents.shape[0]
    indices = np.concatenate((parents.indices, seeds.astype(parents.indices.dtype)))
    offsets = np.append(parents.indptr, len(indices)).astype(parents.indptr.dtype)
    searchable = csr_matrix((np.ones(len(indices), dtype=bool), indices, offsets),
                            shape=(node_count + 1, node_count + 1))
    return breadth_first_order(searchable, node_count, return_predecessors=False)[1:]


_TEMPORAL_AS = {
    "as": 1,
    "fs": 10**3,
    "ps": 10**6,
    "ns": 10**9,
    "us": 10**12,
    "ms": 10**15,
    "s": 10**18,
    "m": 60 * 10**18,
    "h": 3600 * 10**18,
    "D": 86400 * 10**18,
    "W": 7 * 86400 * 10**18,
}


def _days_from_civil(year: int, month: int, day: int = 1) -> int:
    """Exact proleptic Gregorian days since 1970-01-01 using arbitrary-precision Python ints."""
    y = year - (1 if month <= 2 else 0)
    era = y // 400
    yoe = y - era * 400
    m = month + (9 if month <= 2 else -3)
    doy = (153 * m + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _temporal_i64(arr):
    a = np.asarray(arr)
    bo = a.dtype.byteorder
    if bo in (">", "<"):
        return a.view(np.dtype(f"{bo}i8")).astype(np.int64, copy=False)
    return a.view(np.int64)


def _is_uint64_dtype(dt) -> bool:
    return dt.kind == "u" and dt.itemsize == 8


def _is_plain_num(v) -> bool:
    return isinstance(v, _NUM_TYPES) and not isinstance(v, (bool, np.bool_, np.timedelta64, np.datetime64))


def _temporal_exact_key(val):
    """Return an overflow-free canonical exact key for a non-NaT np.datetime64 or np.timedelta64 scalar."""
    arr = np.asarray(val)
    kind = arr.dtype.kind
    if kind not in ("M", "m") or np.isnat(arr):
        return None
    unit, count = np.datetime_data(arr.dtype)
    if unit == "generic":
        return None
    raw_i = int(_temporal_i64(arr))
    if kind == "M":
        if unit in _TEMPORAL_AS:
            return ("M", raw_i * count * _TEMPORAL_AS[unit])
        if unit == "Y":
            return ("M", _days_from_civil(1970 + raw_i * count, 1, 1) * 86400 * 10**18)
        if unit == "M":
            tot_m = raw_i * count
            return ("M", _days_from_civil(1970 + tot_m // 12, (tot_m % 12) + 1, 1) * 86400 * 10**18)
        return None
    if unit in _TEMPORAL_AS:
        return ("m_lin", raw_i * count * _TEMPORAL_AS[unit])
    if unit == "Y":
        return ("m_cal", raw_i * count * 12)
    if unit == "M":
        return ("m_cal", raw_i * count)
    return None


def _temporal_obj_key(val):
    """Canonical exact key for object-stored np.datetime64/np.timedelta64 including generic timedelta64."""
    key = _temporal_exact_key(val)
    if key is not None:
        return key
    arr = np.asarray(val)
    if arr.dtype.kind not in ("M", "m") or np.isnat(arr):
        return None
    unit, _ = np.datetime_data(arr.dtype)
    if unit == "generic":
        return (f"{arr.dtype.kind}_gen", int(_temporal_i64(arr)))
    return None


def _iter_elements(arr):
    if arr.dtype.kind in ("M", "m"):
        return [arr[i] for i in range(len(arr))]
    return arr.tolist()


_POLARS_TEMPORAL_BOUNDS = {
    ("M", "D"): (-719162, 2932896),
    ("M", "ms"): (-62135596800000, 253402300799999),
    ("M", "us"): (-62135596800000000, 253402300799999999),
    ("M", "ns"): (-(1 << 63) + 1, (1 << 63) - 1),
    ("m", "ms"): (-999_999_999 * 86400 * 10**3, 999_999_999 * 86400 * 10**3),
    ("m", "us"): (-(1 << 63) + 1, (1 << 63) - 1),
    ("m", "ns"): (-(1 << 63) + 1, (1 << 63) - 1),
}


def _to_polars_id_col(name, arr):
    kind = arr.dtype.kind
    if kind not in ("M", "m"):
        if kind in ("i", "u", "f") and arr.dtype.byteorder not in ("=", "|"):
            return arr.astype(arr.dtype.newbyteorder("="), copy=False)
        return arr
    unit, count = np.datetime_data(arr.dtype)
    nat = arr.astype(arr.dtype.newbyteorder("="), copy=False)
    bounds = _POLARS_TEMPORAL_BOUNDS.get((kind, unit))
    if bounds is not None and count >= 1:
        if len(nat) == 0:
            return np.empty(0, dtype=np.dtype(f"={kind}8[{unit}]"))
        raw_i = nat.view(np.int64)
        lo_v = int(raw_i.min()) * count
        hi_v = int(raw_i.max()) * count
        if bounds[0] <= lo_v and hi_v <= bounds[1]:
            scaled = raw_i if count == 1 else (raw_i * np.int64(count))
            return scaled.view(np.dtype(f"={kind}8[{unit}]"))
    return pl.Series(name, [nat[i] for i in range(len(nat))], dtype=pl.Object)


def _unwrap_scalar(value):
    for _ in range(8):
        if isinstance(value, (list, tuple, dict, set)) or getattr(value, "ndim", 0) != 0:
            raise ValueError(f"Expected scalar ID, got {value!r}")
        dtype_name = str(getattr(value, "dtype", "")).lower()
        if "complex" in dtype_name:
            raise ValueError(f"Complex ID is not supported: {value!r}")
        if isinstance(value, np.ndarray):
            value = value[()] if value.dtype.kind in ("M", "m") else value.item()
        elif hasattr(value, "item") and dtype_name.startswith("torch."):
            value = value.item()
        else:
            break
    if isinstance(value, (list, tuple, dict, set, np.ndarray)) or getattr(value, "ndim", 0) != 0 or str(getattr(value, "dtype", "")).lower().startswith("torch."):
        raise ValueError(f"Expected scalar ID, got {value!r}")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"Complex ID is not supported: {value!r}")
    return value


_NUM_TYPES = (int, float, Decimal, Fraction, np.integer, np.floating)


def select_taxonomy(valid_ids, parent_ids, child_ids, concept_ids, root, scope):
    if scope not in ("all", "subtree", "seeds") or (concept_ids is not None) != (scope == "seeds"):
        raise ValueError("The seeds scope requires a seed table. Subtree and all take no seeds.")
    if scope == "subtree" and root is None:
        raise ValueError("A root is required to extract a subtree")
    valid_ids = np.asarray(valid_ids)
    if valid_ids.ndim != 1 or not len(valid_ids):
        raise ValueError("The taxonomy requires a non-empty 1-D array of eligible node IDs")
    if valid_ids.dtype.kind in ("b", "c"):
        raise ValueError(f"Taxonomy node IDs must not have {valid_ids.dtype} dtype")
    if valid_ids.dtype.kind == "f" and np.isnan(valid_ids).any():
        raise ValueError("Taxonomy node IDs must not contain NaN")
    if valid_ids.dtype.kind in ("M", "m") and np.isnat(valid_ids).any():
        raise ValueError("Taxonomy node IDs must not contain NaT")
    if valid_ids.dtype.kind == "O":
        canon_valid = []
        for raw_v in valid_ids:
            v = _unwrap_scalar(raw_v)
            if v is None or isinstance(v, (bool, np.bool_)):
                raise ValueError(f"Taxonomy node IDs must not contain None or bool: {v!r}")
            if isinstance(v, (float, np.floating)) and math.isnan(float(v)):
                raise ValueError("Taxonomy node IDs must not contain NaN")
            if isinstance(v, Decimal) and v.is_nan():
                raise ValueError("Taxonomy node IDs must not contain NaN")
            if isinstance(v, (np.datetime64, np.timedelta64)):
                if np.isnat(v):
                    raise ValueError("Taxonomy node IDs must not contain NaT")
            elif isinstance(v, np.integer):
                v = int(v)
            elif isinstance(v, np.floating):
                v = float(v)
            elif isinstance(v, np.str_):
                v = str(v)
            elif isinstance(v, np.bytes_):
                v = bytes(v)
            try:
                hash(v)
            except TypeError as error:
                raise ValueError(f"Taxonomy node IDs must be hashable: {v!r}") from error
            canon_valid.append(v)
        valid_ids = np.empty(len(canon_valid), dtype=object)
        valid_ids[:] = canon_valid
    if valid_ids.dtype.kind == "O" and len(valid_ids) > 0 and isinstance(valid_ids[0], (np.datetime64, np.timedelta64)):
        t_cls = type(valid_ids[0])
        if not all(isinstance(v, t_cls) for v in valid_ids):
            raise ValueError("Taxonomy node IDs must be mutually comparable")
        keyed = []
        sub_kinds = set()
        for v in valid_ids:
            tk = _temporal_obj_key(v)
            if tk is None:
                raise ValueError(f"Taxonomy node IDs must not contain NaT: {v!r}")
            sub_kinds.add(tk[0])
            keyed.append((tk, v))
        if len(sub_kinds) > 1:
            raise ValueError("Taxonomy node IDs must be mutually comparable")
        keyed.sort(key=lambda pair: pair[0][1])
        dedup_v = []
        last_k = None
        for tk, v in keyed:
            if tk != last_k:
                dedup_v.append(v)
                last_k = tk
        valid_ids = np.empty(len(dedup_v), dtype=object)
        valid_ids[:] = dedup_v
    else:
        try:
            if len(valid_ids) > 1 and np.any(valid_ids[:-1] >= valid_ids[1:]):
                valid_ids = np.unique(valid_ids)
        except TypeError as error:
            raise ValueError(f"Taxonomy node IDs must be mutually comparable: {error}") from error
    if root is not None:
        if valid_ids.dtype.kind in ("i", "u"):
            if _is_uint64_dtype(valid_ids.dtype):
                root = _parse_int_id(root, lo=-(1 << 63), hi=(1 << 64) - 1)
                valid_cmp_r = valid_ids.astype(object)
                root_row = int(valid_cmp_r.searchsorted(root))
                if root_row == len(valid_ids) or valid_cmp_r[root_row] != root:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
            else:
                root = integer_id(root)
                if root < int(np.iinfo(valid_ids.dtype).min) or root > int(np.iinfo(valid_ids.dtype).max):
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
                root_row = int(valid_ids.searchsorted(root))
                if root_row == len(valid_ids) or valid_ids[root_row] != root:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
        elif valid_ids.dtype.kind in ("U", "S", "O"):
            root = _unwrap_scalar(root)
            if valid_ids.dtype.kind == "S":
                if not isinstance(root, (bytes, np.bytes_)):
                    raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                root = bytes(root)
            elif valid_ids.dtype.kind == "U":
                if not isinstance(root, (str, np.str_)):
                    raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                root = str(root)
            else:
                expected_cls = type(valid_ids[0])
                if isinstance(root, (bool, np.bool_)) and expected_cls is not bool:
                    raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                if _is_plain_num(valid_ids[0]):
                    if _is_plain_num(root):
                        if (isinstance(root, (float, np.floating)) and math.isnan(float(root))) or (isinstance(root, Decimal) and root.is_nan()):
                            raise ValueError(f"Root {root!r} is absent from the taxonomy")
                        if isinstance(root, np.integer):
                            root = int(root)
                        elif isinstance(root, np.floating):
                            root = float(root)
                    else:
                        raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                elif issubclass(expected_cls, str):
                    if isinstance(root, (str, np.str_)):
                        root = str(root)
                    else:
                        raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                elif issubclass(expected_cls, bytes):
                    if isinstance(root, (bytes, np.bytes_)):
                        root = bytes(root)
                    else:
                        raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                elif not isinstance(root, expected_cls):
                    raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
            if valid_ids.dtype.kind == "O" and isinstance(root, (np.datetime64, np.timedelta64)):
                if np.isnat(root):
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
                r_key = _temporal_obj_key(root)
                if r_key is None:
                    raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                t_map_o = {_temporal_obj_key(v): idx for idx, v in enumerate(valid_ids)}
                root_row = t_map_o.get(r_key)
                if root_row is None:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
            else:
                valid_cmp_r = valid_ids.astype(object) if valid_ids.dtype.kind != "O" else valid_ids
                try:
                    root_row = int(valid_cmp_r.searchsorted(root))
                except TypeError as error:
                    raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs") from error
                if root_row == len(valid_ids) or valid_cmp_r[root_row] != root:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
        elif valid_ids.dtype.kind == "f":
            r_dtype = str(getattr(root, "dtype", ""))
            if "bool" in r_dtype or "datetime" in r_dtype or "timedelta" in r_dtype:
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
            root = _unwrap_scalar(root)
            if not _is_plain_num(root):
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
            if (isinstance(root, (float, np.floating)) and math.isnan(float(root))) or (isinstance(root, Decimal) and root.is_nan()):
                raise ValueError(f"Root {root!r} is absent from the taxonomy")
            if isinstance(root, np.integer):
                root = int(root)
            elif isinstance(root, np.floating):
                root = float(root)
            f_map = {float(v): idx for idx, v in enumerate(valid_ids.tolist())}
            root_row = f_map.get(root)
            if root_row is None:
                raise ValueError(f"Root {root!r} is absent from the taxonomy")
        elif valid_ids.dtype.kind in ("M", "m"):
            exp_cls = np.datetime64 if valid_ids.dtype.kind == "M" else np.timedelta64
            root = _unwrap_scalar(root)
            if not isinstance(root, exp_cls):
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
            if np.isnat(root):
                raise ValueError(f"Root {root!r} is absent from the taxonomy")
            root_arr = np.asarray(root)
            try:
                np.result_type(valid_ids.dtype, root_arr.dtype)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs") from error
            if root_arr.dtype.newbyteorder("=") == valid_ids.dtype.newbyteorder("="):
                v_i64 = _temporal_i64(valid_ids)
                r_i64 = int(_temporal_i64(root_arr))
                root_row = int(v_i64.searchsorted(r_i64))
                if root_row == len(v_i64) or int(v_i64[root_row]) != r_i64:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
            else:
                r_key = _temporal_exact_key(root)
                if r_key is None:
                    raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
                t_map = {_temporal_exact_key(v): idx for idx, v in enumerate(valid_ids)}
                root_row = t_map.get(r_key)
                if root_row is None:
                    raise ValueError(f"Root {root!r} is absent from the taxonomy")
        else:
            r_dtype = str(getattr(root, "dtype", ""))
            if "bool" in r_dtype:
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
            root = _unwrap_scalar(root)
            if isinstance(root, (bool, np.bool_)):
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs")
            try:
                root_row = int(valid_ids.searchsorted(root))
            except TypeError as error:
                raise ValueError(f"Root {root!r} has incompatible type for taxonomy IDs") from error
            if root_row == len(valid_ids) or valid_ids[root_row] != root:
                raise ValueError(f"Root {root!r} is absent from the taxonomy")
    else:
        root_row = None
    parent_arr = np.asarray(parent_ids)
    child_arr = np.asarray(child_ids)
    if parent_arr.ndim != 1 or child_arr.ndim != 1 or len(parent_arr) != len(child_arr):
        raise ValueError("parent_ids and child_ids must be 1-D arrays of equal length")
    if not len(parent_arr) or parent_arr.dtype.kind in ("b", "c") or child_arr.dtype.kind in ("b", "c"):
        parent_rows = np.empty(len(parent_arr), dtype=np.int64)
        child_rows = np.empty(len(child_arr), dtype=np.int64)
        eligible_edge = np.zeros(len(parent_arr), dtype=bool)
    elif valid_ids.dtype.kind in ("M", "m"):
        exp_cls = np.datetime64 if valid_ids.dtype.kind == "M" else np.timedelta64
        v_nat_dt = valid_ids.dtype.newbyteorder("=")
        if parent_arr.dtype.newbyteorder("=") == v_nat_dt and child_arr.dtype.newbyteorder("=") == v_nat_dt:
            v_i64 = _temporal_i64(valid_ids)
            p_i64 = _temporal_i64(parent_arr)
            c_i64 = _temporal_i64(child_arr)
            parent_rows = v_i64.searchsorted(p_i64).clip(max=len(v_i64) - 1)
            child_rows = v_i64.searchsorted(c_i64).clip(max=len(v_i64) - 1)
            eligible_edge = (~np.isnat(parent_arr)) & (~np.isnat(child_arr)) & (v_i64[parent_rows] == p_i64) & (v_i64[child_rows] == c_i64)
        elif parent_arr.dtype.kind in (valid_ids.dtype.kind, "O") and child_arr.dtype.kind in (valid_ids.dtype.kind, "O"):
            t_map = {_temporal_obj_key(v): idx for idx, v in enumerate(valid_ids)}
            parent_rows = np.empty(len(parent_arr), dtype=np.int64)
            child_rows = np.empty(len(child_arr), dtype=np.int64)
            eligible_edge = np.zeros(len(parent_arr), dtype=bool)
            for idx_e in range(len(parent_arr)):
                pv = parent_arr[idx_e]
                cv = child_arr[idx_e]
                if isinstance(pv, np.ndarray) and pv.ndim == 0:
                    pv = pv[()] if pv.dtype.kind in ("M", "m") else pv.item()
                if isinstance(cv, np.ndarray) and cv.ndim == 0:
                    cv = cv[()] if cv.dtype.kind in ("M", "m") else cv.item()
                if not isinstance(pv, exp_cls) or not isinstance(cv, exp_cls):
                    continue
                pk = _temporal_obj_key(pv)
                ck = _temporal_obj_key(cv)
                if pk is None or ck is None:
                    continue
                pr = t_map.get(pk)
                cr = t_map.get(ck)
                if pr is not None and cr is not None:
                    parent_rows[idx_e] = pr
                    child_rows[idx_e] = cr
                    eligible_edge[idx_e] = True
        else:
            parent_rows = np.empty(len(parent_arr), dtype=np.int64)
            child_rows = np.empty(len(child_arr), dtype=np.int64)
            eligible_edge = np.zeros(len(parent_arr), dtype=bool)
    elif (
        valid_ids.dtype.kind == "O"
        or parent_arr.dtype.kind == "O"
        or child_arr.dtype.kind == "O"
        or (valid_ids.dtype.kind in ("i", "u") and (parent_arr.dtype.kind not in ("i", "u") or child_arr.dtype.kind not in ("i", "u")))
        or (
            valid_ids.dtype.kind in ("i", "u")
            and (
                _is_uint64_dtype(valid_ids.dtype) != _is_uint64_dtype(parent_arr.dtype)
                or _is_uint64_dtype(valid_ids.dtype) != _is_uint64_dtype(child_arr.dtype)
            )
        )
        or (valid_ids.dtype.kind not in ("i", "u") and (parent_arr.dtype.kind != valid_ids.dtype.kind or child_arr.dtype.kind != valid_ids.dtype.kind))
    ):
        # Exact Python-level type-safe & precision-safe matching (avoids int64/float64 >2^53 collisions, bool coercion & exotic dtype TypeError)
        def _edge_key(x):
            if isinstance(x, np.ndarray) and x.ndim == 0:
                x = x[()] if x.dtype.kind in ("M", "m") else x.item()
            elif hasattr(x, "item") and str(getattr(x, "dtype", "")).startswith("torch.") and getattr(x, "ndim", 1) == 0:
                x = x.item()
            if isinstance(x, (bool, np.bool_)) or isinstance(x, (complex, np.complexfloating)) or x is None:
                return None
            if isinstance(x, (np.datetime64, np.timedelta64)):
                tk = _temporal_obj_key(x)
                return ("__temporal__", tk) if tk is not None else None
            if isinstance(x, np.integer):
                x = int(x)
            elif isinstance(x, np.floating):
                x = float(x)
            elif isinstance(x, np.str_):
                x = str(x)
            elif isinstance(x, np.bytes_):
                x = bytes(x)
            if (isinstance(x, float) and math.isnan(x)) or (isinstance(x, Decimal) and x.is_nan()):
                return None
            return x

        v_map = {}
        for idx_v, val_v in enumerate(_iter_elements(valid_ids)):
            kv = _edge_key(val_v)
            if kv is not None:
                v_map[kv] = idx_v
        p_rows_list = []
        c_rows_list = []
        for pv, cv in zip(_iter_elements(parent_arr), _iter_elements(child_arr)):
            kp, kc = _edge_key(pv), _edge_key(cv)
            if kp is None or kc is None:
                continue
            try:
                rp = v_map.get(kp)
                rc = v_map.get(kc)
            except TypeError:
                continue
            if rp is not None and rc is not None:
                p_rows_list.append(rp)
                c_rows_list.append(rc)
        parent_rows = np.asarray(p_rows_list, dtype=np.int64)
        child_rows = np.asarray(c_rows_list, dtype=np.int64)
        eligible_edge = np.ones(len(parent_rows), dtype=bool)
    else:
        parent_rows = valid_ids.searchsorted(parent_arr).clip(max=len(valid_ids) - 1)
        child_rows = valid_ids.searchsorted(child_arr).clip(max=len(valid_ids) - 1)
        eligible_edge = (valid_ids[parent_rows] == parent_arr) & (valid_ids[child_rows] == child_arr)
    adjacency = csr_matrix((np.ones(eligible_edge.sum(), dtype=bool),
                           (parent_rows[eligible_edge], child_rows[eligible_edge])),
                           shape=(len(valid_ids), len(valid_ids)))
    below_root = (np.arange(len(valid_ids)) if scope == "all" or root_row is None else
                  np.sort(breadth_first_order(adjacency, root_row, return_predecessors=False)))
    if concept_ids is None:
        retained = covered = below_root
        requested_count = len(covered)
        outside_root = ineligible = 0
    else:
        if isinstance(concept_ids, (str, bytes, bytearray, memoryview)):
            raise ValueError("concept_ids must be a 1-D sequence of concept IDs, not a string or bytes")
        cid_ndim = getattr(concept_ids, "ndim", None)
        if cid_ndim is not None and cid_ndim != 1:
            raise ValueError(f"concept_ids must be 1-D, got {cid_ndim}-D input")
        if not hasattr(concept_ids, "__iter__"):
            raise ValueError(f"concept_ids must be an iterable of concept IDs, got {type(concept_ids).__name__}")
        if valid_ids.dtype.kind in ("i", "u"):
            if _is_uint64_dtype(valid_ids.dtype):
                raw_list = [_parse_int_id(x, lo=-(1 << 63), hi=(1 << 64) - 1) for x in concept_ids]
                requested = np.unique(np.asarray(raw_list, dtype=object))
                valid_cmp = valid_ids.astype(object)
                eligible_ids = np.intersect1d(valid_cmp, requested, assume_unique=True)
                covered = np.intersect1d(below_root, valid_cmp.searchsorted(eligible_ids), assume_unique=True)
            else:
                raw_list = [integer_id(x) for x in concept_ids]
                requested = np.unique(np.asarray(raw_list, dtype=np.int64))
                valid_i64 = valid_ids.astype(np.int64, copy=False)
                eligible_ids = np.intersect1d(valid_i64, requested, assume_unique=True)
                covered = np.intersect1d(below_root, valid_i64.searchsorted(eligible_ids), assume_unique=True)
            requested_count = len(requested)
        elif valid_ids.dtype.kind in ("U", "S", "O"):
            expected_cls = bytes if valid_ids.dtype.kind == "S" else (str if valid_ids.dtype.kind == "U" else None)
            is_num_obj = expected_cls is None and _is_plain_num(valid_ids[0])
            seen_typed = set()
            dedup_raw = []
            for raw_x in concept_ids:
                if isinstance(raw_x, np.ndarray):
                    if raw_x.ndim != 0:
                        raise ValueError(f"concept_ids elements must be scalars, got {raw_x.ndim}-D array")
                    x = raw_x[()] if raw_x.dtype.kind in ("M", "m") else raw_x.item()
                elif hasattr(raw_x, "item") and str(getattr(raw_x, "dtype", "")).startswith("torch."):
                    if getattr(raw_x, "ndim", 1) != 0:
                        raise ValueError(f"concept_ids elements must be scalars, got {getattr(raw_x, 'ndim', 1)}-D tensor")
                    x = raw_x.item()
                else:
                    x = raw_x
                # Canonicalize numpy scalar subclasses to native Python types (preserving np.datetime64/np.timedelta64)
                if isinstance(x, (np.datetime64, np.timedelta64)):
                    pass
                elif isinstance(x, np.bool_):
                    x = bool(x)
                elif isinstance(x, np.integer):
                    x = int(x)
                elif isinstance(x, np.floating):
                    x = float(x)
                elif isinstance(x, np.str_):
                    x = str(x)
                elif isinstance(x, np.bytes_):
                    x = bytes(x)
                try:
                    if (isinstance(x, (float, np.floating)) and math.isnan(float(x))) or (isinstance(x, Decimal) and x.is_nan()):
                        tkey = ("nan",)
                    elif isinstance(x, (np.datetime64, np.timedelta64)):
                        if np.isnat(x):
                            tkey = ("nat", type(x))
                        else:
                            tkey = ("temporal", _temporal_obj_key(x))
                    elif is_num_obj and _is_plain_num(x):
                        tkey = ("num", x)
                    else:
                        tkey = (type(x) is bool, type(x), x)
                    if tkey in seen_typed:
                        continue
                    seen_typed.add(tkey)
                except TypeError:
                    pass
                dedup_raw.append(x)
            requested_count = len(dedup_raw)
            if expected_cls is not None:
                same_type = [x for x in dedup_raw if isinstance(x, expected_cls)]
                requested_arr = np.unique(np.asarray(same_type, dtype=object))
                valid_cmp = valid_ids.astype(object)
                eligible_ids = np.intersect1d(valid_cmp, requested_arr, assume_unique=True)
                covered = np.intersect1d(below_root, valid_cmp.searchsorted(eligible_ids), assume_unique=True)
            else:
                # Object array (e.g. from Polars, Decimal, or temporal): exact Python dict matching
                elem_cls = type(valid_ids[0])
                is_temp_obj = issubclass(elem_cls, (np.datetime64, np.timedelta64))
                v_map_o = (
                    {_temporal_obj_key(v): idx for idx, v in enumerate(valid_ids)}
                    if is_temp_obj
                    else {v: idx for idx, v in enumerate(valid_ids.tolist())}
                )
                matched_rows = set()
                for x in dedup_raw:
                    if (isinstance(x, (float, np.floating)) and math.isnan(float(x))) or (isinstance(x, Decimal) and x.is_nan()):
                        continue
                    if is_temp_obj:
                        if not isinstance(x, elem_cls) or np.isnat(x):
                            continue
                        row = v_map_o.get(_temporal_obj_key(x))
                        if row is not None:
                            matched_rows.add(row)
                        continue
                    if is_num_obj:
                        if not _is_plain_num(x):
                            continue
                    elif not isinstance(x, elem_cls) or (elem_cls is not bool and isinstance(x, (bool, np.bool_))):
                        continue
                    try:
                        row = v_map_o.get(x)
                    except TypeError:
                        continue
                    if row is not None:
                        matched_rows.add(row)
                eligible_rows = np.asarray(sorted(matched_rows), dtype=np.int64)
                eligible_ids = eligible_rows
                covered = np.intersect1d(below_root, eligible_rows, assume_unique=True)
        elif valid_ids.dtype.kind == "f":
            f_map = {float(v): idx for idx, v in enumerate(valid_ids.tolist())}
            seen_f = set()
            matched_rows = set()
            for raw_x in concept_ids:
                x_dtype = str(getattr(raw_x, "dtype", ""))
                if "bool" in x_dtype or "complex" in x_dtype or "datetime" in x_dtype or "timedelta" in x_dtype:
                    raise ValueError(f"Incompatible seed ID {raw_x!r} for taxonomy dtype {valid_ids.dtype}")
                x = _unwrap_scalar(raw_x)
                if not _is_plain_num(x):
                    raise ValueError(f"Incompatible seed ID {raw_x!r} for taxonomy dtype {valid_ids.dtype}")
                if isinstance(x, np.integer):
                    x = int(x)
                elif isinstance(x, np.floating):
                    x = float(x)
                if (isinstance(x, float) and math.isnan(x)) or (isinstance(x, Decimal) and x.is_nan()):
                    seen_f.add(("nan",))
                    continue
                seen_f.add(("val", x))
                row = f_map.get(x)
                if row is not None:
                    matched_rows.add(row)
            requested_count = len(seen_f)
            eligible_rows = np.asarray(sorted(matched_rows), dtype=np.int64)
            eligible_ids = eligible_rows
            covered = np.intersect1d(below_root, eligible_rows, assume_unique=True)
        elif valid_ids.dtype.kind in ("M", "m"):
            exp_cls = np.datetime64 if valid_ids.dtype.kind == "M" else np.timedelta64
            v_nat_dt = valid_ids.dtype.newbyteorder("=")
            seen_t = set()
            matched_rows = set()
            v_i64 = _temporal_i64(valid_ids)
            t_map = None
            for raw_x in concept_ids:
                x_dtype = str(getattr(raw_x, "dtype", ""))
                if "bool" in x_dtype or "complex" in x_dtype:
                    raise ValueError(f"Incompatible seed ID {raw_x!r} for taxonomy dtype {valid_ids.dtype}")
                x = _unwrap_scalar(raw_x)
                if not isinstance(x, exp_cls):
                    raise ValueError(f"Incompatible seed ID {raw_x!r} for taxonomy dtype {valid_ids.dtype}")
                if np.isnat(x):
                    seen_t.add(("nat",))
                    continue
                x_arr = np.asarray(x)
                x_nat_dt = x_arr.dtype.newbyteorder("=")
                x_key = _temporal_exact_key(x)
                if x_key is None:
                    xi = int(_temporal_i64(x_arr))
                    if x_nat_dt == v_nat_dt:
                        seen_t.add(("same_generic", str(x_nat_dt), xi))
                        row = int(v_i64.searchsorted(xi))
                        if row < len(v_i64) and int(v_i64[row]) == xi:
                            matched_rows.add(row)
                    else:
                        seen_t.add(("incompat", str(x_nat_dt), xi))
                    continue
                seen_t.add(x_key)
                if x_nat_dt == v_nat_dt:
                    xi = int(_temporal_i64(x_arr))
                    row = int(v_i64.searchsorted(xi))
                    if row < len(v_i64) and int(v_i64[row]) == xi:
                        matched_rows.add(row)
                else:
                    if t_map is None:
                        t_map = {_temporal_exact_key(v): idx for idx, v in enumerate(valid_ids)}
                    row = t_map.get(x_key)
                    if row is not None:
                        matched_rows.add(row)
            requested_count = len(seen_t)
            eligible_rows = np.asarray(sorted(matched_rows), dtype=np.int64)
            eligible_ids = eligible_rows
            covered = np.intersect1d(below_root, eligible_rows, assume_unique=True)
        else:
            raw_list = []
            for raw_x in concept_ids:
                x_dtype = str(getattr(raw_x, "dtype", ""))
                if "bool" in x_dtype or "complex" in x_dtype:
                    raise ValueError(f"Incompatible seed ID {raw_x!r} for taxonomy dtype {valid_ids.dtype}")
                x = _unwrap_scalar(raw_x)
                if isinstance(x, (bool, np.bool_, complex, np.complexfloating)):
                    raise ValueError(f"Incompatible seed ID {raw_x!r} for taxonomy dtype {valid_ids.dtype}")
                raw_list.append(x)
            try:
                requested = np.unique(np.asarray(raw_list, dtype=valid_ids.dtype))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Incompatible seed IDs for taxonomy dtype {valid_ids.dtype}: {error}") from error
            eligible_ids = np.intersect1d(valid_ids, requested, assume_unique=True)
            covered = np.intersect1d(below_root, valid_ids.searchsorted(eligible_ids), assume_unique=True)
            requested_count = len(requested)
        if not len(covered):
            raise ValueError("None of the requested concepts is in the specified rooted taxonomy")
        retained = below_root if len(covered) == len(below_root) else np.intersect1d(
            below_root, _ancestor_rows(adjacency, covered), assume_unique=True)
        outside_root = len(eligible_ids) - len(covered)
        ineligible = requested_count - len(eligible_ids)
    subtree = adjacency if len(retained) == len(valid_ids) else adjacency[retained][:, retained]
    if subtree.diagonal().any() or connected_components(subtree, directed=True, connection="strong",
                                                        return_labels=False) != len(retained):
        raise ValueError("Cycle in the selected taxonomy")
    parents, children = subtree.nonzero()
    retained_ids = valid_ids[retained]
    parent_counts = np.bincount(children, minlength=len(retained))
    isolated = (parent_counts == 0) & (np.diff(subtree.indptr) == 0)
    summary = {"root": root, "requested": requested_count, "covered": len(covered),
               "excluded_unknown_ids": ineligible, "excluded_outside_root": outside_root,
               "nodes": len(retained), "edges": len(parents), "intermediate_nodes": len(retained) - len(covered),
               "multiple_parent_nodes": int((parent_counts > 1).sum()), "isolated_nodes": int(isolated.sum()),
               "scope": scope, "roots": int((parent_counts == 0).sum())}
    return pl.DataFrame({
        "parent": _to_polars_id_col("parent", retained_ids[parents]),
        "child": _to_polars_id_col("child", retained_ids[children]),
    }), retained_ids, summary


def _table(path):
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Table path is not a regular file: {path}")
    is_tsv = p.suffix.lower() in (".tsv", ".tab")
    try:
        if is_tsv:
            return pl.read_csv(p, separator="\t", quote_char=None, infer_schema_length=0)
        return pl.read_csv(p, separator=",", infer_schema_length=0)
    except (OSError, pl.exceptions.PolarsError) as error:
        raise ValueError(f"Could not read table {path}: {error}") from error


def _ids(table, columns, id_type):
    if not set(columns).issubset(table.columns):
        raise ValueError(f"Expected columns {', '.join(columns)}")
    selected = table.select(columns)
    if any(selected[c].is_null().any() or selected[c].str.strip_chars().eq("").any() for c in columns):
        raise ValueError("Node IDs must be nonempty")
    if id_type == "integer":
        try:
            return selected.select([pl.col(c).str.strip_chars().cast(pl.Int64) for c in columns])
        except pl.exceptions.PolarsError as error:
            raise ValueError(f"Expected integer node IDs: {error}") from error
    if id_type != "string":
        raise ValueError("id_type must be string or integer")
    return selected


def table_taxonomy(edges, nodes=None, *, id_type="string", seeds=None, root=None, scope="all"):
    pairs = _ids(_table(edges), ["parent", "child"], id_type)
    node_ids = [pairs["parent"], pairs["child"]]
    labels = {}
    if nodes is not None:
        table = _table(nodes)
        identifiers = _ids(table, ["id"], id_type)["id"]
        if identifiers.n_unique() != len(identifiers):
            raise ValueError("Expected one row per node ID in the node table")
        node_ids.append(identifiers)
        if "label" in table.columns:
            labels = {key: label for key, label in zip(identifiers, table["label"]) if label is not None}
    valid = pl.concat(node_ids).unique().sort().to_numpy()
    requested = None
    if seeds is not None:
        seed_table = _table(seeds)
        column = "conceptId" if "conceptId" in seed_table.columns and "id" not in seed_table.columns else "id"
        requested = _ids(seed_table, [column], id_type)[column].to_numpy()
    if root is not None:
        if id_type == "integer":
            root = integer_id(root)
        else:
            if not isinstance(root, (str, np.str_)):
                raise ValueError(f"String taxonomy root must be a string, got {root!r}")
            root = str(root)
    selected, retained, summary = select_taxonomy(valid, pairs["parent"].to_numpy(), pairs["child"].to_numpy(),
                                                 requested, root, scope)
    summary.update(edge_source="parent-child table", id_type=id_type)
    return selected, retained, summary, {key: labels[key] for key in retained if key in labels}
