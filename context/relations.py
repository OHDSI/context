"""Optional auxiliary ontology inputs (multi-relational EL++ triples, official lexical/synonyms)
and shared structural helpers (Sánchez intrinsic IC, sibling hard-negative tables) for OHDSI/context.

Strictly optional: when callers do not pass `--extra_relationships` or `--synonyms_file`,
all methods operate purely on the supplied `Is a` taxonomy graph with zero overhead.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl

_TOKEN_RE = re.compile(r"[a-z]{3,}")
_STOPWORDS = {
    "and", "the", "with", "without", "for", "from", "due", "not", "elsewhere",
    "classified", "finding", "disorder", "disease", "structure", "body", "other",
    "unspecified", "part", "left", "right", "bilateral", "type", "site", "lesion",
}


def compute_dag_depth_and_ic(dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact min_depth and Sánchez intrinsic Information Content IC(u) in [0, 1] on a DAG.

    Works safely even if the graph has multiple roots or slight cycles (falls back cleanly).
    """
    n = dataset.num_nodes
    if n == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    adj_dir = dataset.adjacency(True)  # parent -> child
    adj_rev = adj_dir.T.tocsr()        # child -> parent
    parents_of = [adj_rev.indices[adj_rev.indptr[i]:adj_rev.indptr[i + 1]].tolist() for i in range(n)]
    children_of = [adj_dir.indices[adj_dir.indptr[i]:adj_dir.indptr[i + 1]].tolist() for i in range(n)]

    # Min depth from roots (in-degree == 0) via BFS
    in_deg = np.array([len(p) for p in parents_of], dtype=np.int32)
    roots = np.flatnonzero(in_deg == 0)
    if len(roots) == 0:
        roots = np.array([0], dtype=np.int32)
    min_depth = np.full(n, -1, dtype=np.int32)
    q = deque(int(r) for r in roots)
    for r in roots:
        min_depth[int(r)] = 0
    while q:
        u = q.popleft()
        du = min_depth[u] + 1
        for v in children_of[u]:
            if min_depth[v] == -1:
                min_depth[v] = du
                q.append(v)
    min_depth[min_depth < 0] = 0

    # Topological descendant count for exact intrinsic IC
    in_rem = in_deg.copy()
    tq = deque(int(r) for r in np.flatnonzero(in_rem == 0))
    topo = []
    while tq:
        u = tq.popleft()
        topo.append(u)
        for v in children_of[u]:
            in_rem[v] -= 1
            if in_rem[v] == 0:
                tq.append(v)

    desc_count = np.zeros(n, dtype=np.int32)
    if len(topo) == n and n <= 250_000:
        anc_sets: List[set] = [set() for _ in range(n)]
        for u in topo:
            aset: set = set()
            for p in parents_of[u]:
                aset.add(p)
                aset.update(anc_sets[p])
            anc_sets[u] = aset
            for a in aset:
                desc_count[a] += 1
    else:
        # Fallback for cyclic graphs: use out-degree proxy
        desc_count = np.diff(adj_dir.indptr).astype(np.int32)

    denom = math.log(max(2.0, float(n)))
    ic = -np.log((desc_count.astype(np.float64) + 1.0) / max(2.0, float(n))) / denom
    ic = np.clip(ic, 0.0, 1.0).astype(np.float32)
    return min_depth, ic


def build_sibling_table(
    dataset, max_sibs: int = 16, seed: int = 1, *, blocked_sorted: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute fast (N, max_sibs) sibling candidate table for O(1) hard negative sampling.

    Excludes direct neighbors and (for DAGs) all multi-hop ancestors and descendants so true
    transitive-closure positives are never injected as false hard negatives.
    """
    if (
        isinstance(max_sibs, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(max_sibs, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(max_sibs, (int, np.integer)) or not (0 <= int(max_sibs) < (1 << 63))
    ):
        raise ValueError(f"max_sibs must be a non-negative 64-bit integer, got {max_sibs!r}")
    if (
        isinstance(seed, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(seed, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(seed, (int, np.integer)) or not (0 <= int(seed) < (1 << 63))
    ):
        raise ValueError(f"seed must be a non-negative 64-bit integer, got {seed!r}")
    max_sibs = int(max_sibs)
    seed = int(seed)
    n = dataset.num_nodes
    if n == 0 or max_sibs <= 0:
        return np.full((n, max(0, max_sibs)), -1, dtype=np.int32), np.zeros(n, dtype=np.int32)
    adj_dir = dataset.adjacency(True)
    adj_rev = adj_dir.T.tocsr()
    rng = np.random.default_rng(seed)
    sib_table = np.full((n, max_sibs), -1, dtype=np.int32)
    sib_len = np.zeros(n, dtype=np.int32)

    anc_sets: Optional[List[set]] = None
    if blocked_sorted is None and n <= 250_000:
        in_rem = np.diff(adj_rev.indptr).astype(np.int32)
        tq = deque(int(r) for r in np.flatnonzero(in_rem == 0))
        topo: List[int] = []
        while tq:
            u = tq.popleft()
            topo.append(u)
            for v in adj_dir.indices[adj_dir.indptr[u]:adj_dir.indptr[u + 1]]:
                vi = int(v)
                in_rem[vi] -= 1
                if in_rem[vi] == 0:
                    tq.append(vi)
        if len(topo) == n:
            anc_sets = [set() for _ in range(n)]
            for u in topo:
                aset: set = set()
                for p in adj_rev.indices[adj_rev.indptr[u]:adj_rev.indptr[u + 1]]:
                    pi = int(p)
                    aset.add(pi)
                    aset.update(anc_sets[pi])
                anc_sets[u] = aset

    has_blocked = blocked_sorted is not None and len(blocked_sorted) > 0
    for u in range(n):
        pars = adj_rev.indices[adj_rev.indptr[u]:adj_rev.indptr[u + 1]]
        own_ch = adj_dir.indices[adj_dir.indptr[u]:adj_dir.indptr[u + 1]]
        direct_nbrs = {u}
        direct_nbrs.update(int(x) for x in pars)
        direct_nbrs.update(int(x) for x in own_ch)
        if has_blocked:
            lo = int(np.searchsorted(blocked_sorted, u * n, side="left"))
            hi = int(np.searchsorted(blocked_sorted, (u + 1) * n, side="left"))
            if hi > lo:
                direct_nbrs.update((blocked_sorted[lo:hi] - u * n).tolist())
        u_anc = anc_sets[u] if anc_sets is not None else None
        sibs: List[int] = []
        seen_sibs: set = set()
        for p in pars:
            ch = adj_dir.indices[adj_dir.indptr[p]:adj_dir.indptr[p + 1]]
            if len(ch) <= 1:
                continue
            hub_thresh = max(32, max_sibs * 2)
            cand_iter = ch if len(ch) <= hub_thresh else rng.choice(ch, size=min(max(16, max_sibs + 1), len(ch)), replace=False)
            for c in cand_iter:
                ci = int(c)
                if ci in direct_nbrs or ci in seen_sibs:
                    continue
                if u_anc is not None and (ci in u_anc or u in anc_sets[ci]):  # type: ignore[index]
                    continue
                seen_sibs.add(ci)
                sibs.append(ci)
                if len(sibs) >= max_sibs:
                    break
            if len(sibs) >= max_sibs:
                break
        if sibs:
            sib_table[u, : len(sibs)] = sibs
            sib_len[u] = len(sibs)
    return sib_table, sib_len


def _read_delimited(path: str | Path) -> pl.DataFrame:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Auxiliary input file does not exist: {path}")
    sep = "\t" if p.suffix.lower() in (".tsv", ".tab") else ","
    try:
        if sep == "\t":
            return pl.read_csv(p, separator="\t", quote_char=None, infer_schema_length=0)
        return pl.read_csv(p, separator=",", infer_schema_length=0)
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"Could not read auxiliary input file {path}: {error}") from error


def _unwrap_1d_ids(concept_ids):
    if isinstance(concept_ids, (str, bytes, bytearray, memoryview, Mapping)):
        raise ValueError(f"concept_ids must be a 1-D sequence of concept IDs, not {type(concept_ids).__name__}")
    ndim = getattr(concept_ids, "ndim", None)
    if ndim is not None and ndim != 1:
        raise ValueError(f"concept_ids must be 1-D, got {ndim}-D input")
    if hasattr(concept_ids, "detach") and hasattr(concept_ids, "cpu") and hasattr(concept_ids, "tolist"):
        raw_cids = concept_ids.detach().cpu().tolist()
    elif isinstance(concept_ids, np.ndarray):
        if concept_ids.dtype.kind in ("M", "m"):
            raise ValueError(f"Temporal concept_ids dtype {concept_ids.dtype} is not supported")
        raw_cids = [concept_ids[i] for i in range(len(concept_ids))] if concept_ids.dtype.kind == "O" else concept_ids.tolist()
    else:
        try:
            raw_cids = list(concept_ids)
        except TypeError as error:
            raise ValueError(f"concept_ids must be an iterable, got {type(concept_ids).__name__}") from error
    out = []
    for cid in raw_cids:
        for _ in range(8):
            if isinstance(cid, (np.datetime64, np.timedelta64)):
                raise ValueError(f"Temporal concept_id {cid!r} is not supported")
            c_ndim = getattr(cid, "ndim", None)
            if c_ndim is not None:
                if c_ndim != 0:
                    raise ValueError(f"concept_ids elements must be scalars, got {c_ndim}-D element")
                if isinstance(cid, np.ndarray):
                    if cid.dtype.kind in ("M", "m"):
                        raise ValueError(f"Temporal concept_id {cid!r} is not supported")
                    cid = cid.item()
                elif str(getattr(cid, "dtype", "")).lower().startswith("torch.") and hasattr(cid, "item"):
                    cid = cid.item()
                else:
                    break
            else:
                break
        if isinstance(cid, (np.datetime64, np.timedelta64)) or getattr(cid, "ndim", 0) != 0:
            raise ValueError(f"Unsupported concept_id element {cid!r}")
        out.append(cid)
    return out


def load_extra_relationships(
    path: str | Path | None,
    concept_ids: List[Any],
    hub_cap: int = 2500,
    seed: int = 1,
) -> Optional[Dict[str, Any]]:
    """Load optional multi-relational (EL++) triples from CSV/TSV aligned to `concept_ids`.

    Accepts standard column names:
      - `(source, relation, target)` OR `(concept_id_1, relationship_id, concept_id_2)`
    Targets may be either in-graph concept IDs (yielding direct concept-to-concept causal/associative
    pairs) or external attribute IDs (e.g. SNOMED body structures / morphologies), yielding
    `(node_idx, role_id, attr_id)` triples AND degree-capped co-attribute pairs!
    """
    if not path:
        return None
    if isinstance(hub_cap, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(hub_cap, (int, np.integer)) or int(hub_cap) < 1:
        raise ValueError(f"hub_cap must be a positive integer, got {hub_cap!r}")
    if isinstance(seed, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(seed, (int, np.integer)) or not (0 <= int(seed) < (1 << 63)):
        raise ValueError(f"seed must be an integer in [0, 2^63 - 1], got {seed!r}")
    hub_cap = int(hub_cap)
    seed = int(seed)
    df = _read_delimited(path)
    cols = set(df.columns)
    if "invalid_reason" in cols:
        df = df.filter(pl.col("invalid_reason").fill_null("").str.strip_chars() == "")
    if {"source", "relation", "target"} <= cols:
        c_src, c_rel, c_dst = "source", "relation", "target"
    elif {"concept_id_1", "relationship_id", "concept_id_2"} <= cols:
        c_src, c_rel, c_dst = "concept_id_1", "relationship_id", "concept_id_2"
    else:
        raise ValueError(
            "extra_relationships file must contain (source, relation, target) or "
            "(concept_id_1, relationship_id, concept_id_2) columns"
        )

    raw_cids = _unwrap_1d_ids(concept_ids)
    id_to_idx = {str(cid): i for i, cid in enumerate(raw_cids)}
    role_to_id: Dict[str, int] = {}
    attr_to_id: Dict[Tuple[str, str], int] = {}
    raw_triples: List[Tuple[int, int, int]] = []
    direct_pairs: List[Tuple[int, int, int]] = []  # (u_idx, v_idx, role_id)

    is_omop_rel = c_rel == "relationship_id"
    backbone_rels = {"is a", "subsumes"}
    for src, rel, dst in df.select(c_src, c_rel, c_dst).iter_rows():
        if src is None or rel is None or dst is None:
            continue
        rname = str(rel)
        if is_omop_rel and rname.strip().lower() in backbone_rels:
            continue
        u = id_to_idx.get(str(src))
        if u is None:
            continue
        rid = role_to_id.setdefault(rname, len(role_to_id))
        dst_s = str(dst)
        if dst_s in id_to_idx and id_to_idx[dst_s] != u:
            direct_pairs.append((u, id_to_idx[dst_s], rid))
        akey = (rname, dst_s)
        aid = attr_to_id.setdefault(akey, len(attr_to_id))
        raw_triples.append((u, rid, aid))

    raw_triples = list(dict.fromkeys(raw_triples))
    direct_pairs = list(dict.fromkeys(direct_pairs))
    if not raw_triples and not direct_pairs:
        return None

    # Apply hub_cap to filter ultra-generic attributes
    attr_counts = Counter(t[2] for t in raw_triples)
    kept_triples = [t for t in raw_triples if attr_counts[t[2]] <= hub_cap]
    if not kept_triples and not direct_pairs:
        return None
    # Compact attribute IDs
    uniq_attrs = sorted({t[2] for t in kept_triples})
    remap = {old: i for i, old in enumerate(uniq_attrs)}
    triples_arr = np.array([(u, r, remap[a]) for u, r, a in kept_triples], dtype=np.int32) if kept_triples else np.zeros((0, 3), dtype=np.int32)

    # Sample balanced co-attribute pairs (u, v sharing the same attribute)
    by_attr: Dict[int, List[int]] = defaultdict(list)
    for u, _, a in triples_arr:
        by_attr[int(a)].append(int(u))
    for a_id in list(by_attr.keys()):
        by_attr[a_id] = list(dict.fromkeys(by_attr[a_id]))
    rng = np.random.default_rng(seed)
    valid = [lst for lst in by_attr.values() if 2 <= len(lst) <= hub_cap]
    co_pairs = []
    if valid:
        target_pairs = min(200_000, max(1000, len(triples_arr)))
        weights = np.array([math.sqrt(len(lst)) for lst in valid], dtype=np.float64)
        weights /= weights.sum()
        picks = rng.choice(len(valid), size=target_pairs, replace=True, p=weights)
        for pi in picks:
            lst = valid[int(pi)]
            a_i, b_i = rng.choice(lst, size=2, replace=False)
            co_pairs.append((int(a_i), int(b_i)))
    co_arr = np.array(co_pairs, dtype=np.int32) if co_pairs else np.zeros((0, 2), dtype=np.int32)
    dir_arr = np.array(direct_pairs, dtype=np.int32) if direct_pairs else np.zeros((0, 3), dtype=np.int32)

    return {
        "triples": triples_arr,
        "direct_pairs": dir_arr,
        "co_attr_pairs": co_arr,
        "n_roles": len(role_to_id),
        "role_names": list(role_to_id.keys()),
        "n_attrs": len(uniq_attrs),
    }


def load_lexical_tokens(
    path: str | Path | None,
    concept_ids: List[Any],
    min_count: int = 2,
    max_vocab: int = 25000,
) -> Optional[Dict[str, Any]]:
    """Load optional official concept names/synonyms from CSV/TSV into `(node_idx, token_id)` pairs."""
    if not path:
        return None
    if (
        isinstance(min_count, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(min_count, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(min_count, (int, np.integer)) or not (1 <= int(min_count) < (1 << 63))
    ):
        raise ValueError(f"min_count must be a positive 64-bit integer, got {min_count!r}")
    if (
        isinstance(max_vocab, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(max_vocab, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(max_vocab, (int, np.integer)) or not (1 <= int(max_vocab) < (1 << 63))
    ):
        raise ValueError(f"max_vocab must be a positive 64-bit integer, got {max_vocab!r}")
    min_count = int(min_count)
    max_vocab = int(max_vocab)
    df = _read_delimited(path)
    cols = set(df.columns)
    id_col = next((c for c in ("concept_id", "id", "node", "conceptId") if c in cols), None)
    txt_col = next((c for c in ("text", "concept_name", "concept_synonym_name", "label", "name", "synonym") if c in cols), None)
    if id_col is None or txt_col is None:
        raise ValueError(
            "synonyms_file must contain an ID column (concept_id/id/node) and a text column "
            "(text/concept_name/concept_synonym_name/label/name)"
        )

    raw_cids = _unwrap_1d_ids(concept_ids)
    id_to_idx = {str(cid): i for i, cid in enumerate(raw_cids)}
    per_node: Dict[int, List[str]] = defaultdict(list)
    for cid, txt in df.select(id_col, txt_col).iter_rows():
        if cid is None or txt is None:
            continue
        idx = id_to_idx.get(str(cid))
        if idx is not None:
            per_node[idx].append(str(txt))

    cnt: Counter = Counter()
    node_toks: Dict[int, List[str]] = {}
    for idx, texts in per_node.items():
        toks = list(dict.fromkeys(t for t in _TOKEN_RE.findall(" ".join(texts[:4]).lower()) if t not in _STOPWORDS))[:14]
        if toks:
            node_toks[idx] = toks
            cnt.update(toks)

    vocab = [w for w, c in cnt.most_common(max_vocab) if c >= min_count]
    if not vocab:
        # On tiny synthetic graphs allow min_count=1
        vocab = [w for w, _ in cnt.most_common(max_vocab)]
    if not vocab:
        return None
    w2i = {w: i for i, w in enumerate(vocab)}
    pairs = [(idx, w2i[w]) for idx, toks in node_toks.items() for w in toks if w in w2i]
    if not pairs:
        return None
    return {
        "pairs": np.array(pairs, dtype=np.int32),
        "n_vocab": len(vocab),
        "vocab": vocab,
        "node_tokens": node_toks,
    }
