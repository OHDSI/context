from dataclasses import asdict
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import sparse

from context.methods import resolve_method_config
from context.relations import load_extra_relationships, load_lexical_tokens


def validate_walk_settings(args):
    cfg = resolve_method_config(args)
    return cfg


def _build_alias_table(indptr, indices, degree, gamma):
    """Vose alias table for O(1) degree-penalized transition sampling (prob ~ deg(nbr)^(-gamma))."""
    n = len(indptr) - 1
    m = len(indices)
    inv_deg = np.power(np.maximum(degree.astype(np.float64), 1.0), -float(gamma))
    prob = np.ones(m, dtype=np.float32)
    alias = np.arange(m, dtype=np.int32)
    for i in range(n):
        s, e = int(indptr[i]), int(indptr[i + 1])
        k = e - s
        if k <= 1:
            continue
        w = inv_deg[indices[s:e]]
        sc = w * (k / w.sum())
        small = [j for j in range(k) if sc[j] < 1.0]
        large = [j for j in range(k) if sc[j] >= 1.0]
        while small and large:
            sm, lg = small.pop(), large.pop()
            prob[s + sm] = sc[sm]
            alias[s + sm] = s + lg
            sc[lg] = sc[lg] + sc[sm] - 1.0
            (small if sc[lg] < 1.0 else large).append(lg)
    return prob, alias


class WalkCorpus:
    def __init__(self, adjacency, args, cfg=None, *, n_primary=None, lexical_sentences=None, str_tokens=False):
        if not adjacency.has_sorted_indices:
            adjacency = adjacency.copy()
            adjacency.sort_indices()
        self.adjacency = adjacency
        self.degree = np.diff(adjacency.indptr)
        self.n_primary = adjacency.shape[0] if n_primary is None else int(n_primary)
        self.active = np.flatnonzero(self.degree[: self.n_primary])
        self.args = args
        if (
            isinstance(args.seed, (bool, np.bool_, np.timedelta64, np.datetime64))
            or str(getattr(args.seed, "dtype", "")) in ("bool", "torch.bool")
            or not isinstance(args.seed, (int, np.integer))
            or int(args.seed) < 0
        ):
            raise ValueError(f"Walk seed must be a non-negative integer, got {args.seed!r}")
        self.seed = int(args.seed)
        self.cfg = resolve_method_config(args, validate=False) if cfg is None else cfg
        self.lexical_sentences = lexical_sentences or []
        self.use_str = bool(str_tokens or self.lexical_sentences)
        self._str_tokens = [f"N{i}" for i in range(adjacency.shape[0])] if self.use_str else None
        self.epoch_offset = 0
        self.alias_prob = None
        self.alias_idx = None
        if self.cfg.degree_penalty > 0 and len(adjacency.indices):
            self.alias_prob, self.alias_idx = _build_alias_table(
                adjacency.indptr, adjacency.indices, self.degree, self.cfg.degree_penalty
            )
        biased = (self.cfg.return_p != 1.0 or self.cfg.inout_q != 1.0)
        self.keys = None
        if biased:
            rows = np.repeat(np.arange(len(self.degree), dtype=np.int64), self.degree)
            self.keys = rows * len(self.degree) + adjacency.indices
            self.return_weight = 1. / self.cfg.return_p
            self.outward_weight = 1. / self.cfg.inout_q
            self.envelope = max(1., self.return_weight, self.outward_weight)

    def _draw_base(self, current, rng):
        deg = self.degree[current]
        slots = self.adjacency.indptr[current] + rng.integers(np.maximum(deg, 1))
        if self.alias_prob is not None:
            use_alias = rng.random(len(current)) >= self.alias_prob[slots]
            slots = np.where(use_alias, self.alias_idx[slots], slots)
        return self.adjacency.indices[slots]

    def _weights(self, previous, targets):
        keys = previous * len(self.degree) + targets.astype(np.int64)
        indices = np.searchsorted(self.keys, keys)
        adjacent = self.keys[np.minimum(indices, len(self.keys) - 1)] == keys
        return np.where(targets == previous, self.return_weight, np.where(adjacent, 1., self.outward_weight))

    def step(self, previous, current, rng):
        if self.keys is None or previous is None:
            return self._draw_base(current, rng)
        chosen = self.adjacency.indices[self.adjacency.indptr[current]].copy()
        remaining = np.flatnonzero(self.degree[current] > 1)
        for _ in range(8):
            if not len(remaining):
                return chosen
            proposal = self._draw_base(current[remaining], rng)
            accepted = rng.random(len(remaining)) < self._weights(previous[remaining], proposal) / self.envelope
            chosen[remaining[accepted]] = proposal[accepted]
            remaining = remaining[~accepted]
        for row in remaining:
            a, b = self.adjacency.indptr[current[row]:current[row] + 2]
            neighbors = self.adjacency.indices[a:b]
            weights = self._weights(int(previous[row]), neighbors)
            if self.cfg.degree_penalty > 0:
                weights = weights * np.power(np.maximum(self.degree[neighbors].astype(np.float64), 1.0), -self.cfg.degree_penalty)
            weights /= weights.max()
            chosen[row] = rng.choice(neighbors, p=weights / weights.sum())
        return chosen

    def __iter__(self):
        offset = self.epoch_offset if self.cfg.fresh_epochs else 0
        rng = np.random.default_rng(self.seed + offset)
        use_str = self.use_str
        tokens = self._str_tokens
        for _ in range(self.cfg.walks_per_node):
            order = rng.permutation(self.active)
            for start in range(0, len(order), 2048):
                initial = order[start:start + 2048]
                walks = np.empty((len(initial), self.cfg.walk_length), dtype=np.int64)
                walks[:, 0] = initial
                for i in range(1, self.cfg.walk_length):
                    previous = walks[:, i - 2] if i > 1 else None
                    walks[:, i] = self.step(previous, walks[:, i - 1], rng)
                if use_str:
                    for row in walks.tolist():
                        yield [tokens[x] for x in row]
                else:
                    yield from walks.tolist()
        if self.lexical_sentences:
            yield from self.lexical_sentences


def _augment_hetero_adjacency(base_adj, rel_bundle):
    """Build heterogeneous graph extending primary concepts with bipartite EL++ attribute nodes & direct edges."""
    n_base = base_adj.shape[0]
    coo = base_adj.tocoo()
    u_parts = [coo.row.astype(np.int64)]
    v_parts = [coo.col.astype(np.int64)]
    n_total = n_base
    if len(rel_bundle["direct_pairs"]):
        dp = rel_bundle["direct_pairs"]
        u_parts.extend([dp[:, 0].astype(np.int64), dp[:, 1].astype(np.int64)])
        v_parts.extend([dp[:, 1].astype(np.int64), dp[:, 0].astype(np.int64)])
    if len(rel_bundle["triples"]):
        tr = rel_bundle["triples"]
        u_a = tr[:, 0].astype(np.int64)
        v_a = n_base + tr[:, 2].astype(np.int64)
        n_total = n_base + int(rel_bundle["n_attrs"])
        u_parts.extend([u_a, v_a])
        v_parts.extend([v_a, u_a])
    u_all = np.concatenate(u_parts)
    v_all = np.concatenate(v_parts)
    adj = sparse.csr_matrix((np.ones(len(u_all), dtype=bool), (u_all, v_all)), shape=(n_total, n_total))
    adj.sum_duplicates()
    adj.sort_indices()
    return adj


def walk_coordinates(dataset, args, stage):
    try:
        import gensim
        from gensim.models import Word2Vec
    except ImportError as error:
        raise ImportError("Install the walks extra to use DeepWalk or node2vec: uv sync --extra walks") from error
    stage = Path(stage)
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError(f"Walk recovery stage is not a regular directory: {stage}")
    cfg = resolve_method_config(args)
    if (
        isinstance(args.seed, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(args.seed, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(args.seed, (int, np.integer)) or not (0 <= int(args.seed) < (1 << 32))
    ):
        raise ValueError(f"Walk seed must be a 32-bit non-negative integer, got {args.seed!r}")
    if (
        isinstance(args.checkpoint_interval, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(args.checkpoint_interval, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(args.checkpoint_interval, (int, np.integer)) or not (1 <= int(args.checkpoint_interval) < (1 << 63))
    ):
        raise ValueError(f"checkpoint_interval must be a positive integer, got {args.checkpoint_interval!r}")
    if (
        isinstance(args.embedding_dim, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(args.embedding_dim, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(args.embedding_dim, (int, np.integer)) or not (1 <= int(args.embedding_dim) < (1 << 31))
    ):
        raise ValueError(f"embedding_dim must be a positive 32-bit integer, got {args.embedding_dim!r}")
    if args.threads is not None and (
        isinstance(args.threads, (bool, np.bool_, np.timedelta64, np.datetime64)) or str(getattr(args.threads, "dtype", "")) in ("bool", "torch.bool")
        or not isinstance(args.threads, (int, np.integer)) or not (1 <= int(args.threads) <= 4096)
    ):
        raise ValueError(f"threads must be None or an integer in [1, 4096], got {args.threads!r}")
    seed_i = int(args.seed)
    ckpt_interval_i = int(args.checkpoint_interval)
    dim_i = int(args.embedding_dim)
    workers_i = 1 if args.threads is None else int(args.threads)
    adj = dataset.adjacency(False)
    rel_bundle = (
        load_extra_relationships(getattr(args, "extra_relationships", None), dataset.concept_ids, hub_cap=cfg.hub_cap, seed=seed_i)
        if cfg.include_relations else None
    )
    if rel_bundle is not None:
        adj = _augment_hetero_adjacency(adj, rel_bundle)
    lex_bundle = (
        load_lexical_tokens(getattr(args, "synonyms_file", None), dataset.concept_ids)
        if cfg.include_lexical else None
    )
    lex_sentences = []
    if lex_bundle is not None:
        for idx, toks in lex_bundle["node_tokens"].items():
            lex_sentences.append([f"N{idx}"] + [f"W_{t}" for t in toks])

    # Always emit string tokens ("N<idx>") to Gensim so integer vocab keys never
    # collide with positional indices inside KeyedVectors.set_vecattr() during
    # hierarchical-softmax Huffman tree construction (which otherwise scrambles
    # codes or deadlocks worker threads whenever any node is isolated/held out).
    corpus = WalkCorpus(adj, args, cfg, n_primary=dataset.num_nodes, lexical_sentences=lex_sentences, str_tokens=True)
    hs = (cfg.objective == "hs") or (
        cfg.objective == "auto"
        and cfg.return_p == 1.0
        and cfg.inout_q == 1.0
        and cfg.degree_penalty == 0.0
        and cfg.subsample == 0.0
        and not rel_bundle
        and not lex_bundle
    )
    neg_k = 0 if hs else max(1, cfg.negatives)
    if not (0 <= neg_k <= 10000):
        raise ValueError(f"walk negatives must lie in [0, 10000], got {neg_k!r}")
    if not (1 <= int(args.embedding_dim) < (1 << 31)):
        raise ValueError(f"embedding_dim must be a positive 32-bit integer, got {args.embedding_dim!r}")
    result = np.zeros((dataset.num_nodes, dim_i), dtype=np.float32)
    algo_name = (
        "OWL2Vec* heterogeneous walks"
        if (rel_bundle or lex_bundle)
        else ("DeepWalk" if (cfg.return_p == 1.0 and cfg.inout_q == 1.0 and hs) else "node2vec")
    )
    settings = {
        "algorithm": algo_name,
        "gensim_version": gensim.__version__,
        "objective": "skip-gram hierarchical softmax" if hs else "skip-gram negative sampling",
        "walk_direction": "undirected",
        "walks_per_node": cfg.walks_per_node,
        "walk_length": cfg.walk_length,
        "walk_window": cfg.window,
        "return_p": cfg.return_p,
        "inout_q": cfg.inout_q,
        "walk_negatives": neg_k,
        "degree_penalty": cfg.degree_penalty,
        "subsample": cfg.subsample,
        "has_extra_relations": rel_bundle is not None,
        "has_lexical_tokens": lex_bundle is not None,
        "walk_workers": workers_i,
        "isolates_without_walks": dataset.num_nodes - len(corpus.active),
        "walk_epochs_completed": 0,
        "method_params": asdict(cfg),
    }
    if not len(corpus.active) and not lex_sentences:
        return result, settings
    checkpoint = stage / "walk.model"
    if checkpoint.is_symlink() or (checkpoint.exists() and not checkpoint.is_file()):
        raise ValueError(f"Walk recovery checkpoint is not a regular file: {checkpoint}")
    if checkpoint.is_file():
        stage_root = stage.resolve()
        for sidecar in stage.glob("walk.model.*"):
            if sidecar.is_symlink() or not sidecar.is_file():
                raise ValueError(f"Walk recovery sidecar is not a regular file: {sidecar}")
            if not sidecar.resolve().is_relative_to(stage_root):
                raise ValueError(f"Walk recovery sidecar escapes stage directory: {sidecar}")
        try:
            model = Word2Vec.load(str(checkpoint))
        except Exception as error:
            raise ValueError(f"Corrupt walk recovery checkpoint: {checkpoint}") from error
        if not isinstance(model, Word2Vec):
            raise ValueError(f"Malformed walk recovery checkpoint: {checkpoint}")
        epoch_done = getattr(model, "context_walk_epoch", None)
        if type(epoch_done) is not int or not (0 <= epoch_done <= cfg.epochs):
            raise ValueError(f"Malformed walk recovery checkpoint: {checkpoint}")
        corpus_count = getattr(model, "corpus_count", None)
        wv = getattr(model, "wv", None)
        idx_to_key = getattr(wv, "index_to_key", None) if wv is not None else None
        key_to_idx = getattr(wv, "key_to_index", None) if wv is not None else None
        if (
            not isinstance(idx_to_key, list)
            or not isinstance(key_to_idx, dict)
            or len(idx_to_key) == 0
            or len(key_to_idx) != len(idx_to_key)
        ):
            raise ValueError(f"Incompatible or uninitialized walk recovery checkpoint: {checkpoint}")
        vocab_n = len(idx_to_key)
        wv_vecs = getattr(wv, "vectors", None)
        workers_val = getattr(model, "workers", None)
        sample_val = getattr(model, "sample", None)
        lockf = getattr(wv, "vectors_lockf", None)
        layer1_size = getattr(model, "layer1_size", None)
        batch_words = getattr(model, "batch_words", None)
        cbow_mean = getattr(model, "cbow_mean", None)
        shrink_windows = getattr(model, "shrink_windows", None)
        min_alpha_yet = getattr(model, "min_alpha_yet_reached", None)
        train_count = getattr(model, "train_count", None)
        total_train_time = getattr(model, "total_train_time", None)
        lifecycle_events = getattr(model, "lifecycle_events", None)
        null_word = getattr(model, "null_word", None)
        ns_exponent = getattr(model, "ns_exponent", None)
        alpha_val = getattr(model, "alpha", None)
        min_alpha_val = getattr(model, "min_alpha", None)

        def _is_finite_real(val) -> bool:
            if isinstance(val, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(val, (int, float, np.integer, np.floating)):
                return False
            try:
                return math.isfinite(float(val))
            except (TypeError, ValueError, OverflowError):
                return False

        corpus_total_words = getattr(model, "corpus_total_words", 0)
        if (
            type(corpus_count) is not int or not (1 <= corpus_count <= (1 << 53))
            or (corpus_total_words is not None and (type(corpus_total_words) is not int or not (0 <= corpus_total_words <= (1 << 53))))
            or type(getattr(wv, "vector_size", None)) is not int
            or wv.vector_size != dim_i
            or type(layer1_size) is not int or layer1_size != dim_i
            or type(batch_words) is not int or not (1 <= batch_words <= 10000)
            or not isinstance(getattr(model, "random", None), np.random.RandomState)
            or isinstance(cbow_mean, bool) or cbow_mean not in (0, 1)
            or not isinstance(shrink_windows, bool)
            or isinstance(null_word, bool) or null_word not in (0, 1)
            or not _is_finite_real(min_alpha_yet)
            or not _is_finite_real(alpha_val) or not _is_finite_real(min_alpha_val)
            or not _is_finite_real(ns_exponent)
            or type(train_count) is not int or not (0 <= train_count <= (1 << 53))
            or not _is_finite_real(total_train_time) or float(total_train_time) < 0.0
            or not isinstance(lifecycle_events, list)
            or not isinstance(wv_vecs, np.ndarray)
            or wv_vecs.ndim != 2 or wv_vecs.shape != (vocab_n, dim_i)
            or wv_vecs.dtype != np.float32
            or not wv_vecs.flags["C_CONTIGUOUS"]
            or not np.isfinite(wv_vecs).all()
            or not np.all(np.abs(wv_vecs) <= 1e6)
            or not isinstance(lockf, np.ndarray)
            or lockf.ndim != 1 or len(lockf) not in (1, vocab_n)
            or lockf.dtype != np.float32
            or not lockf.flags["C_CONTIGUOUS"]
            or not np.isfinite(lockf).all()
            or not np.all(np.abs(lockf) <= 1e6)
            or getattr(model, "sg", None) != 1
            or type(getattr(model, "window", None)) is not int
            or model.window != cfg.window or model.window < 1
            or getattr(model, "hs", None) != int(hs)
            or getattr(model, "negative", None) != neg_k
            or type(workers_val) is not int or workers_val < 1
            or not _is_finite_real(sample_val) or float(sample_val) < 0.0
            or not math.isclose(float(sample_val), float(cfg.subsample), rel_tol=1e-9, abs_tol=1e-12)
        ):
            raise ValueError(f"Incompatible or uninitialized walk recovery checkpoint: {checkpoint}")
        for tok_k, tok_i in key_to_idx.items():
            if type(tok_i) is not int or not (0 <= tok_i < vocab_n) or idx_to_key[tok_i] != tok_k:
                raise ValueError(f"Corrupt vocabulary index mapping in walk recovery checkpoint: {checkpoint}")
        expected_tokens = {f"N{int(i)}" for i in corpus.active}
        if lex_sentences:
            expected_tokens.update(s[0] for s in lex_sentences if s)
        if expected_tokens and not any(tok in wv for tok in expected_tokens):
            raise ValueError(f"Walk recovery checkpoint vocabulary does not match current graph: {checkpoint}")
        expandos = getattr(wv, "expandos", None)
        if float(sample_val) > 0.0:
            s_int = expandos.get("sample_int") if isinstance(expandos, dict) else None
            if (
                not isinstance(s_int, np.ndarray) or s_int.ndim != 1
                or len(s_int) != vocab_n or s_int.dtype != np.uint32
                or not s_int.flags["C_CONTIGUOUS"]
            ):
                raise ValueError(f"Corrupt subsampling metadata in walk recovery checkpoint: {checkpoint}")
        if int(hs):
            syn1 = getattr(model, "syn1", None)
            codes_exp = expandos.get("code") if isinstance(expandos, dict) else None
            points_exp = expandos.get("point") if isinstance(expandos, dict) else None
            if (
                not isinstance(syn1, np.ndarray) or syn1.ndim != 2
                or syn1.shape != (vocab_n, dim_i)
                or syn1.dtype != np.float32
                or not syn1.flags["C_CONTIGUOUS"]
                or not np.isfinite(syn1).all()
                or not np.all(np.abs(syn1) <= 1e6)
                or not isinstance(codes_exp, (list, np.ndarray))
                or not isinstance(points_exp, (list, np.ndarray))
                or len(codes_exp) != vocab_n or len(points_exp) != vocab_n
            ):
                raise ValueError(f"Corrupt hierarchical-softmax weights in walk recovery checkpoint: {checkpoint}")
            for pt_arr, cd_arr in zip(points_exp, codes_exp):
                if (
                    not isinstance(pt_arr, np.ndarray) or not isinstance(cd_arr, np.ndarray)
                    or pt_arr.ndim != 1 or cd_arr.ndim != 1 or len(pt_arr) != len(cd_arr)
                    or pt_arr.dtype != np.uint32 or not pt_arr.flags["C_CONTIGUOUS"]
                    or cd_arr.dtype != np.uint8 or not cd_arr.flags["C_CONTIGUOUS"]
                    or len(pt_arr) > 40
                    or (len(pt_arr) and (int(pt_arr.max()) >= vocab_n or int(cd_arr.max()) > 1))
                ):
                    raise ValueError(f"Corrupt Huffman tree metadata in walk recovery checkpoint: {checkpoint}")
        if neg_k > 0:
            syn1neg = getattr(model, "syn1neg", None)
            cum_table = getattr(model, "cum_table", None)
            if (
                not isinstance(syn1neg, np.ndarray) or syn1neg.ndim != 2
                or syn1neg.shape != (vocab_n, dim_i)
                or syn1neg.dtype != np.float32
                or not syn1neg.flags["C_CONTIGUOUS"]
                or not np.isfinite(syn1neg).all()
                or not np.all(np.abs(syn1neg) <= 1e6)
                or not isinstance(cum_table, np.ndarray) or cum_table.ndim != 1
                or len(cum_table) != vocab_n or cum_table.dtype != np.uint32
                or not cum_table.flags["C_CONTIGUOUS"]
                or int(cum_table[-1]) <= 0
            ):
                raise ValueError(f"Corrupt negative-sampling weights in walk recovery checkpoint: {checkpoint}")
        model.workers = settings["walk_workers"]
    else:
        model = Word2Vec(
            vector_size=dim_i, window=cfg.window, min_count=1, sg=1,
            hs=int(hs), negative=neg_k, sample=cfg.subsample, seed=seed_i,
            workers=workers_i, sorted_vocab=1,
        )
        model.build_vocab(corpus)
        model.context_walk_epoch = 0
    for epoch in range(model.context_walk_epoch + 1, cfg.epochs + 1):
        corpus.epoch_offset = epoch - 1
        span = .025 - .0001
        model.train(
            corpus, total_examples=model.corpus_count, epochs=1,
            start_alpha=.025 - span * (epoch - 1) / cfg.epochs,
            end_alpha=.025 - span * epoch / cfg.epochs,
        )
        if (
            not np.isfinite(model.wv.vectors).all()
            or (int(hs) and not np.isfinite(model.syn1).all())
            or (neg_k > 0 and not np.isfinite(model.syn1neg).all())
        ):
            raise ValueError("Non-finite walk embeddings produced during training")
        model.context_walk_epoch = epoch
        if epoch == 1 or epoch == cfg.epochs or epoch % ckpt_interval_i == 0:
            if checkpoint.is_symlink() or checkpoint.is_dir():
                raise ValueError(f"Walk recovery checkpoint target is not a regular file: {checkpoint}")
            fd, tmp_name = tempfile.mkstemp(prefix=".walk.model.", suffix=".tmp", dir=stage)
            temporary = Path(tmp_name)
            try:
                os.close(fd)
                fd = -1
                model.save(str(temporary), separately=[])
                temporary.replace(checkpoint)
            except BaseException:
                if fd >= 0:
                    os.close(fd)
                temporary.unlink(missing_ok=True)
                raise
    for i in range(dataset.num_nodes):
        key = f"N{i}"
        if key in model.wv:
            result[i] = model.wv[key]
    settings["walk_epochs_completed"] = model.context_walk_epoch
    return result, settings
