import json
from dataclasses import replace
import sqlite3
import warnings

import numpy as np
import polars as pl
import pytest
import rustworkx as rx
import torch

from context.args import Args
from context.controls import permute_embedding
from context.dataset import GraphEdges
from context.export import load_embedding
from context.graph import Graph
from context.ranking import METHOD_CATALOG, REFERENCE_BENCHMARK, format_ranking_table, rank_methods, recommend_method
from context.sota import (
    SOTA_METHODS,
    _poincare_distance,
    _sample_masked_negatives,
    box_intersection,
    box_log_probability,
    cone_energy,
    fit_sota,
    split_box_coordinates,
    transitive_closure_pairs,
)
from context.taxonomy import sql_omop_taxonomy
from context.train import _validate, output_folder, train
from context.walks import WalkCorpus


@pytest.fixture
def dag_graph_file(tmp_path):
    """Multi-parent 15-node clinical-style DAG (root 0, depth 3, diamond intersections)."""
    edges = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5), (2, 5), (2, 6), (3, 7), (3, 8),
        (4, 9), (5, 10), (6, 10), (5, 11), (7, 12), (8, 13), (8, 14),
    ]
    df = pl.DataFrame([(p, c, 1) for p, c in edges], schema=["parent", "child", "weight"], orient="row")
    graph = Graph(df)
    path = tmp_path / "dag.pkl"
    graph.save(path)
    return path, edges


def test_transitive_closure_exact_and_rejects_cycles():
    g = rx.PyDiGraph()
    g.add_nodes_from([10, 20, 30, 40])
    g.add_edges_from_no_data([(0, 1), (1, 2), (0, 3), (3, 2)])
    dag = transitive_closure_pairs(GraphEdges(g, directed=True))
    tc = set(zip(dag["tc_anc"].tolist(), dag["tc_desc"].tolist()))
    assert tc == {(0, 1), (1, 2), (0, 2), (0, 3), (3, 2)}
    mh = set(zip(dag["mh_anc"].tolist(), dag["mh_desc"].tolist()))
    assert mh == {(0, 2)}

    cyclic = rx.PyDiGraph()
    cyclic.add_nodes_from([0, 1])
    cyclic.add_edges_from_no_data([(0, 1), (1, 0)])
    with pytest.raises(ValueError, match="acyclic"):
        transitive_closure_pairs(GraphEdges(cyclic, directed=True))


def test_transitive_sampled_both_geometries_and_resume(dag_graph_file, tmp_path):
    graph_path, _ = dag_graph_file
    opts = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="trans", training_method="transitive_sampled", geometry="both",
        root_node_label=0, embedding_dim=8, curvature=0.05, epochs=15, learning_rate=0.03,
        negative_samples=5, batch_size=32, eval_interval=0, write_tsv=False, seed=7,
    )
    train(opts)
    for geom in ("hyperbolic", "euclidean"):
        art = load_embedding(output_folder(opts, geom) / "embedding.pt", geometry=geom)
        assert art["embeddings"].shape == (15, 8)
        assert torch.isfinite(art["embeddings"]).all()
        assert art["root_index"] == 0 and torch.count_nonzero(art["embeddings"][0]) == 0
        if geom == "hyperbolic":
            assert art["metadata"]["boundary_saturated_gt_0_99_frac"] == 0.0
    # Resume hits verified cache without error
    train(replace(opts, resume=True))


def test_entailment_cones_asymmetric_subsumption(dag_graph_file, tmp_path):
    graph_path, edges = dag_graph_file
    opts = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="cones", training_method="entailment_cones", geometry="hyperbolic",
        root_node_label=0, embedding_dim=8, curvature=0.05, epochs=40, learning_rate=0.02,
        negative_samples=4, batch_size=32, eval_interval=0, write_tsv=False, seed=11,
    )
    train(opts)
    art = load_embedding(output_folder(opts, "hyperbolic") / "embedding.pt", geometry="hyperbolic")
    pts = art["embeddings"].double()
    assert pts.shape == (15, 8) and art["metadata"]["representation_format"] == "hyperbolic_entailment_cone"
    assert art["metadata"]["graph_root_index"] == 0 and art["root_index"] is None
    p_idx = torch.tensor([p for p, _ in edges])
    c_idx = torch.tensor([c for _, c in edges])
    e_fwd = cone_energy(pts[p_idx], pts[c_idx], curvature=0.05, aperture=0.1)
    e_rev = cone_energy(pts[c_idx], pts[p_idx], curvature=0.05, aperture=0.1)
    assert float(e_fwd.mean()) < float(e_rev.mean()) * 0.5


def test_gumbel_boxes_asymmetric_and_multiparent_intersection(dag_graph_file, tmp_path):
    graph_path, edges = dag_graph_file
    opts = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="boxes", training_method="gumbel_boxes", geometry="euclidean",
        root_node_label=0, embedding_dim=12, epochs=60, learning_rate=0.03,
        negative_samples=4, batch_size=32, eval_interval=0, write_tsv=False, seed=13,
    )
    train(opts)
    art = load_embedding(output_folder(opts, "euclidean") / "embedding.pt", geometry="euclidean")
    assert art["embeddings"].shape == (15, 12)
    assert art["metadata"]["representation_format"] == "gumbel_box_center_log_delta"
    assert art["metadata"]["box_dim"] == 6
    lo, hi = split_box_coordinates(art["embeddings"].double())
    p_idx = torch.tensor([p for p, _ in edges])
    c_idx = torch.tensor([c for _, c in edges])
    lp_fwd = box_log_probability(lo[p_idx], hi[p_idx], lo[c_idx], hi[c_idx])
    lp_rev = box_log_probability(lo[c_idx], hi[c_idx], lo[p_idx], hi[p_idx])
    assert float(lp_fwd.mean()) > float(lp_rev.mean()) + 1.0
    # Multi-parent node 5 has parents 1 and 2; test smooth intersection box helper
    lo_int, hi_int = box_intersection(lo[1], hi[1], lo[2], hi[2])
    p_child = float(torch.exp(box_log_probability(lo_int, hi_int, lo[5], hi[5])))
    p_unrelated = float(torch.exp(box_log_probability(lo_int, hi_int, lo[13], hi[13])))
    assert p_child > p_unrelated


@pytest.mark.parametrize("method,geom", [
    ("transitive_sampled", "hyperbolic"),
    ("transitive_sampled", "euclidean"),
    ("entailment_cones", "hyperbolic"),
    ("gumbel_boxes", "euclidean"),
])
def test_sota_single_node_without_edges(method, geom, tmp_path):
    g = rx.PyDiGraph()
    g.add_node(42)
    opts = Args(training_method=method, geometry=geom, embedding_dim=4, epochs=2, curvature=0.05)
    model, _ = fit_sota(GraphEdges(g), opts, 0, tmp_path)
    assert model.coordinates().shape == (1, 4) and torch.isfinite(model.coordinates()).all()


def test_sota_validation_guards():
    with pytest.raises(ValueError, match="hyperbolic"):
        _validate(Args(training_method="entailment_cones", geometry="euclidean", embedding_dim=4))
    with pytest.raises(ValueError, match="even"):
        _validate(Args(training_method="gumbel_boxes", geometry="euclidean", embedding_dim=5))
    with pytest.raises(ValueError, match="euclidean"):
        _validate(Args(training_method="gumbel_boxes", geometry="hyperbolic", embedding_dim=4))


def test_surgical_fixes_walks_fastrp_warnings_controls_and_sql(dag_graph_file, tmp_path):
    graph_path, _ = dag_graph_file

    # 1. directed=True warning on symmetric sampled
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _validate(Args(training_method="sampled", directed=True))
    assert any("symmetric" in str(w.message).lower() for w in caught)

    # 2. FastRP identity mix removes identical-parent leaf collisions
    leaf_edges = [(0, 1), (1, 2), (1, 3), (1, 4)]
    lg = Graph(pl.DataFrame([(p, c, 1) for p, c in leaf_edges], schema=["parent", "child", "weight"], orient="row"))
    lp = tmp_path / "leaves.pkl"
    lg.save(lp)
    base = Args(graph_file=str(lp), graph_id="full", output_directory=str(tmp_path), experiment_id="frp0",
                training_method="fastrp", geometry="euclidean", embedding_dim=8, eval_interval=0, write_tsv=False, seed=3)
    train(base)
    mix = replace(base, experiment_id="frp25", fastrp_identity_mix=0.25)
    train(mix)
    v0 = load_embedding(output_folder(base, "euclidean") / "embedding.pt")["embeddings"]
    v25 = load_embedding(output_folder(mix, "euclidean") / "embedding.pt")["embeddings"]
    assert torch.allclose(v0[2], v0[3])
    assert not torch.allclose(v25[2], v25[3])

    # 3. WalkCorpus fresh epochs opt-in
    g = Graph.load(graph_path).full_graph
    adj = GraphEdges(g).adjacency(False)
    c_fixed = WalkCorpus(adj, Args(training_method="deepwalk", walks_per_node=2, walk_length=4, seed=5, walk_fresh_epochs=False))
    c_fresh = WalkCorpus(adj, Args(training_method="deepwalk", walks_per_node=2, walk_length=4, seed=5, walk_fresh_epochs=True))
    c_fixed.epoch_offset = 0
    w0_fixed = list(c_fixed)
    c_fixed.epoch_offset = 1
    assert list(c_fixed) == w0_fixed
    c_fresh.epoch_offset = 0
    w0_fresh = list(c_fresh)
    c_fresh.epoch_offset = 1
    assert list(c_fresh) != w0_fresh

    # 4. controls.py observed_ids + strata
    src_pt = output_folder(mix, "euclidean") / "embedding.pt"
    info = permute_embedding(
        src_pt, tmp_path / "perm-obs", seed=9, matching="none",
        observed_ids=[2, 3, 4], strata={2: 1, 3: 1, 4: 1},
    )
    assert info["rows_observed"] == 3 and info["changed_vector_fraction"] == 1.0
    perm = np.load(tmp_path / "perm-obs/permutation.npy")
    assert perm[0] == 0 and perm[1] == 1

    # 5. Database-agnostic sql_omop_taxonomy on stdlib SQLite (zero external DB driver required)
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE concept (concept_id INTEGER, vocabulary_id TEXT, standard_concept TEXT, invalid_reason TEXT)")
    con.execute("CREATE TABLE concept_relationship (concept_id_1 INTEGER, concept_id_2 INTEGER, relationship_id TEXT, invalid_reason TEXT)")
    con.executemany("INSERT INTO concept VALUES (?, ?, ?, ?)", [
        (10, "TAX", "S", None),
        (20, "TAX", "S", None),
        (30, "TAX", "S", ""),
        (99, "TAX", "S", "D"),
    ])
    con.executemany("INSERT INTO concept_relationship VALUES (?, ?, ?, ?)", [
        (20, 10, "Is a", None),
        (30, 20, "Is a", ""),
        (99, 20, "Is a", None),
    ])
    # Auto-detects single vocabulary when vocabulary_id=None and handles both NULL and '' invalid_reason
    table, ids, summary = sql_omop_taxonomy(con, root=10, scope="subtree")
    assert set(ids.tolist()) == {10, 20, 30}
    assert set(table.rows()) == {(10, 20), (20, 30)}
    assert summary["vocabulary_id"] == "TAX" and "SQL" in summary["edge_source"]
    con.close()


def test_method_ranking_catalog_complete():
    from context.methods import ALL_METHOD_NAMES
    assert len(METHOD_CATALOG) == 25 and REFERENCE_BENCHMARK["nodes"] > 0
    methods = {row["method"] for row in METHOD_CATALOG}
    assert set(ALL_METHOD_NAMES) == methods
    for crit in ("overall", "local_1hop", "global_metric", "asymmetric_subsumption", "multiparent_dag", "low_dim", "speed"):
        ranked = rank_methods(crit)
        assert len(ranked) == 25
        assert ranked[0]["scores"][crit] >= ranked[-1]["scores"][crit]
    assert recommend_method("asymmetric_subsumption")["method"] in ("gumbel_boxes", "entailment_cones")
    assert recommend_method("global_metric")["method"] == "landmark"
    assert "Method" in format_ranking_table("overall")


def test_cone_energy_exact_ray_and_high_aperture(dag_graph_file, tmp_path):
    p = torch.tensor([[0.5, 0.0]], dtype=torch.float64)
    c = torch.tensor([[0.8, 0.0]], dtype=torch.float64)
    assert float(cone_energy(p, c, curvature=1.0, aperture=0.1)) == pytest.approx(0.0, abs=1e-5)
    assert float(cone_energy(c, p, curvature=1.0, aperture=0.1)) > 2.0
    # High aperture K=0.7 stays valid with exact inner boundary radius
    graph_path, _ = dag_graph_file
    opts = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="cones_hi_k", training_method="entailment_cones", geometry="hyperbolic",
        root_node_label=0, embedding_dim=4, curvature=0.05, cone_aperture=0.7, epochs=5,
        learning_rate=0.01, negative_samples=3, batch_size=16, eval_interval=0, write_tsv=False, seed=3,
    )
    train(opts)
    art = load_embedding(output_folder(opts, "hyperbolic") / "embedding.pt", geometry="hyperbolic")
    assert torch.isfinite(art["embeddings"]).all()


def test_masked_negatives_zero_leakage_on_dense_chain():
    # 6-node chain (0->1->2->3->4) + 1 isolated leaf 5: node 2 has 5/6 blocked (only 5 is valid!)
    g = rx.PyDiGraph()
    g.add_nodes_from(range(6))
    g.add_edges_from_no_data([(0, 1), (1, 2), (2, 3), (3, 4)])
    dag = transitive_closure_pairs(GraphEdges(g, directed=True))
    sources = np.full(100, 2, dtype=np.int64)
    negs = _sample_masked_negatives(sources, 6, 8, dag["blocked_sorted"], np.random.default_rng(1))
    assert np.all(negs == 5)


def test_sql_omop_taxonomy_schema_postgres_paramstyle_and_injection_guard():
    # Schema-qualified extraction via stdlib sqlite3 ATTACH (no external DB needed)
    con = sqlite3.connect(":memory:")
    con.execute("ATTACH DATABASE ':memory:' AS vocab")
    con.execute("CREATE TABLE vocab.concept (concept_id INTEGER, vocabulary_id TEXT, standard_concept TEXT, invalid_reason TEXT)")
    con.execute("CREATE TABLE vocab.concept_relationship (concept_id_1 INTEGER, concept_id_2 INTEGER, relationship_id TEXT, invalid_reason TEXT)")
    con.executemany("INSERT INTO vocab.concept VALUES (?, ?, ?, ?)", [(1, "V1", "S", ""), (2, "V1", "S", ""), (3, "V1", "S", "D")])
    con.executemany("INSERT INTO vocab.concept_relationship VALUES (?, ?, ?, ?)", [(2, 1, "Is a", ""), (3, 2, "Is a", "")])
    table, ids, _ = sql_omop_taxonomy(con, root=1, scope="subtree", vocabulary_id="V1", schema="vocab")
    assert set(ids.tolist()) == {1, 2} and set(table.rows()) == {(1, 2)}

    # Rejects unsafe SQL identifiers
    with pytest.raises(ValueError, match="schema"):
        sql_omop_taxonomy(con, root=1, vocabulary_id="V1", schema="vocab; DROP TABLE vocab.concept")
    with pytest.raises(ValueError, match="table"):
        sql_omop_taxonomy(con, root=1, vocabulary_id="V1", concept_table="concept; --")

    # Verify PostgreSQL/psycopg-style %s paramstyle adapter works identically
    class _PgCursor:
        def __init__(self, inner):
            self._inner = inner
        def execute(self, sql, params=()):
            assert "?" not in sql
            self._inner.execute(sql.replace("%s", "?"), params)
        def fetchall(self):
            return self._inner.fetchall()
        def fetchmany(self, n):
            return self._inner.fetchmany(n)
        def close(self):
            self._inner.close()

    class _PgConn:
        def cursor(self):
            return _PgCursor(con.cursor())

    import sys, types
    fake_pg = types.ModuleType("_fake_pg_driver")
    fake_pg.paramstyle = "format"
    sys.modules["_fake_pg_driver"] = fake_pg
    _PgConn.__module__ = "_fake_pg_driver"
    try:
        t_pg, ids_pg, _ = sql_omop_taxonomy(_PgConn(), root=1, scope="subtree", vocabulary_id="V1", schema="vocab")
        assert set(ids_pg.tolist()) == {1, 2} and set(t_pg.rows()) == {(1, 2)}
    finally:
        sys.modules.pop("_fake_pg_driver", None)
        con.close()


@pytest.mark.parametrize("method,geom", [
    ("transitive_sampled", "hyperbolic"),
    ("entailment_cones", "hyperbolic"),
    ("gumbel_boxes", "euclidean"),
])
def test_sota_full_lifecycle_split_refit_and_permute(method, geom, dag_graph_file, tmp_path):
    graph_path, _ = dag_graph_file
    opts = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id=f"sel_{method}", training_method=method, geometry=geom,
        root_node_label=0, embedding_dim=6, curvature=0.05, epochs=6, learning_rate=0.02,
        negative_samples=3, batch_size=16, validation_fraction=0.1, eval_interval=1,
        write_tsv=False, seed=5,
    )
    train(opts)
    sel_dir = output_folder(opts, geom)
    sel_pt = sel_dir / "embedding.pt"
    assert load_embedding(sel_pt, geometry=geom)["embeddings"].shape == (15, 6)
    # Full-graph refit from held-out selection
    train(Args(output_directory=str(tmp_path), experiment_id=f"refit_{method}", graph_file=str(graph_path), refit_from=str(sel_dir)))
    refit_dir = output_folder(replace(opts, experiment_id=f"refit_{method}"), geom)
    refit_rec = json.loads((refit_dir / "training.json").read_text())
    assert refit_rec["training_scope"] == "full_graph_refit"
    # Degree-matched permutation control works seamlessly on exported SOTA artifact and preserves format metadata
    info = permute_embedding(refit_dir / "embedding.pt", tmp_path / f"perm_{method}", matching="degree", graph_file=graph_path, seed=3)
    assert info["rows_observed"] == 14
    perm_art = load_embedding(tmp_path / f"perm_{method}/embedding.pt", geometry=geom)
    if method == "gumbel_boxes":
        assert perm_art["metadata"]["representation_format"] == "gumbel_box_center_log_delta"
    elif method == "entailment_cones":
        assert perm_art["metadata"]["representation_format"] == "hyperbolic_entailment_cone"


def test_controls_string_and_tuple_strata_and_high_lr_warning(dag_graph_file, tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _validate(Args(training_method="gumbel_boxes", geometry="euclidean", embedding_dim=8))
    assert any("Adam" in str(w.message) for w in caught)

    graph_path, _ = dag_graph_file
    opts = Args(graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path), experiment_id="strata_src",
                training_method="random", geometry="euclidean", root_node_label=0, embedding_dim=4, eval_interval=0, write_tsv=False, seed=2)
    train(opts)
    src_pt = output_folder(opts, "euclidean") / "embedding.pt"
    info = permute_embedding(
        src_pt, tmp_path / "perm_str", seed=4, matching="none",
        observed_ids=[1, 2, 3, 4], strata={1: ("hi", "A"), 2: ("hi", "A"), 3: ("lo", "B"), 4: ("lo", "B")},
    )
    assert info["rows_observed"] == 4 and info["changed_vector_fraction"] == 1.0
    perm = np.load(tmp_path / "perm_str/permutation.npy")
    assert {int(perm[1]), int(perm[2])} == {1, 2} and {int(perm[3]), int(perm[4])} == {3, 4}


def test_poincare_distance_zero_diagonal_and_sota_determinism_and_fresh_walk_resume(dag_graph_file, tmp_path, monkeypatch):
    # Exact zero-bias Poincare distance on identical points + matches context.model.pairwise_distance
    from context.model import pairwise_distance
    pts = torch.tensor([[0.0, 0.0], [0.5, 0.2], [-0.4, 0.7]], dtype=torch.float64)
    assert torch.allclose(_poincare_distance(pts, pts, c=0.05), torch.zeros(3, dtype=torch.float64), atol=1e-5)
    assert torch.allclose(_poincare_distance(pts[:2], pts[1:], c=0.05), torch.tensor([pairwise_distance(pts[0:1], pts[1:2], 0.05).item(), pairwise_distance(pts[1:2], pts[2:3], 0.05).item()], dtype=torch.float64), atol=1e-5)

    # Bit-exact CPU determinism for SOTA methods
    graph_path, _ = dag_graph_file
    for m, geom in (("transitive_sampled", "hyperbolic"), ("entailment_cones", "hyperbolic"), ("gumbel_boxes", "euclidean")):
        a1 = Args(graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path), experiment_id=f"det1_{m}",
                  training_method=m, geometry=geom, root_node_label=0, embedding_dim=6, curvature=0.05, epochs=5,
                  learning_rate=0.02, negative_samples=3, batch_size=16, eval_interval=0, write_tsv=False, seed=19, threads=1)
        a2 = replace(a1, experiment_id=f"det2_{m}")
        train(a1)
        train(a2)
        assert torch.equal(load_embedding(output_folder(a1, geom) / "embedding.pt")["embeddings"],
                           load_embedding(output_folder(a2, geom) / "embedding.pt")["embeddings"])

    # Bit-exact interrupted+resumed recovery with walk_fresh_epochs=True
    Word2Vec = pytest.importorskip("gensim.models").Word2Vec
    w1 = Args(graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path), experiment_id="wf_full",
              training_method="deepwalk", geometry="euclidean", root_node_label=0, embedding_dim=4,
              walks_per_node=2, walk_length=6, walk_window=2, walk_epochs=3, walk_fresh_epochs=True,
              checkpoint_interval=1, eval_interval=0, write_tsv=False, seed=11, threads=1)
    train(w1)
    orig = Word2Vec.train
    def stop_ep1(self, *a, **kw):
        if self.context_walk_epoch == 1:
            raise InterruptedError("ep1")
        return orig(self, *a, **kw)
    monkeypatch.setattr(Word2Vec, "train", stop_ep1)
    w2 = replace(w1, experiment_id="wf_res")
    with pytest.raises(InterruptedError):
        train(w2)
    monkeypatch.setattr(Word2Vec, "train", orig)
    train(replace(w2, resume=True))
    assert torch.equal(load_embedding(output_folder(w1, "euclidean") / "embedding.pt")["embeddings"],
                       load_embedding(output_folder(w2, "euclidean") / "embedding.pt")["embeddings"])
