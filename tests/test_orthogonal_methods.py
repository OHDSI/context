"""Comprehensive portable regression tests for refactored PR #10:
- 4 Independent Geometries: `euclidean`, `poincare` (alias `hyperbolic`), `lorentz`, `product` (`--geometry_param`)
- 3-Level Method Hierarchy: 6 Families -> 13 Canonical Parent Methods -> 14 Named Parameter Presets
- Consistent `--param key=value` / `--method_params` / `--list_methods` sub-parameter system
- Geometry x Method orthogonality across contrastive, dual_context, cones, disks, landmark, walks, svd, diffusion, order, autoencoder
- Exact Poincare <-> Lorentz isometry & bit-exact CPU determinism
"""
from __future__ import annotations

import json
import math
from dataclasses import replace

import polars as pl
import pytest
import torch

from context.args import Args
from context.export import load_embedding, to_linear_features
from context.graph import Graph
from context.methods import (
    ALL_METHOD_NAMES,
    CANONICAL_METHOD_NAMES,
    METHOD_FAMILIES,
    METHOD_PRESETS,
    PARENT_METHODS,
    format_methods_table,
    normalize_geometry,
    resolve_method_config,
    resolve_method_spec,
    resolve_product_geometry,
)
from context.model import (
    create_embedding,
    lorentz_logmap0,
    lorentz_pairwise_distance,
    lorentz_to_poincare,
    pairwise_distance,
    poincare_logmap0,
    poincare_to_lorentz,
)
from context.sota import disk_subsumption_margin, lorentz_cone_energy
from context.train import output_folder, train


@pytest.fixture
def rich_dag(tmp_path):
    """20-node multi-parent DAG + synthetic EL++ extra relationships + synonym labels."""
    edges = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5), (2, 5), (2, 6), (3, 6), (3, 7),
        (4, 8), (4, 9), (5, 9), (5, 10), (6, 10), (6, 11), (7, 11), (7, 12),
        (8, 13), (9, 13), (9, 14), (10, 14), (10, 15), (11, 15), (11, 16), (12, 16),
        (13, 17), (14, 17), (14, 18), (15, 18), (15, 19), (16, 19),
    ]
    g = Graph(pl.DataFrame([(p, c, 1) for p, c in edges], schema=["parent", "child", "weight"], orient="row"))
    graph_path = tmp_path / "rich_dag.pkl"
    g.save(graph_path)

    rel_path = tmp_path / "extra_rels.csv"
    rel_rows = ["source,relation,target"]
    for i in range(4, 20):
        rel_rows.append(f"{i},finding_site,{100 + (i % 4)}")
        rel_rows.append(f"{i},associated_morphology,{200 + (i % 3)}")
    rel_rows.extend(["13,due_to,8", "17,due_to,13"])
    rel_path.write_text("\n".join(rel_rows) + "\n")

    syn_path = tmp_path / "synonyms.csv"
    terms = ["root", "thoracic", "cardiac", "vascular", "pulmonary", "inflammatory", "neoplasm", "chronic"]
    syn_rows = ["concept_id,text"]
    for i in range(20):
        t1, t2 = terms[i % len(terms)], terms[(i * 3 + 1) % len(terms)]
        syn_rows.append(f"{i},{t1} {t2} disorder node{i}")
        syn_rows.append(f"{i},clinical {t1} finding")
    syn_path.write_text("\n".join(syn_rows) + "\n")

    return graph_path, rel_path, syn_path


def test_orthogonal_hierarchy_registry_and_list_methods(capsys):
    assert len(METHOD_FAMILIES) == 6
    assert len(PARENT_METHODS) == 13
    assert len(CANONICAL_METHOD_NAMES) == 13
    assert len(METHOD_PRESETS) == 14
    assert len(ALL_METHOD_NAMES) == 19
    assert normalize_geometry("poincare") == "hyperbolic"
    assert normalize_geometry("hyperbolic") == "hyperbolic"

    # Completeness invariant: Poincare ('hyperbolic') retained alongside Lorentz, Euclidean, Product
    for m in ("contrastive", "dual_context", "landmark"):
        assert set(("euclidean", "hyperbolic", "lorentz", "product")).issubset(PARENT_METHODS[m].geometries)
    assert set(("hyperbolic", "lorentz")).issubset(PARENT_METHODS["cones"].geometries)
    assert set(("euclidean", "hyperbolic", "lorentz")).issubset(PARENT_METHODS["disks"].geometries)

    table = format_methods_table()
    for fam in METHOD_FAMILIES:
        assert fam.upper() in table
    for pname in CANONICAL_METHOD_NAMES:
        assert pname in table
    for prname in METHOD_PRESETS:
        assert prname in table

    assert train(Args(list_methods=True)) == []
    out = capsys.readouterr().out
    assert "4 INDEPENDENT GEOMETRIES" in out and "6 FAMILIES" in out


def test_unified_params_presets_and_independent_product_geometry_parser():
    # Preset resolution: deepwalk -> walks(p=1,q=1); node2vec -> walks(p=1,q=0.5,ns)
    dw_spec, dw_pre = resolve_method_spec("deepwalk")
    assert dw_spec.name == "walks" and dw_pre is not None
    dw_cfg = resolve_method_config(Args(training_method="deepwalk"))
    n2v_cfg = resolve_method_config(Args(training_method="node2vec"))
    assert dw_cfg.return_p == 1.0 and dw_cfg.inout_q == 1.0 and dw_cfg.objective == "auto"
    assert n2v_cfg.inout_q == 0.5 and n2v_cfg.objective == "ns"

    # Precedence: defaults < preset < legacy flag < method_params < --param
    cfg = resolve_method_config(
        Args(
            training_method="cones",
            cone_aperture=0.2,
            method_params='{"aperture": 0.3, "stress_weight": 0.7}',
            param=["aperture=0.4", "init-mode=landmark", "riemannian_grad=false"],
        )
    )
    assert cfg.aperture == pytest.approx(0.4)
    assert cfg.stress_weight == pytest.approx(0.7)
    assert cfg.init_mode == "landmark" and cfg.riemannian_grad is False

    # Independent compact `--geometry_param blocks=...` syntax accepts poincare + lorentz + euclidean!
    slices, geoms, curvs, weights = resolve_product_geometry(
        Args(
            geometry="product",
            embedding_dim=12,
            geometry_param=["blocks=poincare:4@0.05*1.0,lorentz:6@0.2*0.8,euclidean:2*0.5"],
        )
    )
    assert slices == [(0, 4), (4, 10), (10, 12)]
    assert geoms == ["hyperbolic", "lorentz", "euclidean"]
    assert curvs == [0.05, 0.2, 0.0]
    assert weights == [1.0, 0.8, 0.5]

    # Strict validation rejects typos and invalid bounds
    with pytest.raises(ValueError, match="Unknown sub-parameter"):
        resolve_method_config(Args(training_method="dual_context", param=["nonexistent_key=1"]))
    with pytest.raises(ValueError, match="Unknown --geometry_param"):
        resolve_product_geometry(Args(geometry="product", embedding_dim=8, geometry_param=["bogus=1"]))
    with pytest.raises(ValueError, match="Unknown geometry"):
        normalize_geometry("hyperbolic_disk")


@pytest.mark.parametrize("c", [0.05, 0.25, 1.0])
def test_poincare_lorentz_exact_isometry_logmaps_and_3geom_disks(c):
    torch.manual_seed(11)
    x_p = torch.randn(10, 6, dtype=torch.float64) * (0.15 / math.sqrt(c))
    x_l = poincare_to_lorentz(x_p, curvature=c)
    torch.testing.assert_close(lorentz_to_poincare(x_l, curvature=c), x_p, rtol=1e-5, atol=1e-5)

    m_p = create_embedding(10, 6, "poincare", c, None, 1.0)
    m_l = create_embedding(10, 6, "lorentz", c, None, 1.0)
    assert m_p.geometry == "hyperbolic" and m_l.geometry == "lorentz"
    with torch.no_grad():
        m_p.coordinates().copy_(x_p.float())
        m_l.coordinates().copy_(x_l.float())
    d_p = pairwise_distance(m_p.coordinates(), m_p.coordinates(), curvature=c, geometry="poincare")
    d_l = lorentz_pairwise_distance(m_l.coordinates(), m_l.coordinates(), curvature=c)
    torch.testing.assert_close(d_p, d_l, rtol=2e-4, atol=2e-4)

    # Exact vector-for-vector isometric agreement between Poincare and Lorentz logmap0!
    t_p = poincare_logmap0(x_p, curvature=c)
    t_l = lorentz_logmap0(x_l, curvature=c)
    torch.testing.assert_close(t_p, t_l, rtol=1e-5, atol=1e-5)

    # MERU Lorentz cone asymmetry
    parent_l = torch.tensor([[0.8, 0.0, 0.0, 0.0]], dtype=torch.float64) / math.sqrt(c)
    child_l = torch.tensor([[2.2, 0.0, 0.0, 0.0]], dtype=torch.float64) / math.sqrt(c)
    assert float(lorentz_cone_energy(parent_l, child_l, curvature=c, aperture=0.1)) == pytest.approx(0.0, abs=1e-5)
    assert float(lorentz_cone_energy(child_l, parent_l, curvature=c, aperture=0.1)) > 1.0

    # Ball / Disk subsumption margin works cleanly in ALL 3 geometries (euclidean, poincare, lorentz)!
    for g in ("euclidean", "poincare", "lorentz"):
        dp = torch.tensor([[0.0, 0.0, 0.0, 4.0]])
        dc = torch.tensor([[0.2, 0.0, 0.0, 1.0]])
        assert float(disk_subsumption_margin(dp, dc, curvature=c, geometry=g)) > 0.0
        assert float(disk_subsumption_margin(dc, dp, curvature=c, geometry=g)) < 0.0


@pytest.mark.parametrize(
    "method,geometry,gparams,mparams",
    [
        # Contrastive (direct & transitive) across ALL 4 independent geometries!
        ("contrastive", "euclidean", [], ["pairs=direct", "temperature=0.3"]),
        ("contrastive", "poincare", [], ["pairs=direct", "temperature=0.3"]),
        ("contrastive", "lorentz", [], ["pairs=direct", "temperature=0.3", "hard_negative_fraction=0.5"]),
        ("contrastive", "product", ["blocks=poincare:4@0.05,lorentz:4@0.05,euclidean:4"], ["pairs=direct", "temperature=0.3"]),
        ("contrastive", "poincare", [], ["pairs=transitive", "hop_weighting=inverse", "stress_weight=0.4", "landmarks=8"]),
        ("contrastive", "lorentz", [], ["pairs=transitive", "hop_weighting=inverse", "init_mode=landmark", "landmarks=8"]),
        ("contrastive", "product", ["blocks=poincare:4@0.05,lorentz:4@0.05,euclidean:4"], ["pairs=transitive", "stress_weight=0.5", "landmarks=8"]),
        # Dual-Context across ALL 4 independent geometries + optional disk radius!
        ("dual_context", "euclidean", [], ["landmarks=8", "stress_weight=0.8", "depth_weight=0.4"]),
        ("dual_context", "poincare", [], ["landmarks=8", "stress_weight=0.5", "depth_weight=0.3"]),
        ("dual_context", "lorentz", [], ["landmarks=8", "disk_weight=0.5"]),
        ("dual_context", "product", ["blocks=poincare:4@0.05,lorentz:4@0.05,euclidean:4"], ["landmarks=8", "stress_weight=0.5"]),
        # Cones in Poincare (Ganea) & Lorentz (MERU)
        ("cones", "poincare", [], ["init_mode=landmark", "landmarks=8"]),
        ("cones", "lorentz", [], ["init_mode=landmark", "landmarks=8", "stress_weight=0.5"]),
        # Disks in ALL 3 compatible geometries: Euclidean (ELEm), Poincare, Lorentz (Suzuki 2019)!
        ("disks", "euclidean", [], ["landmarks=8", "init_mode=landmark"]),
        ("disks", "poincare", [], ["landmarks=8", "init_mode=landmark"]),
        ("disks", "lorentz", [], ["landmarks=8", "init_mode=landmark"]),
        # Landmark across ALL 4 geometries (including Product + Hydra+ refinement!)
        ("landmark", "poincare", [], ["landmarks=8", "refine_epochs=0"]),
        ("landmark", "lorentz", [], ["landmarks=8", "refine_epochs=4"]),
        ("landmark", "product", ["blocks=poincare:4@0.05,lorentz:4@0.05,euclidean:4"], ["landmarks=8", "refine_epochs=4"]),
    ],
)
def test_orthogonal_geometry_x_method_end_to_end_and_cpu_determinism(rich_dag, tmp_path, method, geometry, gparams, mparams):
    graph_path, _, _ = rich_dag
    is_direct = method == "contrastive" and "pairs=direct" in mparams
    base = Args(
        graph_file=str(graph_path),
        graph_id="full",
        output_directory=str(tmp_path),
        experiment_id="run1",
        training_method=method,
        geometry=geometry,
        geometry_param=gparams,
        root_node_label=0 if (is_direct or method == "landmark") else None,
        embedding_dim=12,
        curvature=0.05,
        epochs=4,
        learning_rate=0.02,
        optimizer="adam",
        burn_in=False,
        batch_size=32,
        negative_samples=4,
        eval_interval=4 if is_direct else 1,
        write_tsv=False,
        seed=19,
        device="cpu",
        param=mparams,
    )
    recs = train(base)
    assert isinstance(recs, list) and len(recs) >= 1
    folder1 = output_folder(base, geometry)
    art1 = load_embedding(folder1 / "embedding.pt", geometry=geometry)
    assert art1["embeddings"].shape == (20, 12)
    assert torch.isfinite(art1["embeddings"]).all()

    meta = json.loads((folder1 / "embedding.json").read_text())
    assert meta["parent_method"] == resolve_method_spec(method)[0].name
    assert meta["method_family"] in METHOD_FAMILIES
    assert meta["effective_rank"] > 0.0
    assert 0.0 <= meta["exact_collision_frac"] <= 1.0
    if method == "disks" or "disk_weight=0.5" in mparams:
        assert meta["representation_format"] == "disk_center_plus_radius"
        assert (art1["embeddings"][:, -1] > 0).all()

    # Downstream linear features work for EVERY geometry & representation format!
    feats = to_linear_features(art1)
    assert feats.shape == (20, 12) and torch.isfinite(feats).all()

    # Bit-exact CPU determinism across independent runs
    run2 = replace(base, experiment_id="run2")
    train(run2)
    art2 = load_embedding(output_folder(run2, geometry) / "embedding.pt", geometry=geometry)
    assert torch.equal(art1["embeddings"], art2["embeddings"])


def test_parent_methods_match_named_presets_and_multi_relational_fusion(rich_dag, tmp_path):
    graph_path, rel_path, syn_path = rich_dag

    # 1. Parent `svd` reproduces `ic_tc_svd`, `adjacency_svd(normalize=true)`, `hope(katz)`, `hope(strap_ppr)`!
    for parent_p, preset_name, preset_p in (
        (["matrix=ic_tc", "svd_iterations=2"], "ic_tc_svd", []),
        (["matrix=adjacency", "normalize=true"], "adjacency_svd", ["normalize=true"]),
        (["matrix=ppr", "ppr_alpha=0.25"], "hope", ["mode=strap_ppr", "ppr_alpha=0.25"]),
    ):
        a1 = Args(graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
                  experiment_id=f"p_{preset_name}", training_method="svd", geometry="euclidean",
                  embedding_dim=12, eval_interval=1, write_tsv=False, seed=7, device="cpu", param=parent_p)
        a2 = replace(a1, experiment_id=f"pr_{preset_name}", training_method=preset_name, param=preset_p)
        train(a1)
        train(a2)
        t1 = load_embedding(output_folder(a1, "euclidean") / "embedding.pt")["embeddings"]
        t2 = load_embedding(output_folder(a2, "euclidean") / "embedding.pt")["embeddings"]
        assert torch.equal(t1, t2)

    # 2. Parent `diffusion` reproduces `fastrp` (geometric) & `ancestor`!
    for mode, preset_name, extra in (
        ("fastrp", "fastrp", ["hop_weighting=geometric", "per_hop_normalize=true", "identity_mix=0.25"]),
        ("ancestor", "ancestor", ["mix=0.6", "decay=0.4"]),
    ):
        a1 = Args(graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
                  experiment_id=f"d_{preset_name}", training_method="diffusion", geometry="euclidean",
                  embedding_dim=12, eval_interval=1, write_tsv=False, seed=7, device="cpu", param=[f"mode={mode}", *extra])
        a2 = replace(a1, experiment_id=f"dr_{preset_name}", training_method=preset_name, param=extra)
        train(a1)
        train(a2)
        assert torch.equal(
            load_embedding(output_folder(a1, "euclidean") / "embedding.pt")["embeddings"],
            load_embedding(output_folder(a2, "euclidean") / "embedding.pt")["embeddings"],
        )

    # 3. Parent `order` (`vendrov`) & `autoencoder` (`cosine_infonce`) deterministic
    for m, extra in (
        ("order", ["mode=vendrov", "epochs=5"]),
        ("autoencoder", ["decoder=cosine_infonce", "epochs=5"]),
    ):
        a1 = Args(graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
                  experiment_id=f"{m}_1", training_method=m, geometry="euclidean",
                  embedding_dim=12, eval_interval=1, write_tsv=False, seed=9, device="cpu", param=extra)
        a2 = replace(a1, experiment_id=f"{m}_2")
        train(a1)
        train(a2)
        assert torch.equal(
            load_embedding(output_folder(a1, "euclidean") / "embedding.pt")["embeddings"],
            load_embedding(output_folder(a2, "euclidean") / "embedding.pt")["embeddings"],
        )

    # 4. Multi-relational EL++ + Lexical fusion across dual_context, boxes (Box²EL), contrastive(product), walks (OWL2Vec*)
    dc_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="dc_elpp_lex", training_method="dual_context", geometry="euclidean",
        embedding_dim=12, epochs=4, learning_rate=0.025, batch_size=32, negative_samples=4,
        eval_interval=1, write_tsv=False, seed=7, device="cpu",
        extra_relationships=str(rel_path), synonyms_file=str(syn_path),
        param=["landmarks=8"],
    )
    train(dc_args)
    dc_meta = json.loads((output_folder(dc_args, "euclidean") / "training.json").read_text())
    assert dc_meta["has_extra_relations"] is True and dc_meta["has_lexical_tokens"] is True

    # Modified extra_relationships invalidates cached resume
    rel_path2 = tmp_path / "extra_rels_v2.csv"
    rel_path2.write_text(rel_path.read_text() + "19,finding_site,101\n")
    with pytest.raises(ValueError, match="No saved run matches"):
        train(replace(dc_args, extra_relationships=str(rel_path2), resume=True))

    box_args = replace(dc_args, experiment_id="box2el", training_method="boxes", synonyms_file=None,
                       param=["center_metric_weight=0.5", "stress_weight=0.4", "landmarks=8"])
    train(box_args)
    assert json.loads((output_folder(box_args, "euclidean") / "training.json").read_text())["has_extra_relations"] is True

    pytest.importorskip("gensim")
    owl_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="owl2vec", training_method="walks", geometry="euclidean",
        embedding_dim=12, eval_interval=1, write_tsv=False, seed=7, threads=1, device="cpu",
        extra_relationships=str(rel_path), synonyms_file=str(syn_path),
        param=["walks_per_node=2", "walk_length=8", "window=3", "epochs=2", "degree_penalty=0.5", "subsample=0.001"],
    )
    train(owl_args)
    owl_meta = json.loads((output_folder(owl_args, "euclidean") / "training.json").read_text())
    assert owl_meta["has_extra_relations"] is True and owl_meta["has_lexical_tokens"] is True and "OWL2Vec" in owl_meta["algorithm"]


@pytest.mark.parametrize(
    "method,geometry,gparams,mparams",
    [
        ("dual_context", "lorentz", [], ["landmarks=6"]),
        ("disks", "poincare", [], ["landmarks=6"]),
        ("contrastive", "product", ["blocks=lorentz@0.05,euclidean"], ["pairs=transitive", "landmarks=6"]),
        ("svd", "euclidean", [], ["matrix=ic_tc"]),
    ],
)
def test_held_out_split_and_refit_orthogonal_methods(rich_dag, tmp_path, method, geometry, gparams, mparams):
    graph_path, _, _ = rich_dag
    sel_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="sel", training_method=method, geometry=geometry, geometry_param=gparams,
        embedding_dim=10, curvature=0.05, epochs=3, learning_rate=0.02, batch_size=32,
        negative_samples=4, validation_fraction=0.08, split_policy="preserve_degrees",
        retrieval_direction="parents", eval_interval=1, write_tsv=False, seed=5, device="cpu",
        param=mparams,
    )
    train(sel_args)
    sel_folder = output_folder(sel_args, geometry)
    summary = json.loads((sel_folder / "training.json").read_text())
    assert summary["test"]["queries"] > 0 and math.isfinite(summary["best_validation_ap"])

    train(Args(output_directory=str(tmp_path), experiment_id="refit", graph_file=str(graph_path), refit_from=str(sel_folder)))
    refit_folder = output_folder(replace(sel_args, experiment_id="refit"), geometry)
    refit_summary = json.loads((refit_folder / "training.json").read_text())
    assert refit_summary["training_scope"] == "full_graph_refit"
    assert refit_summary["training_edges"] == refit_summary["graph_edges"]


def test_audit_controls_preserve_product_blocks_and_disk_radius(rich_dag, tmp_path):
    """Audit regression: permute_embedding must preserve product block specs and disk representation format."""
    from context.controls import permute_embedding

    graph_path, _, _ = rich_dag
    # Product manifold permutation control
    p_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="prod_ctrl", training_method="contrastive", geometry="product",
        geometry_param=["blocks=poincare:4@0.05,lorentz:4@0.05,euclidean:4"],
        param=["pairs=transitive", "landmarks=8"], embedding_dim=12, epochs=2,
        learning_rate=0.02, batch_size=32, negative_samples=4, eval_interval=1, write_tsv=False, seed=7,
    )
    train(p_args)
    src_p = output_folder(p_args, "product") / "embedding.pt"
    permute_embedding(src_p, tmp_path / "perm_prod", matching="degree", graph_file=graph_path, seed=11)
    art_p = load_embedding(tmp_path / "perm_prod/embedding.pt", geometry="product")
    assert art_p["metadata"]["block_geoms"] == ["hyperbolic", "lorentz", "euclidean"]
    assert art_p["metadata"]["block_slices"] == [[0, 4], [4, 8], [8, 12]]
    assert to_linear_features(art_p).shape == (20, 12)

    # Disks permutation control
    d_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="disk_ctrl", training_method="disks", geometry="poincare",
        param=["landmarks=8"], embedding_dim=12, curvature=0.05, epochs=2,
        learning_rate=0.02, batch_size=32, negative_samples=4, eval_interval=1, write_tsv=False, seed=7,
    )
    train(d_args)
    src_d = output_folder(d_args, "poincare") / "embedding.pt"
    permute_embedding(src_d, tmp_path / "perm_disk", matching="degree", graph_file=graph_path, seed=11)
    art_d = load_embedding(tmp_path / "perm_disk/embedding.pt", geometry="poincare")
    assert art_d["metadata"]["representation_format"] == "disk_center_plus_radius"
    assert (art_d["embeddings"][:, -1] > 0).all()
    assert to_linear_features(art_d).shape == (20, 12)


def test_audit_anchored_root_disk_export_and_checkpoint_roundtrip(tmp_path):
    """Audit regression: anchored-root disk models zero center coords while keeping strictly positive radii."""
    from context.export import export_embedding, load_model, save_checkpoint

    model = create_embedding(6, 5, "poincare", curvature=0.05, root_concept_index=0, has_radius_column=True)
    with torch.no_grad():
        model.coordinates().fill_(0.1)
        model.coordinates()[0, :-1].zero_()
        model.coordinates()[:, -1] = torch.tensor([3.0, 2.0, 1.5, 1.0, 0.8, 0.5])
    export_embedding(
        tmp_path, model, list(range(6)), [str(i) for i in range(6)], 1,
        graph_root_index=0, provenance={"representation_format": "disk_center_plus_radius"}, write_tsv=False,
    )
    art = load_embedding(tmp_path / "embedding.pt", geometry="poincare")
    assert art["metadata"]["root_index"] == 0
    assert float(art["embeddings"][0, -1]) == pytest.approx(3.0)
    assert torch.count_nonzero(art["embeddings"][0, :-1]) == 0

    ckpt = tmp_path / "disk_ckpt.pt"
    save_checkpoint(ckpt, model, Args(), 1, [0.5])
    loaded = load_model(ckpt)
    assert loaded.has_radius_column is True


def test_audit_comma_joined_params_and_direct_contrastive_guards(rich_dag, tmp_path):
    """Audit regression: comma-joined --param works alongside blocks=a,b,c; direct contrastive guards multi-hop params."""
    graph_path, _, _ = rich_dag
    cfg = resolve_method_config(
        Args(training_method="cones", param=["aperture=0.15,init_mode=landmark,landmarks=8,riemannian_grad=false"])
    )
    assert cfg.aperture == pytest.approx(0.15) and cfg.init_mode == "landmark" and cfg.landmarks == 8 and cfg.riemannian_grad is False

    # Comma-valued geometry_param blocks remains intact while combining with other keys
    slices, geoms, curvs, _ = resolve_product_geometry(
        Args(geometry="product", embedding_dim=12, geometry_param=["blocks=poincare:4@0.05,lorentz:4@0.05,euclidean:4"])
    )
    assert slices == [(0, 4), (4, 8), (8, 12)] and geoms == ["hyperbolic", "lorentz", "euclidean"]

    # Direct contrastive rejects multi-hop-only options instead of silently ignoring them
    with pytest.raises(ValueError, match="pairs=transitive"):
        train(Args(
            graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
            experiment_id="bad_direct", training_method="contrastive", geometry="lorentz",
            param=["pairs=direct,stress_weight=0.5"], embedding_dim=8, epochs=2, learning_rate=0.02,
        ))

    # Direct contrastive supports init_mode=landmark cleanly
    ok_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="direct_lm_init", training_method="contrastive", geometry="lorentz",
        param=["pairs=direct,init_mode=landmark,landmarks=8"], embedding_dim=8, curvature=0.05,
        epochs=2, learning_rate=0.02, optimizer="adam", burn_in=False, batch_size=32,
        negative_samples=4, eval_interval=2, write_tsv=False, seed=7,
    )
    train(ok_args)
    assert load_embedding(output_folder(ok_args, "lorentz") / "embedding.pt")["embeddings"].shape == (20, 8)


@pytest.mark.parametrize("c", [0.05, 0.25, 1.0])
def test_audit_lorentz_poincare_cone_energy_exact_isometry(c):
    """Audit regression: cancellation-free lorentz_cone_energy equals Ganea 2018 cone_energy under exact isometry."""
    from context.sota import cone_energy

    torch.manual_seed(42)
    xp = torch.randn(16, 6, dtype=torch.float64) * (0.18 / math.sqrt(c))
    xc = torch.randn(16, 6, dtype=torch.float64) * (0.28 / math.sqrt(c))
    # Keep norms above cone inner radius
    xp = xp / torch.linalg.vector_norm(xp, dim=-1, keepdim=True) * (0.35 / math.sqrt(c))
    xc = xc / torch.linalg.vector_norm(xc, dim=-1, keepdim=True) * (0.65 / math.sqrt(c))
    ep_p = cone_energy(xp, xc, curvature=c, aperture=0.1)
    ep_l = lorentz_cone_energy(poincare_to_lorentz(xp, curvature=c), poincare_to_lorentz(xc, curvature=c), curvature=c, aperture=0.1)
    torch.testing.assert_close(ep_p, ep_l, rtol=1e-4, atol=1e-4)


def test_audit_cones_init_embedding_cross_curvature_and_row_alignment(rich_dag, tmp_path):
    """Audit regression: cones --init_embedding converts curvature cleanly and aligns permuted concept_ids."""
    from context.export import export_embedding

    graph_path, _, _ = rich_dag
    # Create a Poincare c=0.05 warm-start with REVERSED concept_ids order
    m_src = create_embedding(20, 8, "poincare", curvature=0.05, root_concept_index=None)
    with torch.no_grad():
        torch.manual_seed(3)
        m_src.coordinates().uniform_(-0.2, 0.2)
    src_dir = tmp_path / "src_init"
    src_dir.mkdir()
    rev_ids = list(reversed(range(20)))
    export_embedding(src_dir, m_src, rev_ids, [str(i) for i in rev_ids], 1, write_tsv=False)

    # Warm-start Lorentz cones at a DIFFERENT curvature c=0.25 from the reversed-ID Poincare c=0.05 artifact!
    c_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="cones_cross_c", training_method="cones", geometry="lorentz",
        init_embedding=str(src_dir / "embedding.pt"), embedding_dim=8, curvature=0.25,
        epochs=2, learning_rate=0.02, batch_size=32, negative_samples=4, eval_interval=1, write_tsv=False, seed=9,
    )
    train(c_args)
    art = load_embedding(output_folder(c_args, "lorentz") / "embedding.pt", geometry="lorentz")
    assert torch.isfinite(art["embeddings"]).all()


def test_audit_tsv_inch_quotes_and_omop_is_a_dedup(tmp_path):
    """Audit regression: TSV auxiliary readers handle unescaped quotes and skip OMOP Is a/Subsumes backbone rows."""
    from context.relations import load_extra_relationships, load_lexical_tokens

    syn_tsv = tmp_path / "synonyms.tsv"
    syn_tsv.write_text('concept_id\tconcept_name\n1\t3" needle gauge injury\n2\tType "A" viral syndrome\n1\tneedle gauge finding\n2\tviral syndrome acute\n')
    lex = load_lexical_tokens(syn_tsv, [1, 2], min_count=1)
    assert lex is not None and len(lex["pairs"]) >= 4

    rel_tsv = tmp_path / "concept_rel.tsv"
    rel_tsv.write_text("concept_id_1\trelationship_id\tconcept_id_2\n1\tIs a\t2\n2\tSubsumes\t1\n1\tFinding site\t999\n2\tFinding site\t999\n")
    rels = load_extra_relationships(rel_tsv, [1, 2], seed=1)
    assert rels is not None
    assert rels["role_names"] == ["Finding site"]
    assert len(rels["triples"]) == 2


def test_audit_high_curvature_product_dual_context_and_svd_preset_equivalence(rich_dag, tmp_path):
    """Audit regression: high-curvature Poincare product dual_context stays inside ball; svd(ic_tc) == ic_tc_svd."""
    graph_path, _, _ = rich_dag
    # Pure high-curvature Poincare product blocks in dual_context (previously pushed ||x|| -> 4.2 into ball wall!)
    dc_prod = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="dc_prod_highc", training_method="dual_context", geometry="product",
        geometry_param=["blocks=poincare:6@1.0,poincare:6@1.0"],
        param=["landmarks=8,depth_weight=1.0,stress_weight=0.8"],
        embedding_dim=12, epochs=4, learning_rate=0.025, batch_size=32, negative_samples=4,
        eval_interval=1, write_tsv=False, seed=7,
    )
    train(dc_prod)
    art = load_embedding(output_folder(dc_prod, "product") / "embedding.pt", geometry="product")
    pts = art["embeddings"]
    assert (pts[:, :6].square().sum(-1) < 1.0).all()
    assert (pts[:, 6:].square().sum(-1) < 1.0).all()

    # Exact bit-for-bit equivalence: parent `svd --param matrix=ic_tc` == preset `ic_tc_svd`
    a_par = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="svd_par", training_method="svd", geometry="euclidean",
        param=["matrix=ic_tc"], embedding_dim=8, eval_interval=1, write_tsv=False, seed=5,
    )
    a_pre = replace(a_par, experiment_id="svd_pre", training_method="ic_tc_svd", param=[])
    train(a_par)
    train(a_pre)
    e_par = load_embedding(output_folder(a_par, "euclidean") / "embedding.pt")["embeddings"]
    e_pre = load_embedding(output_folder(a_pre, "euclidean") / "embedding.pt")["embeddings"]
    torch.testing.assert_close(e_par, e_pre, rtol=0.0, atol=0.0)


def test_audit_panel_extra_relations_and_hydra_product_jitter(rich_dag, tmp_path):
    """Audit regression: landmark Hydra+ with hard negatives & jitter on product stays inside ball; panel accepts extras."""
    from context.panel import prepare

    graph_path, rel_path, syn_path = rich_dag
    lm_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="lm_prod_hneg", training_method="landmark", geometry="product",
        geometry_param=["blocks=poincare:6@1.0,lorentz:6@0.05"],
        param=["landmarks=8,refine_epochs=4,hard_negative_fraction=0.5,jitter=0.25"],
        embedding_dim=12, batch_size=32, negative_samples=4, eval_interval=1, write_tsv=False, seed=7,
    )
    train(lm_args)
    art = load_embedding(output_folder(lm_args, "product") / "embedding.pt", geometry="product")
    assert (art["embeddings"][:, :6].square().sum(-1) < 1.0).all()

    # Mini 2-arm panel forwarding extra_relationships & synonyms_file cleanly
    tpl = tmp_path / "mini_panel.json"
    tpl.write_text(json.dumps({
        "schema": "context-representation-panel/1",
        "shared": {"graph_id": "full", "root_node_label": None, "directed": False, "embedding_dim": 8,
                   "seed": 7, "eval_interval": 1, "write_tsv": False, "device": "cpu"},
        "arms": [
            {"name": "dc", "settings": {"training_method": "dual_context", "geometry": "euclidean",
                                        "epochs": 2, "learning_rate": 0.02, "batch_size": 32, "negative_samples": 4,
                                        "param": ["landmarks=8"]}},
            {"name": "prod", "settings": {"training_method": "contrastive", "geometry": "product",
                                          "geometry_param": ["blocks=poincare:4@0.05,euclidean:4"],
                                          "epochs": 2, "learning_rate": 0.02, "batch_size": 32, "negative_samples": 4,
                                          "param": ["pairs=transitive", "landmarks=8"]}},
        ],
        "permutations": [{"arm": "prod", "matching": "degree", "seed": 11}],
    }))
    res = prepare(template=tpl, graph=graph_path, output=tmp_path / "panel_extra",
                  extra_relationships=rel_path, synonyms_file=syn_path)
    assert "extra_relationships_sha256" in res and "synonyms_file_sha256" in res
    assert len(res["controls"]) == 1
    perm_art = load_embedding(tmp_path / "panel_extra" / res["controls"][0]["path"], geometry="product")
    assert perm_art["metadata"]["block_geoms"] == ["hyperbolic", "euclidean"]


def test_audit2_verified_paper_references_and_provenance(rich_dag, tmp_path):
    """Audit #2: verified paper references are accurate per geometry/config, exported in JSON, and validated in ranking."""
    from context.methods import PAPER_REFERENCES, PARENT_METHODS, format_methods_table, method_references, resolve_method_config
    from context.ranking import METHOD_CATALOG, rank_methods
    from context.train import _validate

    # Every PAPER_REFERENCES entry is complete and uses https
    assert len(PAPER_REFERENCES) >= 25
    for key, ref in PAPER_REFERENCES.items():
        assert ref.key == key
        assert ref.authors and ref.title and ref.venue and ref.year >= 1940
        assert ref.url.startswith("https://")

    # Geometry- and mode-exact reference selection
    cone_p = {r.key for r in method_references("cones", "poincare")}
    assert cone_p == {"ganea2018cones", "nickel2017poincare"}
    cone_l = {r.key for r in method_references("cones", "lorentz")}
    assert cone_l == {"desai2023meru", "ganea2018cones", "nickel2018lorentz"}

    disk_e = {r.key for r in method_references("disks", "euclidean")}
    assert disk_e == {"kulmanov2019elem"}
    disk_l = {r.key for r in method_references("disks", "lorentz")}
    assert disk_l == {"suzuki2019disks", "nickel2018lorentz"}

    svd_ic = {r.key for r in method_references("svd", "euclidean", config=resolve_method_config(Args(training_method="svd", geometry="euclidean", param=["matrix=ic_tc"])))}
    assert svd_ic == {"sanchez2011ic", "halko2011rsvd"}
    svd_ppr = {r.key for r in method_references("svd", "euclidean", config=resolve_method_config(Args(training_method="svd", geometry="euclidean", param=["matrix=ppr"])))}
    assert svd_ppr == {"yin2019strap", "halko2011rsvd"}

    anc_refs = method_references("diffusion", "euclidean", config=resolve_method_config(Args(training_method="diffusion", geometry="euclidean", param=["mode=ancestor"])))
    assert anc_refs == ()
    frp_refs = {r.key for r in method_references("diffusion", "euclidean", config=resolve_method_config(Args(training_method="diffusion", geometry="euclidean", param=["mode=fastrp"])))}
    assert frp_refs == {"chen2019fastrp"}

    ord_lin = {r.key for r in method_references("order", "euclidean", config=resolve_method_config(Args(training_method="order", geometry="euclidean", param=["mode=linext"])))}
    assert ord_lin == {"dushnik1941order"}
    ord_ven = {r.key for r in method_references("order", "euclidean", config=resolve_method_config(Args(training_method="order", geometry="euclidean", param=["mode=vendrov"])))}
    assert ord_ven == {"vendrov2016order"}

    dc_disk = {r.key for r in method_references(
        "dual_context", "lorentz",
        config=resolve_method_config(Args(training_method="dual_context", geometry="lorentz", param=["disk_weight=0.5"])),
        has_extra_relations=True,
    )}
    assert {"edera2022anc2vec", "sanchez2011ic", "chen2021owl2vec", "suzuki2019disks", "nickel2018lorentz"} == dc_disk

    # Every canonical parent has references or explicit provenance_note; --list_methods prints both
    table = format_methods_table()
    for name, spec in PARENT_METHODS.items():
        assert spec.references or spec.provenance_note, f"{name} missing citation/origin"
    assert "origin:  OHDSI/context composite" in table
    assert "papers:" in table

    # Every ranking.METHOD_CATALOG entry validates cleanly and includes structured references
    for row in METHOD_CATALOG:
        _validate(Args(**row["recommended_args"]))
    ranked = rank_methods("overall")
    by_pair = {(r["method"], r["geometry"]): r for r in ranked}
    assert by_pair[("ancestor", "euclidean")]["references"] == []
    assert by_pair[("random", "euclidean")]["references"] == []
    assert any(ref["key"] == "desai2023meru" for ref in by_pair[("entailment_cones", "lorentz")]["references"])
    assert all(ref["key"] != "desai2023meru" for ref in by_pair[("entailment_cones", "hyperbolic")]["references"])

    # Exported embedding.json & training.json record run-exact references
    graph_path, rel_path, _ = rich_dag
    args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="ref_export", training_method="dual_context", geometry="lorentz",
        extra_relationships=str(rel_path), param=["disk_weight=0.5,landmarks=8"],
        embedding_dim=8, epochs=2, learning_rate=0.02, batch_size=32, negative_samples=4,
        eval_interval=0, write_tsv=False, seed=7,
    )
    train(args)
    folder = output_folder(args, "lorentz")
    art = load_embedding(folder / "embedding.pt", geometry="lorentz")
    ref_keys = {r["key"] for r in art["metadata"]["references"]}
    assert {"edera2022anc2vec", "sanchez2011ic", "chen2021owl2vec", "suzuki2019disks", "nickel2018lorentz"} == ref_keys
    tr_json = json.loads((folder / "training.json").read_text())
    assert {r["key"] for r in tr_json["references"]} == ref_keys


def test_audit2_walks_hs_with_isolates_and_validation_split(tmp_path):
    """Audit #2 regression: DeepWalk (hs=1) must not scramble Huffman codes or deadlock Gensim on isolates/val splits."""
    edges = tmp_path / "e.csv"
    edges.write_text(
        "parent,child\nr,a\nr,b\nr,c\na,a1\na,a2\nb,b1\nb,b2\nc,c1\n"
        "a1,ab\nb1,ab\na2,ac\nc1,ac\nab,l1\nac,l2\nb2,l1\nc1,l2\n"
    )
    nodes = tmp_path / "n.csv"
    nodes.write_text(
        "id,label\nr,Root\na,A\nb,B\nc,C\na1,A1\na2,A2\nb1,B1\nb2,B2\nc1,C1\nab,AB\nac,AC\nl1,L1\nl2,L2\n"
        "iso1,Isolate1\niso2,Isolate2\n"
    )
    args = Args(
        edges=str(edges), nodes=str(nodes), output_directory=str(tmp_path), experiment_id="walks_val_iso",
        training_method="walks", geometry="euclidean", embedding_dim=8,
        param=["walks_per_node=2,walk_length=4,window=2,epochs=2,objective=hs"],
        eval_interval=1, validation_fraction=0.2, split_policy="random",
        write_tsv=False, threads=1, seed=7,
    )
    train(args)
    art = load_embedding(output_folder(args, "euclidean") / "embedding.pt", geometry="euclidean")
    assert art["embeddings"].shape == (15, 8)
    assert torch.isfinite(art["embeddings"]).all()
    # Active nodes received non-zero learned vectors while explicit isolates stayed zero
    ids = art["concept_ids"]
    assert torch.count_nonzero(art["embeddings"][ids.index("iso1")]) == 0
    assert torch.count_nonzero(art["embeddings"][ids.index("r")]) > 0


def test_audit2_resume_param_and_input_invalidation(rich_dag, tmp_path):
    """Audit #2 regression: resume=True reuses exact runs and detects --param, --geometry_param, and --extra_relationships changes."""
    graph_path, rel_path, _ = rich_dag
    base = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="res_check", training_method="dual_context", geometry="product",
        geometry_param=["blocks=lorentz:4@0.05,euclidean:4"],
        param=["temperature=0.22,landmarks=8"], embedding_dim=8, epochs=2,
        learning_rate=0.02, batch_size=32, negative_samples=4, eval_interval=0, write_tsv=False, seed=7,
    )
    train(base)
    e1 = load_embedding(output_folder(base, "product") / "embedding.pt")["embeddings"]
    # Identical resume reuses bit-identically
    train(replace(base, resume=True))
    e2 = load_embedding(output_folder(base, "product") / "embedding.pt")["embeddings"]
    torch.testing.assert_close(e1, e2, rtol=0.0, atol=0.0)
    # Changing --param raises ValueError
    with pytest.raises(ValueError, match="No saved run matches"):
        train(replace(base, resume=True, param=["temperature=0.40,landmarks=8"]))
    # Changing --geometry_param raises ValueError
    with pytest.raises(ValueError, match="No saved run matches"):
        train(replace(base, resume=True, geometry_param=["blocks=poincare:4@0.05,euclidean:4"]))
    # Adding --extra_relationships raises ValueError
    with pytest.raises(ValueError, match="No saved run matches"):
        train(replace(base, resume=True, extra_relationships=str(rel_path)))


def test_audit2_leading_zero_ids_and_lorentz_refit(tmp_path):
    """Audit #2 regression: leading-zero string IDs stay distinct across auxiliary files; refit_from works on Lorentz direct & SOTA."""
    edges = tmp_path / "lz.csv"
    edges.write_text("parent,child\n001,01\n001,1\n01,002\n1,02\n002,2\n02,2\n01,003\n1,004\n003,2\n004,2\n")
    rels = tmp_path / "lz_r.csv"
    rels.write_text("source,relation,target\n01,finding_site,002\n1,finding_site,02\n")
    syns = tmp_path / "lz_s.csv"
    syns.write_text("concept_id,text\n001,Root disorder\n01,Acute lung disorder\n1,Chronic heart disorder\n002,Lobe finding\n02,Valve finding\n2,Combined syndrome\n")

    dc = Args(
        edges=str(edges), extra_relationships=str(rels), synonyms_file=str(syns),
        output_directory=str(tmp_path), experiment_id="lz_dc",
        training_method="dual_context", geometry="lorentz", param=["disk_weight=0.5,landmarks=4"],
        embedding_dim=4, epochs=2, learning_rate=0.02, batch_size=8, negative_samples=2,
        eval_interval=1, validation_fraction=0.2, split_policy="random", write_tsv=False, seed=7,
    )
    train(dc)
    sel_folder = output_folder(dc, "lorentz")
    art = load_embedding(sel_folder / "embedding.pt", geometry="lorentz")
    assert set(art["concept_ids"]) == {"001", "01", "1", "002", "02", "2", "003", "004"}

    # Full-graph refit from SOTA selection
    train(Args(
        output_directory=str(tmp_path), experiment_id="lz_dc_refit",
        refit_from=str(sel_folder), device="cpu", threads=1, write_tsv=False,
    ))
    refit_art = load_embedding(tmp_path / "lz_dc_refit" / "dual_context" / "lorentz" / "embedding.pt", geometry="lorentz")
    assert refit_art["metadata"]["training_scope"] == "full_graph_refit"

    # Direct contrastive in Lorentz + refit_from
    c_sel = Args(
        edges=str(edges), output_directory=str(tmp_path), experiment_id="c_lor_sel",
        training_method="contrastive", geometry="lorentz", param=["pairs=direct,temperature=0.5"],
        embedding_dim=4, epochs=2, learning_rate=0.02, optimizer="adam", burn_in=False,
        batch_size=8, negative_samples=2, eval_interval=1, validation_fraction=0.2,
        split_policy="random", write_tsv=False, keep_eval_models=False, seed=7,
    )
    train(c_sel)
    train(Args(
        output_directory=str(tmp_path), experiment_id="c_lor_refit",
        refit_from=str(output_folder(c_sel, "lorentz")), device="cpu", threads=1, write_tsv=False,
    ))
    c_refit = load_embedding(tmp_path / "c_lor_refit" / "contrastive" / "lorentz" / "embedding.pt", geometry="lorentz")
    assert c_refit["metadata"]["training_scope"] == "full_graph_refit"


def test_audit3_cli_repeated_param_and_geometry_param(rich_dag, tmp_path):
    """Audit #3 regression: repeated --param and --geometry_param flags must accumulate (never overwrite)."""
    import subprocess
    import sys
    import simple_parsing

    a1 = simple_parsing.parse(
        Args,
        args=[
            "--training_method", "dual_context", "--geometry", "lorentz",
            "--param", "disk_weight=0.5", "--param", "temperature=0.33", "--param", "stress_weight=0.77",
        ],
    )
    assert a1.param == ["disk_weight=0.5", "temperature=0.33", "stress_weight=0.77"]
    a2 = simple_parsing.parse(
        Args,
        args=[
            "--training_method", "contrastive", "--geometry", "product",
            "--geometry_param", "block_geometries=lorentz,euclidean",
            "--geometry_param", "block_dims=4,4",
            "--param", "pairs=transitive", "temperature=0.4",
        ],
    )
    assert a2.geometry_param == ["block_geometries=lorentz,euclidean", "block_dims=4,4"]
    assert a2.param == ["pairs=transitive", "temperature=0.4"]
    assert simple_parsing.parse(Args, args=[]).param == []

    # End-to-end subprocess verification that all 3 repeated --param flags reach embedding.json
    graph_path, _, _ = rich_dag
    proc = subprocess.run(
        [
            sys.executable, "-m", "context",
            "--graph_file", str(graph_path), "--graph_id", "full",
            "--output_directory", str(tmp_path), "--experiment_id", "cli_rep",
            "--training_method", "dual_context", "--geometry", "lorentz",
            "--embedding_dim", "8", "--epochs", "2", "--learning_rate", "0.02",
            "--negative_samples", "4", "--batch_size", "32", "--eval_interval", "0", "--write_tsv", "false",
            "--param", "disk_weight=0.5", "--param", "temperature=0.33", "--param", "stress_weight=0.77", "--param", "landmarks=8",
        ],
        capture_output=True, text=True, check=True,
    )
    assert proc.returncode == 0
    meta = json.loads((tmp_path / "cli_rep" / "dual_context" / "lorentz" / "embedding.json").read_text())
    mp = meta["method_params"]
    assert mp["disk_weight"] == pytest.approx(0.5)
    assert mp["temperature"] == pytest.approx(0.33)
    assert mp["stress_weight"] == pytest.approx(0.77)


def test_audit3_relations_dedup_hub_cap_and_controls_quoted_labels_tsv(rich_dag, tmp_path):
    """Audit #3 regression: deduplicate extra_relationships (zero self-pairs), handle hub_cap emptying, and quote-safe labels.tsv."""
    from context.controls import permute_embedding
    from context.relations import load_extra_relationships

    # Duplicate rows for a single concept must NOT create a (u, u) self co-attribute pair
    dup_rel = tmp_path / "dup_rel.csv"
    dup_rel.write_text("source,relation,target\n1,finding_site,lung\n1,finding_site,lung\n1,finding_site,lung\n")
    bundle = load_extra_relationships(dup_rel, [0, 1, 2], hub_cap=10, seed=7)
    assert bundle is not None
    assert len(bundle["triples"]) == 1
    assert len(bundle["co_attr_pairs"]) == 0

    # When every attribute exceeds hub_cap (and no direct pairs exist), return None cleanly instead of n_attrs=0
    hub_rel = tmp_path / "hub_rel.csv"
    hub_rel.write_text("source,relation,target\n0,finding_site,body\n1,finding_site,body\n2,finding_site,body\n")
    assert load_extra_relationships(hub_rel, [0, 1, 2], hub_cap=2, seed=7) is None

    # controls.permute_embedding(write_tsv=True) must handle leading/embedded quotes in labels.tsv
    edges = tmp_path / "q_edges.csv"
    edges.write_text("parent,child\nr,a\nr,b\na,c\nb,c\n")
    nodes = tmp_path / "q_nodes.csv"
    nodes.write_text('id,label\nr,"Root ""A"" 3"" gauge"\na,"""Leading quote"" finding"\nb,Plain B\nc,Leaf C\n')
    src_args = Args(
        edges=str(edges), nodes=str(nodes), output_directory=str(tmp_path), experiment_id="q_src",
        training_method="svd", geometry="euclidean", param=["matrix=ic_tc"],
        embedding_dim=4, eval_interval=0, write_tsv=True, seed=7,
    )
    train(src_args)
    src_pt = output_folder(src_args, "euclidean") / "embedding.pt"
    permute_embedding(src_pt, tmp_path / "q_perm", matching="none", seed=11, write_tsv=True)
    assert (tmp_path / "q_perm" / "labels.tsv").is_file()


def test_audit3_sota_hard_negatives_zero_weights_and_low_curvature_cones(rich_dag, tmp_path):
    """Audit #3 regression: reject all-zero dual_context weights; wire hard_negatives in transitive/boxes; safe low-c Lorentz cones."""
    graph_path, rel_path, _ = rich_dag

    with pytest.raises(ValueError, match="at least one positive objective weight"):
        resolve_method_config(Args(
            training_method="dual_context", geometry="euclidean",
            param=["ancestor_weight=0,local_weight=0,stress_weight=0,depth_weight=0,disk_weight=0"],
        ))

    # Root-anchored transitive contrastive with radial_order_weight & hard_negative_fraction (tests _safe_norm at root=0)
    tr_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="tr_hneg_root", training_method="contrastive", geometry="lorentz",
        root_node_label=0, param=["pairs=transitive,hard_negative_fraction=0.5,radial_order_weight=0.4,landmarks=8"],
        embedding_dim=8, curvature=0.05, epochs=2, learning_rate=0.02, batch_size=32,
        negative_samples=4, eval_interval=0, write_tsv=False, seed=7,
    )
    train(tr_args)
    tr_art = load_embedding(output_folder(tr_args, "lorentz") / "embedding.pt", geometry="lorentz")
    assert torch.isfinite(tr_art["embeddings"]).all()
    assert torch.count_nonzero(tr_art["embeddings"][0]) == 0

    # Boxes with hard_negative_fraction=0.5 + center_metric_weight + extra_relationships
    bx_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="bx_hneg", training_method="boxes", geometry="euclidean",
        extra_relationships=str(rel_path), param=["hard_negative_fraction=0.5,center_metric_weight=0.5,landmarks=8"],
        embedding_dim=8, epochs=2, learning_rate=0.02, batch_size=32, negative_samples=4,
        eval_interval=0, write_tsv=False, seed=7,
    )
    train(bx_args)
    assert torch.isfinite(load_embedding(output_folder(bx_args, "euclidean") / "embedding.pt")["embeddings"]).all()

    # Ultra-low curvature Lorentz cones (c=1e-5, K=0.25 -> r_lo_l ≈ 166 > 40) must NOT collapse inside cone apex!
    c_low = 1e-5
    k_ap = 0.25
    cone_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="cones_low_c", training_method="cones", geometry="lorentz",
        param=[f"aperture={k_ap},init_mode=random"], curvature=c_low,
        embedding_dim=8, epochs=2, learning_rate=0.01, batch_size=32, negative_samples=4,
        eval_interval=0, write_tsv=False, seed=7,
    )
    train(cone_args)
    cone_art = load_embedding(output_folder(cone_args, "lorentz") / "embedding.pt", geometry="lorentz")
    min_norm = float(torch.linalg.vector_norm(cone_art["embeddings"], dim=-1).min().item())
    r_lo_expected = (2.1 * k_ap) / math.sqrt(c_low)
    assert min_norm >= r_lo_expected * 0.99, f"Lorentz cones collapsed inside apex: min_norm={min_norm} < {r_lo_expected}"


def test_audit3_per_method_config_field_wiring():
    """Audit #3 invariant: every field of every canonical parent's *Config is wired in its trainer."""
    import inspect
    from dataclasses import fields as dc_fields
    from context import autoencoder, classical, landmarks, sota, train as train_mod, walks
    from context.methods import PARENT_METHODS

    sources = {
        "contrastive": inspect.getsource(train_mod._fit) + inspect.getsource(sota._run_transitive_sampled) + inspect.getsource(sota.fit_sota),
        "dual_context": inspect.getsource(sota._run_dual_context) + inspect.getsource(sota.fit_sota),
        "cones": inspect.getsource(sota._run_entailment_cones) + inspect.getsource(sota.fit_sota),
        "disks": inspect.getsource(sota._run_disks) + inspect.getsource(sota.fit_sota),
        "boxes": inspect.getsource(sota._run_gumbel_boxes) + inspect.getsource(sota.fit_sota),
        "order": inspect.getsource(classical.order_coordinates) + inspect.getsource(classical._vendrov_order_coordinates),
        "landmark": inspect.getsource(landmarks.fit_coordinates) + inspect.getsource(landmarks._refine_hydra_plus) + inspect.getsource(train_mod._train_geometries),
        "walks": inspect.getsource(walks.WalkCorpus) + inspect.getsource(walks.walk_coordinates),
        "svd": inspect.getsource(classical.fit_classical) + inspect.getsource(classical.ic_tc_svd_coordinates),
        "laplacian": inspect.getsource(classical.laplacian_coordinates),
        "diffusion": inspect.getsource(classical.diffusion),
        "autoencoder": inspect.getsource(autoencoder.autoencoder_coordinates) + inspect.getsource(autoencoder._appnp_cosine_infonce),
        "random": inspect.getsource(classical.fit_classical),
    }
    for name, spec in PARENT_METHODS.items():
        missing = [f.name for f in dc_fields(spec.config_cls) if f.name not in sources[name]]
        assert not missing, f"Parent {name!r} has unwired config fields: {missing}"


def test_audit4_create_embedding_radius_anchor_and_curvature_guards():
    """Audit #4 regression: has_radius_column preserves positive radius when root-anchored; math APIs validate curvature > 0."""
    from context.eval import _check_points
    from context.model import lorentz_distance, lorentz_logmap0, pairwise_distance, poincare_logmap0
    from context.sota import disk_subsumption_margin

    for geom, curv in (("euclidean", 1.0), ("poincare", 0.05), ("lorentz", 0.05)):
        m = create_embedding(8, 5, geom, curv, root_concept_index=0, has_radius_column=True)
        w = m.coordinates().detach()
        assert torch.count_nonzero(w[0, :-1]) == 0 and float(w[0, -1].item()) > 0
        _check_points(w.double(), curv if geom != "euclidean" else None, geometry=geom, has_radius_column=True)
        m.reset_parameters()
        w2 = m.coordinates().detach()
        assert torch.count_nonzero(w2[0, :-1]) == 0 and float(w2[0, -1].item()) > 0

    mp = create_embedding(
        8, 5, "product", None, root_concept_index=0,
        block_slices=[(0, 2), (2, 4)], block_geoms=["lorentz", "euclidean"],
        block_curvatures=[0.05, 0.0], block_weights=[1.0, 1.0], has_radius_column=True,
    )
    assert torch.count_nonzero(mp.coordinates()[0, :-1]) == 0 and float(mp.coordinates()[0, -1].item()) > 0
    with pytest.raises(ValueError, match="embedding_dim >= 2"):
        create_embedding(8, 1, "lorentz", 0.05, has_radius_column=True)

    x = torch.randn(4, 3) * 0.1
    packed = torch.cat([x, torch.ones(4, 1)], dim=-1)
    for bad_c in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Curvature"):
            lorentz_distance(x, x, curvature=bad_c)
        with pytest.raises(ValueError, match="Curvature"):
            lorentz_logmap0(x, curvature=bad_c)
        with pytest.raises(ValueError, match="Curvature"):
            poincare_logmap0(x, curvature=bad_c)
        with pytest.raises(ValueError, match="Curvature"):
            pairwise_distance(x, x, curvature=bad_c, geometry="lorentz")
        with pytest.raises(ValueError, match="Curvature"):
            pairwise_distance(x, x, curvature=bad_c, geometry="poincare")
        with pytest.raises(ValueError, match="Curvature"):
            disk_subsumption_margin(packed, packed, curvature=bad_c, geometry="lorentz")


def test_audit4_strict_param_coercion_and_product_geometry_validation():
    """Audit #4 regression: strict _coerce_value types, --geometry_param rejection on non-product, JSON lists & broadcast curvature."""
    from context.train import _validate

    for bad_param in ("temperature=none", "temperature=null"):
        with pytest.raises(ValueError, match="cannot be None"):
            resolve_method_config(Args(training_method="contrastive", geometry="lorentz", param=[bad_param]))

    for bad_json in ('{"max_hop": true}', '{"max_hop": 1.5}', '{"riemannian_grad": 123}', '{"temperature": false}'):
        with pytest.raises(ValueError):
            resolve_method_config(Args(training_method="contrastive", geometry="lorentz", method_params=bad_json))

    for g in ("euclidean", "poincare", "lorentz"):
        with pytest.raises(ValueError, match="--geometry_param is only supported with --geometry product"):
            _validate(Args(training_method="contrastive", geometry=g, geometry_param=["blocks=lorentz@0.05,euclidean"]))

    slices, geoms, curvs, weights = resolve_product_geometry(Args(
        training_method="contrastive", geometry="product", embedding_dim=8,
        method_params='{"block_geometries": ["lorentz", "euclidean"], "block_dims": [4, 4], "block_curvatures": [0.05, 0.0], "block_weights": [1.5, 0.5]}',
    ))
    assert slices == [(0, 4), (4, 8)] and geoms == ["lorentz", "euclidean"] and curvs == [0.05, 0.0] and weights == [1.5, 0.5]

    _, geoms_b, curvs_b, _ = resolve_product_geometry(Args(
        training_method="contrastive", geometry="product", embedding_dim=8,
        geometry_param=["block_geometries=lorentz,euclidean", "block_curvatures=0.05"],
    ))
    assert geoms_b == ["lorentz", "euclidean"] and curvs_b == [0.05, 0.0]

    with pytest.raises(ValueError, match="samples_per_epoch"):
        resolve_method_config(Args(training_method="order", geometry="euclidean", param=["mode=vendrov", "samples_per_epoch=-1"]))
    with pytest.raises(ValueError, match="negative sampling"):
        resolve_method_config(Args(training_method="walks", geometry="euclidean", param=["return_p=2.0", "negatives=0"]))


def test_audit4_svd_strap_ppr_citations_and_walks_owl2vec_gating(rich_dag, tmp_path):
    """Audit #4 regression: hope mode=strap_ppr normalizes matrix in __post_init__ (correct export citations) and walks gates OWL2Vec*."""
    from context.methods import method_references

    graph_path, _, _ = rich_dag
    cfg_noval = resolve_method_config(Args(training_method="hope", geometry="euclidean", param=["mode=strap_ppr"]), validate=False)
    assert cfg_noval.matrix == "ppr"
    assert "yin2019strap" in {r.key for r in method_references("hope", "euclidean", config=cfg_noval)}

    a_hope = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="hope_ppr_ref", training_method="hope", geometry="euclidean",
        param=["mode=strap_ppr"], embedding_dim=8, eval_interval=0, write_tsv=False, seed=3,
    )
    train(a_hope)
    meta = json.loads((output_folder(a_hope, "euclidean") / "embedding.json").read_text())
    assert "yin2019strap" in {r["key"] for r in meta["references"]}

    cfg_w = resolve_method_config(Args(training_method="walks", geometry="euclidean", param=["include_relations=false"]))
    assert "chen2021owl2vec" not in {r.key for r in method_references("walks", "euclidean", config=cfg_w, has_extra_relations=True)}


def test_audit4_tsv_quotes_roundtrip_and_sql_omop_text_ids(tmp_path):
    """Audit #4 regression: .tsv nodes with quotes, verbatim labels.tsv permutation roundtrip, and SQL TEXT concept_id sorting."""
    import sqlite3
    from context.controls import permute_embedding
    from context.graph import Graph
    from context.taxonomy import sql_omop_taxonomy

    edges_p, nodes_p = tmp_path / "edges.tsv", tmp_path / "nodes.tsv"
    edges_p.write_text("parent\tchild\nR\tA\nR\tB\nA\tC\nB\tC\n")
    nodes_p.write_text('id\tlabel\nR\tRoot\nA\tNeedle 3" gauge\nB\t"Quoted" term\nC\tPlain, comma\n')
    g = Graph.from_edge_table(edges_p, nodes_p)
    assert g.display_labels["A"] == 'Needle 3" gauge' and g.display_labels["B"] == '"Quoted" term'

    a = Args(
        edges=str(edges_p), nodes=str(nodes_p), root_node_label="R",
        output_directory=str(tmp_path), experiment_id="tsv_rt",
        training_method="svd", geometry="euclidean", param=["matrix=ic_tc"],
        embedding_dim=4, eval_interval=0, write_tsv=True, seed=1,
    )
    train(a)
    src_dir = output_folder(a, "euclidean")
    src_lines = (src_dir / "labels.tsv").read_text().splitlines()
    assert set(src_lines) == {"Root", 'Needle 3" gauge', '"Quoted" term', "Plain, comma"}
    permute_embedding(src_dir / "embedding.pt", tmp_path / "tsv_perm", seed=2, matching="none", write_tsv=True)
    assert (tmp_path / "tsv_perm" / "labels.tsv").read_text().splitlines() == src_lines

    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE concept (concept_id TEXT, concept_name TEXT, vocabulary_id TEXT, standard_concept TEXT, invalid_reason TEXT)")
    con.execute("CREATE TABLE concept_relationship (concept_id_1 TEXT, concept_id_2 TEXT, relationship_id TEXT, invalid_reason TEXT)")
    con.executemany("INSERT INTO concept VALUES (?,?,?,?,?)", [
        ("100", "Root", "SNOMED", "S", None), ("20", "Child A", "SNOMED", "S", None),
        ("3", "Child B", "SNOMED", "S", None), ("400", "Leaf", "SNOMED", "S", None),
    ])
    con.executemany("INSERT INTO concept_relationship VALUES (?,?,?,?)", [
        ("20", "100", "Is a", None), ("3", "100", "Is a", None), ("400", "20", "Is a", None),
    ])
    table, ids, _ = sql_omop_taxonomy(con, vocabulary_id="SNOMED", scope="all")
    assert set(ids.tolist()) == {3, 20, 100, 400} and len(table) == 3


def test_audit4_sibling_table_excludes_triangle_direct_edges():
    """Audit #4 regression: build_sibling_table never lists direct parents/children as hard negatives in shortcut triangles."""
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context.relations import build_sibling_table

    g = rx.PyDiGraph(multigraph=False)
    g.add_nodes_from(["R", "A", "B", "C"])
    # Shortcut triangle: R->A, R->B, A->B, plus R->C (true non-adjacent sibling of A and B)
    g.add_edges_from_no_data([(0, 1), (0, 2), (1, 2), (0, 3)])
    ds = GraphEdges(g, directed=False)
    sib_table, sib_len = build_sibling_table(ds, seed=1)
    adj = ds.generate_adjacency_sets(False)
    for u in range(ds.num_nodes):
        sibs = {int(sib_table[u, k]) for k in range(int(sib_len[u]))}
        assert sibs.isdisjoint(adj[u]) and u not in sibs
    assert {int(sib_table[1, k]) for k in range(int(sib_len[1]))} == {3}


def test_audit4_geometry_both_dual_context_and_disks(rich_dag, tmp_path):
    """Audit #4 regression: --geometry both works consistently for dual_context and disks."""
    graph_path, _, _ = rich_dag
    for meth, prm in (("dual_context", ["landmarks=8"]), ("disks", ["init_mode=random", "landmarks=8"])):
        a = Args(
            graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
            experiment_id=f"both_{meth}", training_method=meth, geometry="both",
            curvature=0.05, embedding_dim=6, epochs=2, learning_rate=0.02,
            batch_size=32, negative_samples=4, eval_interval=0, write_tsv=False, seed=7, param=prm,
        )
        train(a)
        assert load_embedding(output_folder(a, "hyperbolic") / "embedding.pt")["metadata"]["geometry"] == "hyperbolic"
        assert load_embedding(output_folder(a, "euclidean") / "embedding.pt")["metadata"]["geometry"] == "euclidean"


def test_audit5_direct_contrastive_landmark_init_with_anchored_root(rich_dag, tmp_path):
    """Audit #5 regression: direct contrastive init_mode=landmark preserves anchored root across all 4 geometries."""
    graph_path, _, _ = rich_dag
    for geom, euc_root, gprm in (
        ("euclidean", "fixed", []),
        ("euclidean", "trainable", []),
        ("poincare", "fixed", []),
        ("lorentz", "fixed", []),
        ("product", "fixed", ["blocks=lorentz@0.05,euclidean"]),
    ):
        a = Args(
            graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
            experiment_id=f"dlm_{geom}_{euc_root}", training_method="contrastive", geometry=geom,
            root_node_label=0, euclidean_root=euc_root, curvature=0.05, embedding_dim=4,
            epochs=2, burn_in=False, optimizer="adam", learning_rate=0.02, negative_samples=3,
            eval_interval=0, seed=3, write_tsv=False,
            param=["pairs=direct", "init_mode=landmark", "landmarks=6"], geometry_param=gprm,
        )
        train(a)
        art = load_embedding(output_folder(a, geom) / "embedding.pt")
        if euc_root == "fixed":
            assert art["metadata"]["root_index"] == 0 and torch.count_nonzero(art["embeddings"][0]) == 0
        else:
            assert art["metadata"]["root_index"] is None and art["metadata"]["graph_root_index"] == 0


def test_audit5_lorentz_cones_zero_vector_apex_fallback(tmp_path):
    """Audit #5 regression: untouched zero rows in Lorentz cones are projected out of the forbidden cone apex."""
    import polars as pl
    from context.export import export_embedding
    from context.graph import Graph

    df = pl.DataFrame(schema={"parent": pl.String, "child": pl.String, "w": pl.Int64})
    gp = tmp_path / "empty_edges.pkl"
    Graph(df, nodes=["R", "A", "B"]).save(gp)
    c, k_ap = 0.05, 0.1
    m = create_embedding(3, 4, "lorentz", c, root_concept_index=0)
    src = tmp_path / "src"
    src.mkdir()
    export_embedding(src, m, ["R", "A", "B"], ["R", "A", "B"], 1, write_tsv=False)
    a = Args(
        graph_file=str(gp), graph_id="full", output_directory=str(tmp_path),
        experiment_id="lcone_zero", training_method="cones", geometry="lorentz",
        init_embedding=str(src / "embedding.pt"), curvature=c, embedding_dim=4,
        epochs=2, learning_rate=0.01, negative_samples=2, eval_interval=0, seed=1,
        write_tsv=False, param=[f"aperture={k_ap}"],
    )
    train(a)
    emb = load_embedding(output_folder(a, "lorentz") / "embedding.pt")["embeddings"]
    assert float(torch.linalg.vector_norm(emb, dim=-1).min().item()) >= (2.1 * k_ap) / math.sqrt(c)


def test_audit5_samples_per_epoch_zero_unlimited_and_distance_scale(rich_dag, tmp_path):
    """Audit #5 regression: samples_per_epoch=0 means unlimited in transitive contrastive; distance_scale matches training."""
    graph_path, _, _ = rich_dag
    a0 = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="sp0", training_method="contrastive", geometry="lorentz",
        curvature=0.05, embedding_dim=4, epochs=2, learning_rate=0.02, negative_samples=3,
        eval_interval=0, seed=7, write_tsv=False, param=["pairs=transitive", "samples_per_epoch=0"],
    )
    abig = replace(a0, experiment_id="spbig", param=["pairs=transitive", "samples_per_epoch=100000"])
    train(a0)
    train(abig)
    torch.testing.assert_close(
        load_embedding(output_folder(a0, "lorentz") / "embedding.pt")["embeddings"],
        load_embedding(output_folder(abig, "lorentz") / "embedding.pt")["embeddings"],
    )

    for meth, prm in (("dual_context", ["landmarks=6"]), ("disks", ["init_mode=random", "landmarks=6"])):
        s1 = Args(
            graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
            experiment_id=f"{meth}_s1", training_method=meth, geometry="euclidean",
            euclidean_distance_scale=1.0, embedding_dim=4, epochs=2, learning_rate=0.02,
            negative_samples=3, eval_interval=0, seed=3, write_tsv=False, param=prm,
        )
        s3 = replace(s1, experiment_id=f"{meth}_s3", euclidean_distance_scale=3.0)
        train(s1)
        train(s3)
        e1 = load_embedding(output_folder(s1, "euclidean") / "embedding.pt")["embeddings"]
        e3 = load_embedding(output_folder(s3, "euclidean") / "embedding.pt")["embeddings"]
        assert not torch.equal(e1, e3)

    ab = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
        experiment_id="box_sc", training_method="boxes", geometry="euclidean",
        euclidean_distance_scale=3.0, embedding_dim=4, epochs=2, learning_rate=0.02,
        negative_samples=3, eval_interval=0, seed=3, write_tsv=False,
    )
    train(ab)
    assert load_embedding(output_folder(ab, "euclidean") / "embedding.pt")["metadata"]["distance_scale"] == 1.0


def test_audit5_product_validation_in_retrieval_export_and_linear_features(tmp_path):
    """Audit #5 regression: strict product block validation in retrieval.py, export.py, and eval.to_linear_features."""
    import numpy as np
    from context.eval import to_linear_features
    from context.export import export_embedding, file_sha
    from context.retrieval import edge_index, rank_neighbors

    pts = np.zeros((4, 6), dtype=np.float64)
    adj = edge_index([[0, 1], [1, 2], [2, 3]], 4)
    for bad_spec in (
        ([(0, 3), (3, 6)], ["lorentz", "euclidean"], [0.05, 0.0], [-1.0, 1.0]),
        ([(0, 3), (3, 6)], ["lorentz", "euclidean"], [0.05, 0.0], [0.0, 1.0]),
        ([(0, 3), (3, 6)], ["lorentz", "euclidean"], [0.05, 0.0], [float("nan"), 1.0]),
        ([(0, 3), (3, 10)], ["lorentz", "euclidean"], [0.05, 0.0], [1.0, 1.0]),
        ([(0, 3), (3, 6)], ["lorentz"], [0.05, 0.0], [1.0, 1.0]),
    ):
        with pytest.raises(ValueError):
            rank_neighbors(pts, adj, [0, 1], None, geometry="product", block_spec=bad_spec)

    m = create_embedding(
        4, 4, "product", None, None,
        block_slices=[(0, 2), (2, 4)], block_geoms=["poincare", "lorentz"],
        block_curvatures=[1.0, 0.05], block_weights=[1.0, 1.0],
    )
    export_embedding(tmp_path, m, [1, 2, 3, 4], ["1", "2", "3", "4"], 1, write_tsv=False)
    art = torch.load(tmp_path / "embedding.pt", weights_only=True)
    art["metadata"]["block_curvatures"] = [1.0, -0.05]
    torch.save(art, tmp_path / "embedding.pt")
    js = json.loads((tmp_path / "embedding.json").read_text())
    js["block_curvatures"] = [1.0, -0.05]
    js["payload_sha256"] = file_sha(tmp_path / "embedding.pt")
    (tmp_path / "embedding.json").write_text(json.dumps(js))
    with pytest.raises(ValueError, match="curvature"):
        load_embedding(tmp_path / "embedding.pt")

    with pytest.raises(ValueError, match="block_slices"):
        to_linear_features(torch.randn(4, 4), geometry="product")


def test_audit5_readme_ranking_sync_and_large_graph_solvers(tmp_path):
    """Audit #5 regression: README ranking table stays synced with context.ranking; >256-node randomized SVD & ARPACK Laplacian pass."""
    from pathlib import Path
    import polars as pl
    from context.graph import Graph
    from context.ranking import rank_methods

    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    for row in rank_methods("overall"):
        assert f"| {row['rank']} | `{row['method']}`" in readme

    # 270-node 2-component DAG + 2 isolates (exercises n > 256 randomized block SVD & ARPACK eigsh)
    nodes = [f"G{i}" for i in range(270)]
    edges = [(nodes[(i - 1) // 2], nodes[i], 1) for i in range(1, 140)] + [
        (nodes[140 + (i - 141) // 2], nodes[i], 1) for i in range(141, 268)
    ]
    gp = tmp_path / "dag270.pkl"
    Graph(pl.DataFrame(edges, schema=["parent", "child", "w"], orient="row"), nodes=nodes).save(gp)
    for meth, prm in (("svd", ["matrix=ic_tc"]), ("svd", ["matrix=ppr"]), ("laplacian", ["iterations=500"])):
        a = Args(
            graph_file=str(gp), graph_id="full", output_directory=str(tmp_path),
            experiment_id=f"lg_{meth}_{'_'.join(prm)}", training_method=meth, geometry="euclidean",
            embedding_dim=6, eval_interval=0, seed=5, write_tsv=False, param=prm,
        )
        train(a)
        emb = load_embedding(output_folder(a, "euclidean") / "embedding.pt")["embeddings"]
        assert emb.shape == (270, 6) and torch.isfinite(emb).all()


def test_audit6_wave1_lorentz_cones_boxes_disks_and_collisions():
    """Wave 1 math/geometry regression: 3-regime Lorentz distance, cone energies, box small-temp, disk scale, signed-zero collisions."""
    import numpy as np
    from context.eval import collision_rate, to_linear_features
    from context.model import lorentz_distance, lorentz_pairwise_distance, pairwise_distance
    from context.optim import RowWiseSGD
    from context.sota import _project_cones_, box_log_probability, cone_energy, disk_subsumption_margin, lorentz_cone_energy

    # 1. Exact no_grad self-distance == 0, finite autograd at identical points, and zero collinear cancellation at ||x||=10,000
    x = torch.tensor([[0.2, -0.1, 0.05, 0.1], [5000.0, 0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    pairwise_distance(x, x, curvature=1.0, geometry="lorentz").sum().backward()
    assert torch.isfinite(x.grad).all()
    with torch.no_grad():
        assert torch.all(lorentz_distance(x, x, curvature=1e-6) == 0.0)
        assert torch.all(lorentz_pairwise_distance(x, x, curvature=1e-6).diag() == 0.0)
        u = torch.tensor([[5000.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        v = torch.tensor([[10000.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        d_f32 = float(lorentz_distance(u, v, curvature=1.0).item())
        assert abs(d_f32 - math.log(2.0)) < 1e-4
        d_bf16 = float(lorentz_distance(torch.tensor([[20.0, 0.0, 0.0]], dtype=torch.bfloat16),
                                        torch.tensor([[40.0, 0.0, 0.0]], dtype=torch.bfloat16), curvature=1.0).item())
        assert abs(d_bf16 - 0.6927) < 0.02

    # 2. Nearby outward cone children have zero false entailment penalty
    p = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    ch = p * 1.0002
    assert float(cone_energy(p, ch, curvature=0.05, aperture=0.1).item()) < 1e-4
    assert float(lorentz_cone_energy(p, ch, curvature=0.05, aperture=0.1).item()) < 1e-4

    # 3. _project_cones_ projects ALL zero-norm rows (including non-root) out of inner ball
    w = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float32)
    _project_cones_(w, 1.0, 0.12, 0.985, root_idx=0)
    assert torch.all(torch.linalg.vector_norm(w, dim=-1) >= 0.12 - 1e-6)

    # 4. Disjoint small-temp boxes never collapse to P=1.0
    lp = float(box_log_probability(
        torch.full((1, 4), 100.0), torch.full((1, 4), 101.0),
        torch.zeros((1, 4)), torch.full((1, 4), 1e-4), beta=0.05, temp=0.002,
    ).item())
    assert lp < -10.0

    # 5. disk_subsumption_margin respects Euclidean distance_scale
    a_d = torch.tensor([[0.0, 0.0, 2.0]])
    b_d = torch.tensor([[1.0, 0.0, 0.5]])
    assert float(disk_subsumption_margin(a_d, b_d, geometry="euclidean", distance_scale=1.0).item()) == pytest.approx(0.5)
    assert float(disk_subsumption_margin(a_d, b_d, geometry="euclidean", distance_scale=2.0).item()) == pytest.approx(-0.5)

    # 6. Signed-zero (-0.0 vs +0.0) and bfloat16 collision_rate; to_linear_features rejects c=0.0
    near_zero = torch.tensor([[1e-6, 0.0], [-1e-6, 0.0]], dtype=torch.float32)
    assert collision_rate(near_zero, decimals=4) == pytest.approx(1.0)
    assert collision_rate(near_zero.to(torch.bfloat16), decimals=4) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="[Cc]urvature"):
        to_linear_features(torch.zeros((3, 2)), geometry="poincare", metadata={"effective_curvature_magnitude": 0.0})

    # 7. Root freeze on CPU when has_radius_column=True; ProductManifold default block_slices; RowWiseSGD grad=None
    m_disk = create_embedding(3, 4, "euclidean", root_concept_index=0, has_radius_column=True)
    opt = torch.optim.SGD(m_disk.parameters(), lr=0.1)
    m_disk(torch.tensor([[0, 1]])).sum().backward()
    opt.step()
    assert float(m_disk.coordinates()[0, :-1].norm().item()) == 0.0
    m_prod = create_embedding(3, 5, "product", has_radius_column=True)
    assert m_prod.block_slices == [(0, 4)]
    m_euc = create_embedding(3, 4, "euclidean")
    RowWiseSGD(m_euc, lr=0.1).step()  # grad=None must not crash


def test_audit6_wave1_exact_tc_hops_closure_siblings_and_unbiased_sampling():
    """Wave 1 DAG sampling regression: exact min-hop tc_hop, closure-filtered build_sibling_table, unbiased sibling slots."""
    import numpy as np
    import rustworkx as rx
    from context.dataset import GraphEdges, GraphEmbeddingDataset
    from context.relations import build_sibling_table, compute_dag_depth_and_ic
    from context.sota import _inject_masked_siblings, transitive_closure_pairs

    # 1. Exact shortest-path tc_hop on shortcut DAG (pair 1->6 has 5 hops, NOT min_depth[6]-min_depth[1]=0)
    g = rx.PyDiGraph(multigraph=False)
    g.add_nodes_from(list(range(7)))
    g.add_edges_from_no_data([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (0, 6)])
    dag = transitive_closure_pairs(GraphEdges(g, directed=False))
    hop_map = {(int(a), int(d)): int(h) for a, d, h in zip(dag["tc_anc"], dag["tc_desc"], dag["tc_hop"])}
    assert hop_map[(0, 6)] == 1 and hop_map[(1, 6)] == 5 and hop_map[(2, 6)] == 4

    # 2. build_sibling_table excludes multi-hop descendants/ancestors in shortcut DAGs
    g2 = rx.PyDiGraph(multigraph=False)
    g2.add_nodes_from(list(range(5)))
    g2.add_edges_from_no_data([(0, 1), (0, 2), (1, 3), (3, 2), (0, 4)])
    ds2 = GraphEdges(g2, directed=False)
    sib_t, sib_l = build_sibling_table(ds2, seed=1)
    assert {int(sib_t[1, k]) for k in range(int(sib_l[1]))} == {4}
    assert 2 not in {int(sib_t[1, k]) for k in range(int(sib_l[1]))}

    # 3. 0-node compute_dag_depth_and_ic and GraphEmbeddingDataset.with_training_edges seed preservation
    md0, ic0 = compute_dag_depth_and_ic(GraphEdges(rx.PyDiGraph()))
    assert md0.shape == (0,) and ic0.shape == (0,)
    ds_a = GraphEmbeddingDataset(g2, seed=42).with_training_edges(np.array([[0, 1], [0, 2], [0, 4]]))
    ds_b = GraphEmbeddingDataset(g2, seed=42).with_training_edges(np.array([[0, 1], [0, 2], [0, 4]]))
    assert torch.equal(ds_a.candidate_nodes([0, 1])[1], ds_b.candidate_nodes([0, 1])[1])

    # 4. Unbiased sibling slot sampling (no 2x modulo skew for sib_len=10 < 16)
    g_star = rx.PyDiGraph(multigraph=False)
    g_star.add_nodes_from(list(range(12)))
    g_star.add_edges_from_no_data([(0, i) for i in range(1, 12)])
    ds_star = GraphEdges(g_star, directed=False)
    dag_s = transitive_closure_pairs(ds_star)
    st, sl = build_sibling_table(ds_star, seed=1, blocked_sorted=dag_s["blocked_sorted"])
    assert int(sl[1]) == 10
    rng = np.random.default_rng(7)
    srcs = np.ones(20000, dtype=np.int64)
    negs = np.zeros((20000, 1), dtype=np.int64)
    drawn = _inject_masked_siblings(srcs, negs, 12, dag_s["blocked_sorted"], st, sl, 1.0, rng)[:, 0]
    counts = np.array([(drawn == int(st[1, k])).sum() for k in range(10)], dtype=np.float64)
    assert counts.max() / counts.min() < 1.25


def test_audit6_wave1_cli_params_export_refit_and_controls(rich_dag, tmp_path, monkeypatch):
    """Wave 1 CLI/export/refit/controls regression: hop_weighting=none, inout_q=0.5, curvature=0.05 roundtrip, relative refit, empty labels."""
    from pathlib import Path
    from context.controls import permute_embedding
    from context.export import export_embedding
    from context.methods import resolve_method_config, resolve_product_geometry
    from context.refit import refit_selected
    from context.train import _args_with_defaults, _validate

    # 1. hop_weighting=none, walks inout_q=0.5, dash-normalized method_params, product conflict/float/empty checks
    assert resolve_method_config(Args(training_method="contrastive", param=["pairs=transitive", "hop_weighting=none"])).hop_weighting == "none"
    assert resolve_method_config(Args(training_method="walks", geometry="euclidean", inout_q=0.5)).inout_q == 0.5
    assert resolve_method_config(Args(training_method="walks", geometry="euclidean", method_params='{"walk-length": 10}')).walk_length == 10
    assert _args_with_defaults(Args(param="pairs=transitive")).param == ["pairs=transitive"]
    with pytest.raises(ValueError):
        resolve_product_geometry(Args(geometry="product", embedding_dim=8, method_params='{"block_geometries":"lorentz,euclidean","block_dims":[4.9,4.9]}'))
    with pytest.raises(ValueError):
        resolve_product_geometry(Args(geometry="product", embedding_dim=8, geometry_param=["blocks="]))
    with pytest.raises(ValueError):
        resolve_product_geometry(Args(geometry="product", embedding_dim=8, geometry_param=["blocks=lorentz:4,euclidean:4", "block_dims=2,6"]))
    # --geometry_param overrides fallback --param blocks
    sl_ovr, bg_ovr, _, _ = resolve_product_geometry(
        Args(geometry="product", embedding_dim=8, param=["blocks=poincare:4,euclidean:4"], geometry_param=["block_geometries=lorentz,euclidean"])
    )
    assert sl_ovr == [(0, 4), (4, 8)] and bg_ovr == ["lorentz", "euclidean"]

    # 2. _validate checks curvature & euclidean_distance_scale on sampled
    with pytest.raises(ValueError, match="Curvature"):
        _validate(Args(training_method="sampled", geometry="hyperbolic", curvature=-1.0))
    with pytest.raises(ValueError, match="euclidean_distance_scale"):
        _validate(Args(training_method="sampled", geometry="euclidean", euclidean_distance_scale=0.0))

    # 3. load_embedding(..., curvature=0.05) roundtrip & auto representation_format for has_radius_column=True & bool rejection
    for geom in ("poincare", "lorentz"):
        d_out = tmp_path / f"curv_{geom}"
        d_out.mkdir()
        m = create_embedding(5, 4, geom, curvature=0.05)
        export_embedding(d_out, m, [f"N{i}" for i in range(5)], ["a", "", "b", "", "c"], 1, write_tsv=True)
        loaded = load_embedding(d_out / "embedding.pt", geometry=geom, curvature=0.05)
        assert loaded["embeddings"].shape == (5, 4)
        with pytest.raises(ValueError, match="curvature"):
            load_embedding(d_out / "embedding.pt", geometry=geom, curvature=0.08)
    # permute_embedding preserves empty labels in labels.tsv
    permute_embedding(tmp_path / "curv_poincare" / "embedding.pt", tmp_path / "perm_empty", seed=1, write_tsv=True)
    assert (tmp_path / "perm_empty" / "labels.tsv").read_text(encoding="utf-8").splitlines() == ["a", "", "b", "", "c"]

    d_disk = tmp_path / "disk_auto"
    d_disk.mkdir()
    m_d = create_embedding(4, 4, "poincare", 1.0, root_concept_index=0, has_radius_column=True)
    export_embedding(d_disk, m_d, [f"N{i}" for i in range(4)], [f"N{i}" for i in range(4)], 1, write_tsv=False)
    assert load_embedding(d_disk / "embedding.pt")["metadata"]["representation_format"] == "disk_center_plus_radius"
    with pytest.raises(ValueError):
        export_embedding(d_disk, create_embedding(2, 4, "euclidean"), [True, False], ["a", "b"], 1, write_tsv=False)

    # 4. refit_selected with relative path and geometry="both" rejection
    graph_path, _, _ = rich_dag
    sel_args = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path / "sel_out"),
        experiment_id="sel_rel", training_method="dual_context", geometry="lorentz",
        curvature=0.05, embedding_dim=4, epochs=2, learning_rate=0.02, batch_size=32,
        negative_samples=3, validation_fraction=0.15, eval_interval=1, seed=1, write_tsv=False,
        param=["landmarks=6"],
    )
    train(sel_args)
    sel_dir = output_folder(sel_args, "lorentz")
    with pytest.raises(ValueError, match="selected geometry"):
        train(Args(refit_from=str(sel_dir), geometry="both", output_directory=str(tmp_path / "ref_bad"), experiment_id="r"))
    monkeypatch.chdir(sel_dir.parent)
    rec = refit_selected(Path("lorentz"), Args(output_directory=str(tmp_path / "ref_ok"), experiment_id="r_rel"))
    assert rec["training_scope"] == "full_graph_refit"


def test_audit6_wave1_taxonomy_sql_plp_relations_and_selection(tmp_path):
    """Wave 1 Graph/I/O/SQL/PLP/Selection regression: NULL concept_id, VARCHAR SQL root, pyformat/numeric, Decimal/case-insensitive PLP, invalid_reason."""
    from decimal import Decimal
    import sqlite3
    import sys
    import types
    import duckdb
    import numpy as np
    import polars as pl
    from context.export import concept_labels
    from context.graph import Graph
    from context.hierarchy import integer_id, select_taxonomy, table_taxonomy
    from context.plp import extract_plp_concepts
    from context.relations import load_extra_relationships
    from context.selection import split_edges
    from context.taxonomy import omop_taxonomy, sql_omop_taxonomy

    # 1. integer_id rejects bool; select_taxonomy never truncates string seeds; Graph deduplicates nodes & rejects scope=""
    with pytest.raises(ValueError):
        integer_id(True)
    with pytest.raises(ValueError):
        select_taxonomy(np.array(["a", "b"]), np.array(["a"]), np.array(["b"]), ["apple"], root=None, scope="seeds")
    g_dup = Graph(pl.DataFrame({"parent": ["A"], "child": ["B"], "w": [1]}), nodes=["C", "C", "A"])
    assert g_dup.full_graph.num_nodes() == 3
    e_csv = tmp_path / "e.csv"
    e_csv.write_text("parent,child\n 1 , 2 \n")
    with pytest.raises(ValueError):
        Graph.from_edge_table(e_csv, scope="")
    tbl_pad, ids_pad, _, _ = table_taxonomy(e_csv, id_type="integer")
    assert set(ids_pad.tolist()) == {1, 2} and len(tbl_pad) == 1
    zero_f = tmp_path / "empty.csv"
    zero_f.write_text("")
    with pytest.raises(ValueError):
        table_taxonomy(zero_f)
    with pytest.raises(ValueError):
        concept_labels([1], zero_f)

    # 2. omop_taxonomy drops NULL concept_id & NULL vocabulary_id without float64 precision loss
    c_tsv = tmp_path / "CONCEPT.csv"
    r_tsv = tmp_path / "CONCEPT_RELATIONSHIP.csv"
    big_id = 9007199254740993
    c_tsv.write_text(
        "concept_id\tvocabulary_id\tstandard_concept\tinvalid_reason\n"
        "\tSNOMED\tS\t\n"
        "99\t\tS\t\n"
        "1\tSNOMED\tS\t\n"
        "2\tSNOMED\tS\t\n"
        f"{big_id}\tSNOMED\tS\t\n"
    )
    r_tsv.write_text(
        "concept_id_1\tconcept_id_2\trelationship_id\tinvalid_reason\n"
        "2\t1\tIs a\t\n"
        f"{big_id}\t2\tIs a\t\n"
    )
    tbl_o, ids_o, _ = omop_taxonomy(c_tsv, r_tsv, None, 1, "subtree", vocabulary_id=None, concept_policy="standard")
    assert ids_o.dtype == np.int64 and set(ids_o.tolist()) == {1, 2, big_id} and len(tbl_o) == 2

    # 3. sql_omop_taxonomy handles DuckDB VARCHAR concept_id with >INT32_MAX & NULL concept_id, plus strict pyformat/numeric
    dcon = duckdb.connect()
    try:
        dcon.execute("CREATE TABLE concept(concept_id VARCHAR, vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
        dcon.execute("CREATE TABLE concept_relationship(concept_id_1 VARCHAR, concept_id_2 VARCHAR, relationship_id VARCHAR, invalid_reason VARCHAR)")
        dcon.executemany("INSERT INTO concept VALUES (?,?,?,?)", [
            (None, "SNOMED", "S", ""), ("441840", "SNOMED", "S", ""), ("441841", "SNOMED", "S", ""),
            ("2200000000", "OTHER", "S", ""), ("NON_NUM", "OTHER", "S", ""),
        ])
        dcon.execute("INSERT INTO concept_relationship VALUES ('441841', '441840', 'Is a', '')")
        tbl_d, ids_d, _ = sql_omop_taxonomy(dcon, None, 441840, "subtree", vocabulary_id=None)
        assert set(ids_d.tolist()) == {441840, 441841} and len(tbl_d) == 1
    finally:
        dcon.close()

    # Strict PEP-249 pyformat & numeric & submodule paramstyle
    scon = sqlite3.connect(":memory:")
    scon.execute("CREATE TABLE concept(concept_id INTEGER, vocabulary_id TEXT, standard_concept TEXT, invalid_reason TEXT)")
    scon.execute("CREATE TABLE concept_relationship(concept_id_1 INTEGER, concept_id_2 INTEGER, relationship_id TEXT, invalid_reason TEXT)")
    scon.executemany("INSERT INTO concept VALUES (?,?,?,?)", [(1, "V", "S", ""), (2, "V", "S", "")])
    scon.execute("INSERT INTO concept_relationship VALUES (2, 1, 'Is a', '')")
    try:
        import re
        for style, mod_name in (("pyformat", "_fake_pf.dbapi"), ("numeric", "_fake_num")):
            m_root = types.ModuleType(mod_name.split(".")[0])
            m_leaf = types.ModuleType(mod_name)
            m_leaf.paramstyle = style
            sys.modules[mod_name.split(".")[0]] = m_root
            sys.modules[mod_name] = m_leaf

            class _Cur:
                def __init__(self, inner, st=style):
                    self._inner, self._st = inner, st
                def execute(self, sql, params=()):
                    if self._st == "pyformat":
                        assert isinstance(params, dict) or not params
                        keys = re.findall(r"%\(([^)]+)\)s", sql)
                        self._inner.execute(re.sub(r"%\([^)]+\)s", "?", sql), tuple(params[k] for k in keys))
                    else:
                        self._inner.execute(re.sub(r":\d+", "?", sql), params)
                def fetchall(self): return self._inner.fetchall()
                def fetchmany(self, n): return self._inner.fetchmany(n)
                def close(self): self._inner.close()

            class _Conn:
                def cursor(self): return _Cur(scon.cursor())
            _Conn.__module__ = mod_name
            _, ids_s, _ = sql_omop_taxonomy(_Conn(), None, 1, "subtree", vocabulary_id="V")
            assert set(ids_s.tolist()) == {1, 2}
            sys.modules.pop(mod_name, None)
            sys.modules.pop(mod_name.split(".")[0], None)
    finally:
        scon.close()

    # 4. load_extra_relationships filters OMOP invalid_reason; PLP Decimal & case-insensitive columns; split_edges bounds
    rel_tsv = tmp_path / "rel.tsv"
    rel_tsv.write_text(
        "concept_id_1\trelationship_id\tconcept_id_2\tinvalid_reason\n"
        "10\tFinding site\t500\tD\n"
        "20\tFinding site\t500\tU\n"
        "10\tFinding site\t600\t\n"
    )
    bundle = load_extra_relationships(rel_tsv, ["10", "20"])
    assert bundle is not None and len(bundle["triples"]) == 1

    df_dec = pl.DataFrame({
        "conceptid": pl.Series([Decimal("100"), Decimal("200")], dtype=pl.Decimal(18, 0)),
        "analysisid": [5, 6],
    })
    assert extract_plp_concepts(df_dec, analysis_ids=[5]) == [100]

    from context.dataset import GraphEdges
    with pytest.raises(ValueError, match="validation_fraction"):
        split_edges(GraphEdges(g_dup.full_graph), Args(validation_fraction=0.0))
    with pytest.raises(ValueError, match="validation_fraction"):
        split_edges(GraphEdges(g_dup.full_graph), Args(validation_fraction=0.5))


def test_audit6_wave2_mps_safe_math_lorentz_cones_boxes_and_optim():
    """Wave 2 math/precision regression: MPS-safe clamps & logaddexp, polar lorentz_cone_energy, RowWiseSGD Lorentz/disk, eval & loss guards."""
    import numpy as np
    from context.eval import collision_rate, effective_rank, to_linear_features
    from context.loss import candidate_loss, poincare_embeddings_loss, poincare_original_loss
    from context.model import (
        lorentz_distance, lorentz_pairwise_distance, lorentz_to_poincare,
        pairwise_distance, poincare_logmap0, poincare_to_lorentz,
    )
    from context.optim import RowWiseSGD
    from context.retrieval import edge_index, evaluate, rank_neighbors
    from context.sota import box_intersection, box_log_probability, cone_energy, disk_subsumption_margin, lorentz_cone_energy
    from context.walks import WalkCorpus
    from scipy.sparse import csr_matrix

    # 1. Polar cancellation-free lorentz_cone_energy on colinear outward pairs up to r=1000 & float32 delta>1e19 overflow
    for c, r, dr in ((0.05, 20.0, 0.001), (1.0, 20.0, 0.001), (10.0, 40.0, 0.01), (0.05, 1000.0, 0.1)):
        p = torch.tensor([[r, 0.0, 0.0, 0.0]])
        ch = torch.tensor([[r + dr, 0.0, 0.0, 0.0]])
        with torch.no_grad():
            assert lorentz_cone_energy(p, ch, c, 0.1).item() == 0.0
    # Huge antipodal Lorentz distance does not overflow float32 delta*(delta+2)
    u_big = torch.tensor([[1e8, 0.0, 0.0, 0.0]], dtype=torch.float32)
    assert torch.isfinite(lorentz_distance(u_big, -u_big, curvature=1e3)).all()
    assert torch.isfinite(lorentz_pairwise_distance(torch.randn(3, 4), torch.randn(3, 4, dtype=torch.float16), curvature=1.0)).all()

    # 2. Half-precision maps never overflow/collapse; product no_grad self-distance == 0.0
    assert torch.isfinite(poincare_logmap0(torch.tensor([[0.9999, 0.0]], dtype=torch.float16), 1.0)).all()
    assert torch.isfinite(poincare_to_lorentz(torch.tensor([[0.9999, 0.0]], dtype=torch.float16), 1.0)).all()
    assert float(lorentz_to_poincare(torch.tensor([[300.0, 0.0]], dtype=torch.float16), 1.0)[0, 0].item()) > 0.99
    with torch.no_grad():
        xp = torch.randn(4, 6)
        bs = ([(0, 3), (3, 6)], ["lorentz", "euclidean"], [0.05, 0.0], [1.0, 1.0])
        assert torch.all(pairwise_distance(xp, xp, geometry="product", block_spec=bs).diag() == 0.0)

    # 3. Box intersection & log_probability overflow-free + MPS parity if MPS is available
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        _ = torch.zeros(1, 4, device=dev).clamp(min=0.0)
        p_lo = torch.tensor([[4.0, 0.0, 0.0, 0.0]], device=dev)
        p_hi = torch.tensor([[6.0, 2.0, 2.0, 2.0]], device=dev)
        c_lo = torch.tensor([[4.5, 0.5, 0.5, 0.5]], device=dev)
        c_hi = torch.tensor([[5.5, 1.5, 1.5, 1.5]], device=dev)
        mi, ma = box_intersection(p_lo, p_hi, c_lo, c_hi, beta=0.05)
        assert torch.isfinite(mi).all() and torch.isfinite(ma).all()
        assert torch.isfinite(box_log_probability(p_lo, p_hi, c_lo, c_hi, beta=0.05)).all()
        # MPS clamp cache poison test on cones
        _ = torch.zeros(1, device=dev).clamp(min=0.0)
        pc = torch.tensor([[2.0, 0.5, -0.3, 0.1]], device=dev, requires_grad=True)
        lorentz_cone_energy(pc, pc.detach().clone().requires_grad_(True), 0.05, 0.1).sum().backward()
        assert torch.isfinite(pc.grad).all()
        pp = torch.tensor([[0.5, 0.1, -0.2, 0.3]], device=dev, requires_grad=True)
        cone_energy(pp, pp.detach().clone().requires_grad_(True), 0.05, 0.1).sum().backward()
        assert torch.isfinite(pp.grad).all()

    # 4. Extreme-norm Lorentz retrieval, RowWiseSGD on Lorentz & Poincare disks, eval & loss guards
    pts_ext = np.zeros((10, 4))
    pts_ext[:, 0] = 1e7 + np.arange(10) * 100.0
    res_ext = rank_neighbors(pts_ext, edge_index([[0, 1], [1, 0], [0, 2], [2, 0]], 10), [0], curvature=1e3, geometry="lorentz")
    assert res_ext["mean_rank"] == 1.0 and res_ext["macro_average_precision"] == 1.0

    m_lor = create_embedding(3, 4, "lorentz", curvature=1.0)
    with torch.no_grad():
        m_lor.coordinates().fill_(2.0)
    opt_l = RowWiseSGD(m_lor, lr=0.01)
    m_lor(torch.tensor([[0, 1]])).sum().backward()
    opt_l.step()
    assert float(m_lor.coordinates()[2].norm().item()) > 3.9

    m_pd = create_embedding(3, 4, "poincare", curvature=0.05, has_radius_column=True)
    with torch.no_grad():
        m_pd.coordinates()[:, -1].fill_(5.0)
    opt_pd = RowWiseSGD(m_pd, lr=0.01)
    m_pd(torch.tensor([[0, 1]])).sum().backward()
    opt_pd.step()
    assert torch.allclose(m_pd.coordinates()[:, -1], torch.full((3,), 5.0))

    assert effective_rank(torch.randn(10, 8, dtype=torch.float64) * 1e-20)[0] > 1.0
    assert effective_rank(torch.randn(10, 8, dtype=torch.float64) * 1e160)[0] > 1.0
    assert collision_rate(torch.tensor([[1.00000001, 0.0], [1.00000002, 0.0]], dtype=torch.float64), decimals=8) == 0.0
    lf = to_linear_features(torch.tensor([[1.0, 0.0, 2.0, 0.0]]), geometry="product", metadata={
        "block_slices": [(0, 2), (2, 4)], "block_geoms": ["euclidean", "euclidean"],
        "block_curvatures": [0.0, 0.0], "block_weights": [4.0, 9.0],
    })
    assert abs(float(lf.norm().item()) - math.sqrt(4.0 + 36.0)) < 1e-5

    # Loss, disk_subsumption_margin, WalkCorpus unsorted CSR, bool rejections
    assert torch.isfinite(candidate_loss(torch.tensor([[1e5, 2e5]]), temperature=1e-35))
    with pytest.raises(ValueError):
        poincare_original_loss(torch.randn(2, 2), torch.tensor([True, False]))
    with pytest.raises(ValueError):
        candidate_loss(torch.tensor([[1.0, 2.0]]), temperature=True)
    with pytest.raises(ValueError):
        disk_subsumption_margin(torch.randn(2, 4), torch.randn(2, 4), geometry="product")
    with pytest.raises(ValueError):
        evaluate(np.zeros((3, 2)), "euclidean", [[0, 1]], [[0, 1]], [0], distance_scale=True)
    # Unsorted CSR in WalkCorpus must still classify common neighbors correctly
    unsorted = csr_matrix(([True, True, True, True], [2, 1, 0, 2], [0, 2, 4, 4]), shape=(3, 3))
    unsorted.has_sorted_indices = False
    from context.methods import resolve_method_config
    wc = WalkCorpus(unsorted, Args(training_method="node2vec", geometry="euclidean", return_p=0.25, inout_q=4.0),
                    resolve_method_config(Args(training_method="node2vec", geometry="euclidean", return_p=0.25, inout_q=4.0)))
    assert wc.adjacency.has_sorted_indices


def test_audit6_wave2_io_sql_export_refit_controls_and_validation(rich_dag, tmp_path):
    """Wave 2 I/O/SQL/Export/CLI/Refit/Controls regression."""
    import duckdb
    import numpy as np
    import polars as pl
    import rustworkx as rx
    from context.controls import permute_embedding
    from context.dataset import GraphEdges
    from context.export import atomic_save, export_embedding, file_sha
    from context.hierarchy import integer_id, select_taxonomy
    from context.methods import parse_param_overrides, resolve_product_geometry
    from context.plp import extract_plp_concepts, write_plp_concepts
    from context.refit import refit_selected
    from context.relations import build_sibling_table
    from context.taxonomy import sql_omop_taxonomy
    from context.train import _validate

    # 1. Deterministic atomic_save SHA-256 & str folder support & bool curvature / non-dict payload rejection
    p1, p2 = tmp_path / "d1.pt", tmp_path / "d2.pt"
    atomic_save({"x": torch.zeros(3, 4)}, p1)
    atomic_save({"x": torch.zeros(3, 4)}, p2)
    assert file_sha(p1) == file_sha(p2)
    ed = tmp_path / "str_dir"
    ed.mkdir()
    m = create_embedding(3, 4, "euclidean")
    export_embedding(str(ed), m, ["1", "2", "3"], ["Normal", "Line\u2028sep", "Vtab\x0bhere"], 1, write_tsv=True)
    permute_embedding(ed / "embedding.pt", tmp_path / "perm_unicode", seed=1, write_tsv=True)
    assert len((tmp_path / "perm_unicode" / "labels.tsv").read_text(encoding="utf-8").removesuffix("\n").split("\n")) == 3
    bad_pt = tmp_path / "raw_tensor.pt"
    torch.save(torch.zeros(2, 2), bad_pt)
    with pytest.raises(ValueError, match="Malformed"):
        load_embedding(bad_pt)
    with pytest.raises(ValueError, match="conflicts"):
        export_embedding(ed, create_embedding(3, 4, "euclidean", has_radius_column=True),
                         ["1", "2", "3"], ["1", "2", "3"], 1, provenance={"representation_format": "standard"}, write_tsv=False)

    # 2. sql_omop_taxonomy auto-vocab on REAL, DECIMAL(18,2), and padded/leading-zero VARCHAR
    dcon = duckdb.connect()
    try:
        dcon.execute("CREATE TABLE c_real(concept_id DOUBLE, vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
        dcon.execute("CREATE TABLE r_real(concept_id_1 DOUBLE, concept_id_2 DOUBLE, relationship_id VARCHAR, invalid_reason VARCHAR)")
        dcon.executemany("INSERT INTO c_real VALUES (?,?,?,?)", [(1.0, "SNOMED", "S", ""), (2.0, "SNOMED", "S", "")])
        dcon.execute("INSERT INTO r_real VALUES (2.0, 1.0, 'Is a', '')")
        _, ids_r, _ = sql_omop_taxonomy(dcon, None, 1, "subtree", vocabulary_id=None, concept_table="c_real", relationship_table="r_real")
        assert set(ids_r.tolist()) == {1, 2}

        dcon.execute("CREATE TABLE c_dec(concept_id DECIMAL(18,2), vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
        dcon.execute("CREATE TABLE r_dec(concept_id_1 DECIMAL(18,2), concept_id_2 DECIMAL(18,2), relationship_id VARCHAR, invalid_reason VARCHAR)")
        dcon.executemany("INSERT INTO c_dec VALUES (?,?,?,?)", [(1.00, "SNOMED", "S", ""), (2.00, "SNOMED", "S", "")])
        dcon.execute("INSERT INTO r_dec VALUES (2.00, 1.00, 'Is a', '')")
        _, ids_dec, _ = sql_omop_taxonomy(dcon, None, 1, "subtree", vocabulary_id=None, concept_table="c_dec", relationship_table="r_dec")
        assert set(ids_dec.tolist()) == {1, 2}

        dcon.execute("CREATE TABLE c_pad(concept_id VARCHAR, vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
        dcon.execute("CREATE TABLE r_pad(concept_id_1 VARCHAR, concept_id_2 VARCHAR, relationship_id VARCHAR, invalid_reason VARCHAR)")
        dcon.executemany("INSERT INTO c_pad VALUES (?,?,?,?)", [(" 001 ", "SNOMED", "S", ""), (" 002 ", "SNOMED", "S", ""), ("NON_NUM", "OTHER", "S", "")])
        dcon.execute("INSERT INTO r_pad VALUES (' 002 ', ' 001 ', 'Is a', '')")
        _, ids_p, _ = sql_omop_taxonomy(dcon, None, 1, "subtree", vocabulary_id=None, concept_table="c_pad", relationship_table="r_pad")
        assert set(ids_p.tolist()) == {1, 2}
    finally:
        dcon.close()

    # 3. integer_id np.bool_/inf/None/int64 overflow; select_taxonomy float/bool/mixed-type/unsorted
    for bad_id in (np.bool_(True), torch.tensor(True), float("inf"), None, 1 << 63):
        with pytest.raises(ValueError):
            integer_id(bad_id)
    with pytest.raises(ValueError):
        select_taxonomy(np.array([1, 2, 3], np.int64), np.array([1, 2]), np.array([2, 3]), [2.5], 1, "seeds")
    tbl_uns, ids_uns, _ = select_taxonomy(np.array([3, 1, 2], np.int64), np.array([1, 2]), np.array([2, 3]), None, None, "all")
    assert len(tbl_uns) == 2 and set(ids_uns.tolist()) == {1, 2, 3}
    _, ids_mix, sm_mix = select_taxonomy(np.array(["aaa", "bbb"]), np.array(["aaa"]), np.array(["bbb"]), [1, "bbb"], "aaa", "seeds")
    assert set(ids_mix.tolist()) == {"aaa", "bbb"} and sm_mix["excluded_unknown_ids"] == 1

    # 4. PLP scalar bytes analysis_ids & symlink companion .rds guard; build_sibling_table multi-parent dedup
    assert extract_plp_concepts(pl.DataFrame({"conceptId": [100, 200], "analysisId": [48, 101]}), analysis_ids=b"101") == [200]
    import sqlite3
    plp_d = tmp_path / "plp_dir"
    plp_d.mkdir()
    scon = sqlite3.connect(plp_d / "covariates")
    scon.execute("CREATE TABLE covariateRef(conceptId INTEGER, analysisId INTEGER)")
    scon.execute("INSERT INTO covariateRef VALUES (42, 1)")
    scon.commit(); scon.close()
    (plp_d / "cohorts.rds").write_text("rds")
    sym = tmp_path / "alias_cov"
    sym.symlink_to(plp_d / "covariates")
    with pytest.raises(ValueError, match="differ"):
        write_plp_concepts(sym, plp_d / "cohorts.rds")

    g_mp = rx.PyDiGraph(multigraph=False)
    g_mp.add_nodes_from(list(range(8)))
    # node 0 has 3 parents (1,2,3); p1 & p2 share children {0,4,5}, p3 has {0,6,7}
    g_mp.add_edges_from_no_data([(1, 0), (1, 4), (1, 5), (2, 0), (2, 4), (2, 5), (3, 0), (3, 6), (3, 7)])
    st_mp, sl_mp = build_sibling_table(GraphEdges(g_mp), max_sibs=4, seed=1)
    assert set(int(st_mp[0, k]) for k in range(int(sl_mp[0]))) == {4, 5, 6, 7}

    # 5. CLI/methods/train/refit validation: scalar str param, all-Euclidean product curv, batch_size<=0, model_file="..", tampered selected_epoch
    assert parse_param_overrides(None, "pairs=transitive") == {"pairs": "transitive"}
    for bad_c in ("nan", "-5.0", "0.05"):
        with pytest.raises(ValueError):
            resolve_product_geometry(Args(geometry="product", embedding_dim=8, geometry_param=["block_geometries=euclidean,euclidean", f"block_curvatures={bad_c}"]))
    with pytest.raises(ValueError):
        resolve_product_geometry(Args(geometry="product", embedding_dim=8, method_params='{"block_dims": [null, 4]}'))
    with pytest.raises(ValueError):
        _validate(Args(training_method="landmark", geometry="euclidean", param=["refine_epochs=2"], batch_size=0))
    with pytest.raises(ValueError):
        _validate(Args(training_method="order", geometry="euclidean", param=["mode=vendrov"], batch_size=-1))
    with pytest.raises(ValueError):
        _validate(Args(model_file=".."))
    with pytest.raises(ValueError):
        _validate(Args(geometry="hyperbolic", curvature=None))
    with pytest.raises(ValueError):
        _validate(Args(epochs=True))

    # Tampered selected_epoch in refit_selected
    graph_path, _, _ = rich_dag
    sel = Args(
        graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path / "rf_sel"),
        experiment_id="s1", training_method="sampled", geometry="euclidean",
        embedding_dim=4, epochs=3, burn_in=False, learning_rate=0.05, optimizer="adam",
        negative_samples=3, validation_fraction=0.15, eval_interval=1, seed=1, write_tsv=False,
    )
    train(sel)
    sel_dir = output_folder(sel, "euclidean")
    for bad_ep in (None, -1, 999, True):
        data = json.loads((sel_dir / "training.json").read_text())
        data["selected_epoch"] = bad_ep
        tamp = tmp_path / f"tamp_{bad_ep}"
        tamp.mkdir()
        (tamp / "training.json").write_text(json.dumps(data))
        with pytest.raises(ValueError, match="selected_epoch"):
            refit_selected(tamp, Args(output_directory=str(tmp_path / "rf_out"), experiment_id=f"o_{bad_ep}"))


def test_audit6_wave3_math_mps_and_numerical_stability():
    """Audit #6 Wave 3 regression: loss fp16/extreme-T, cone origin/large-norm, Lorentz self-pair, box C^1, disk Adam, product init, rank/collision/laplacian."""
    import math
    import warnings
    import numpy as np
    import scipy.sparse as sp
    from context.classical import laplacian_coordinates
    from context.eval import collision_rate, effective_rank, hyperbolic_distance, to_linear_features
    from context.loss import candidate_loss, poincare_embeddings_loss
    from context.model import (
        create_embedding, lorentz_distance, lorentz_pairwise_distance,
        pairwise_distance, poincare_to_lorentz, safe_clamp_max, safe_clamp_min,
    )
    from context.optim import make_optimizer
    from context.retrieval import query_rows, rank_neighbors
    from context.sota import box_log_probability, cone_energy, disk_subsumption_margin, lorentz_cone_energy

    # 1. loss.py float16 + extreme temperatures on CPU (and MPS when available)
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        d16 = torch.tensor([[0.5, 1.5], [1.0, 2.0]], dtype=torch.float16, device=dev)
        t16 = torch.tensor([[True, False], [True, False]], device=dev)
        assert torch.isfinite(candidate_loss(d16, temperature=0.5))
        assert torch.isfinite(poincare_embeddings_loss(d16, t16, temperature=0.5))
        for temp in (1e-38, 1e-45, 1e10, 1e40):
            d32 = torch.tensor([[0.5, 1.5, 2.5], [1.0, 0.2, 3.0]], device=dev, requires_grad=True)
            loss = candidate_loss(d32, temperature=temp)
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(d32.grad).all()

    # 2. cone_energy & lorentz_cone_energy origin zero-grad, isometry, and large-norm finite grad
    for dev in devices:
        p0 = torch.zeros((1, 4), device=dev, requires_grad=True)
        ch0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev)
        el = lorentz_cone_energy(p0, ch0, curvature=0.05, aperture=0.1)
        el.backward()
        assert float(el) == 0.0 and float(p0.grad.abs().max()) == 0.0
        with torch.no_grad():
            assert float(lorentz_cone_energy(p0, ch0, curvature=0.05, aperture=0.1)) == 0.0
        p0b = torch.zeros((1, 4), device=dev, requires_grad=True)
        ep = cone_energy(p0b, ch0 * 0.5, curvature=0.05, aperture=0.1)
        ep.backward()
        assert float(ep) == 0.0 and float(p0b.grad.abs().max()) == 0.0
        p_big = torch.tensor([[1e13, 0.0, 0.0]], device=dev, requires_grad=True)
        c_big = torch.tensor([[0.0, 1e13, 0.0]], device=dev, requires_grad=True)
        eb = lorentz_cone_energy(p_big, c_big, curvature=1.0, aperture=0.1)
        eb.backward()
        assert torch.isfinite(eb) and torch.isfinite(p_big.grad).all() and torch.isfinite(c_big.grad).all()

    # 3. lorentz_distance & lorentz_pairwise_distance self-pair large-norm finite grad
    for dev in devices:
        u = torch.tensor([[1e16, 0.0, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        v = torch.tensor([[1e16, 0.0, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        lorentz_distance(u, v, curvature=1.0).backward()
        assert torch.isfinite(u.grad).all() and torch.isfinite(v.grad).all()
    u64 = torch.tensor([[1e150, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    v64 = torch.tensor([[1e150, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    lorentz_pairwise_distance(u64, v64, curvature=1.0).sum().backward()
    assert torch.isfinite(u64.grad).all() and torch.isfinite(v64.grad).all()

    # 4. box_log_probability float64 gradcheck straddling u == -10.0 at temp=10.0
    gap = -10.0 * 10.0 + 2.0 * 0.5772156649015329 * 0.05
    p_lo = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    p_hi = torch.tensor([[gap]], dtype=torch.float64, requires_grad=True)
    c_lo = torch.tensor([[-10.0]], dtype=torch.float64, requires_grad=True)
    c_hi = torch.tensor([[10.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b, c, d: box_log_probability(a, b, c, d, beta=0.05, temp=10.0), (p_lo, p_hi, c_lo, c_hi))

    # 5. MPS safe_clamp_min/max unconditional + pairwise_distance MPS autograd
    if torch.backends.mps.is_available():
        z = torch.zeros((4,), device="mps")
        _ = torch.clamp(z, max=1.0)
        _ = torch.clamp(z, min=1.0)
        assert float(safe_clamp_max(torch.full((4,), 2.0, device="mps"), 1.0 - 1e-7)[0]) < 1.0
        assert float(safe_clamp_min(torch.full((4,), 0.0, device="mps"), 1.0 + 1e-7)[0]) > 1.0
        for g, kw in [
            ("euclidean", {}),
            ("hyperbolic", {"curvature": 1.0}),
            ("lorentz", {"curvature": 1.0}),
            ("product", {"block_spec": ([(0, 2), (2, 4)], ["poincare", "euclidean"], [1.0, 0.0], [1.0, 1.0])}),
        ]:
            xa = (torch.randn(6, 4, device="mps") * 0.2).requires_grad_(True)
            xb = (torch.randn(6, 4, device="mps") * 0.2).requires_grad_(True)
            pairwise_distance(xa, xb, geometry=g, **kw).sum().backward()
            assert torch.isfinite(xa.grad).all() and torch.isfinite(xb.grad).all()

    # 6. _PoincareDiskAdam keeps disk centers strictly inside ball
    m_disk = create_embedding(10, 4, "hyperbolic", 1.0, 0, has_radius_column=True)
    opt = make_optimizer(m_disk, Args(optimizer="adam", sgd_updates="dense", batch_size=4, negative_samples=2), 0.5)
    ed = torch.tensor([[1, 2], [2, 3], [3, 4], [4, 1]])
    for _ in range(8):
        opt.zero_grad()
        (-m_disk(ed).sum()).backward()
        opt.step()
    assert torch.isfinite(m_disk(ed)).all()
    assert float((m_disk.coordinates()[:, :-1].square().sum(-1)).max()) < 1.0

    # 7. ProductManifoldEmbedding high-c reset_parameters + validation
    m_prod = create_embedding(
        32, 32, "product",
        block_slices=[(0, 16), (16, 32)], block_geoms=["poincare", "lorentz"],
        block_curvatures=[10000.0, 1.0], block_weights=[1.0, 1.0],
    )
    assert float((10000.0 * m_prod.coordinates()[:, :16].square().sum(-1)).max()) < 1.0
    assert torch.isfinite(m_prod(torch.tensor([[0, 1], [2, 3]]))).all()
    with pytest.raises(ValueError):
        create_embedding(4, 4, "product", block_slices=[(0, 4)], block_geoms=["lorentz"])
    with pytest.raises(ValueError):
        create_embedding(4, 4, "product", block_slices=[(0, 4)], block_geoms=["euclidean"], block_curvatures=[0.0], block_weights=[-1.0])
    with pytest.raises(ValueError):
        create_embedding(True, 4)

    # 8. laplacian_coordinates >256 self-loop-only, effective_rank 1e305, collision_rate 1e35/1e305, retrieval 1e155 & strict checks
    pts_l, det_l = laplacian_coordinates(sp.eye(300, format="csr", dtype=bool), Args(training_method="laplacian", geometry="euclidean", embedding_dim=4, device="cpu"))
    assert pts_l.shape == (300, 4) and det_l["effective_dimensions"] == 0
    er, _ = effective_rank((torch.randn(1000, 4, dtype=torch.float64) + 1.0) * 1e305)
    assert 3.5 < er <= 4.01
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", RuntimeWarning)
        assert collision_rate(torch.tensor([[1e35, 0.0], [2e35, 0.0]], dtype=torch.float32)) == 0.0
        assert collision_rate(torch.tensor([[1e35, 0.0], [2e35, 0.0]], dtype=torch.bfloat16)) == 0.0
        assert collision_rate(torch.tensor([[1e305, 0.0], [2e305, 0.0]], dtype=torch.float64)) == 0.0
        assert not rec
    adj2 = sp.csr_matrix(([True, True], ([0, 1], [1, 0])), shape=(2, 2))
    assert rank_neighbors(np.array([[1e155, 0.0], [0.0, 1e155]]), adj2, [0, 1], curvature=1.0, geometry="lorentz")["mean_rank"] == 1.0
    with pytest.raises(ValueError, match="overflow"):
        rank_neighbors(np.array([[1.5e308, 1.5e308], [0.0, 1.5e308]]), adj2, [0, 1], curvature=1.0, geometry="lorentz")
    with pytest.raises(ValueError):
        query_rows(adj2, True, 1)
    with pytest.raises(ValueError):
        rank_neighbors(np.zeros((2, 2)), adj2, [0, 1], batch_size=True)
    x6 = torch.randn(2, 6, dtype=torch.float64) * 0.1
    base = {"block_slices": [(0, 2), (2, 4), (4, 6)], "block_geoms": ["hyperbolic", "lorentz", "euclidean"], "block_curvatures": [0.5, 0.25, 0.0]}
    for bad in (
        lambda: to_linear_features(x6, "product", metadata={**base, "block_weights": []}),
        lambda: to_linear_features(x6, "product", metadata={**base, "block_weights": [True, True, True]}),
        lambda: to_linear_features(x6[:, :2], "hyperbolic", curvature=True),
        lambda: to_linear_features(x6[:, :2], "both"),
        lambda: to_linear_features(x6, "product", metadata={**base, "block_geoms": ["product", "lorentz", "euclidean"]}),
        lambda: to_linear_features(x6, "product", metadata={**base, "block_slices": [(0, 99), (2, 4), (4, 6)]}),
        lambda: pairwise_distance(x6[:, :2], x6[:, :2], geometry="product", block_spec=None),
        lambda: hyperbolic_distance(x6[:, :2], x6[:, :2], 1.0, geometry="product"),
        lambda: disk_subsumption_margin(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[0.5, 0.0, 0.2]]), geometry="euclidean", distance_scale=-1.0),
        lambda: disk_subsumption_margin(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[0.5, 0.0, 0.2]]), geometry="poincare", curvature=True),
    ):
        with pytest.raises(ValueError):
            bad()


def test_audit6_wave3_sql_plp_hierarchy_export_and_selection(tmp_path, rich_dag):
    """Audit #6 Wave 3 regression: SQL PG/VARCHAR ambiguity & blank vocab, PLP intermediate symlink & np.bool_, hierarchy non-scalar/narrow-int, export/load & selection."""
    import json
    import sqlite3
    import duckdb
    import numpy as np
    import polars as pl
    from context.dataset import GraphEdges, GraphEmbeddingDataset
    from context.export import export_embedding, file_sha, load_embedding
    from context.graph import Graph
    from context.hierarchy import integer_id, select_taxonomy
    from context.model import create_embedding
    from context.plp import extract_plp_concepts, write_plp_concepts
    from context.selection import split_edges
    from context.taxonomy import sql_omop_taxonomy

    # 1. SQL VARCHAR ambiguity ('1' vs '01'), '-005', blank vocab, and Postgres-like non-aborting transaction
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE concept (concept_id TEXT, vocabulary_id TEXT, standard_concept TEXT, invalid_reason TEXT)")
    con.execute("CREATE TABLE concept_relationship (concept_id_1 TEXT, concept_id_2 TEXT, relationship_id TEXT, invalid_reason TEXT)")
    con.executemany("INSERT INTO concept VALUES (?, ?, 'S', NULL)", [("1", "SNOMED"), ("01", "OTHER"), ("2", "SNOMED")])
    con.execute("INSERT INTO concept_relationship VALUES ('2', '1', 'Is a', NULL)")
    with pytest.raises(ValueError, match="vocabulary_id"):
        sql_omop_taxonomy(con, root=1, scope="subtree")
    con.close()

    dcon = duckdb.connect(":memory:")
    dcon.execute("CREATE TABLE concept (concept_id VARCHAR, vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
    dcon.execute("CREATE TABLE concept_relationship (concept_id_1 VARCHAR, concept_id_2 VARCHAR, relationship_id VARCHAR, invalid_reason VARCHAR)")
    dcon.executemany("INSERT INTO concept VALUES (?, ?, 'S', NULL)", [("-005", "SNOMED"), ("2", "SNOMED"), ("NON_NUM", "RX")])
    dcon.execute("INSERT INTO concept_relationship VALUES ('2', '-005', 'Is a', NULL)")
    _, ids_neg, sm_neg = sql_omop_taxonomy(dcon, root=-5, scope="subtree")
    assert sm_neg["vocabulary_id"] == "SNOMED" and sorted(ids_neg.tolist()) == [-5, 2]
    dcon.execute("DELETE FROM concept; INSERT INTO concept VALUES ('1', '', 'S', NULL), ('2', '', 'S', NULL)")
    with pytest.raises(ValueError, match="vocabulary_id"):
        sql_omop_taxonomy(dcon, root=1, scope="subtree")
    dcon.close()

    # Postgres-like transaction abort simulation on VARCHAR concept_id
    raw_pg = sqlite3.connect(":memory:")
    raw_pg.execute("CREATE TABLE concept (concept_id VARCHAR, vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
    raw_pg.execute("CREATE TABLE concept_relationship (concept_id_1 VARCHAR, concept_id_2 VARCHAR, relationship_id VARCHAR, invalid_reason VARCHAR)")
    raw_pg.executemany("INSERT INTO concept VALUES (?, ?, 'S', NULL)", [("441840", "SNOMED"), ("441841", "SNOMED")])
    raw_pg.execute("INSERT INTO concept_relationship VALUES ('441841', '441840', 'Is a', NULL)")
    class _FakePGCur:
        def __init__(self, parent): self._p = parent; self._c = parent._inner.cursor()
        def execute(self, sql, params=()):
            if self._p.aborted: raise RuntimeError("current transaction is aborted")
            if "concept_id = ?" in sql and params and isinstance(params[0], int):
                self._p.aborted = True
                raise RuntimeError("operator does not exist: character varying = integer")
            return self._c.execute(sql, params)
        def fetchall(self): return self._c.fetchall()
        def fetchmany(self, n=100): return self._c.fetchmany(n)
        def close(self): self._c.close()
    class _FakePGConn:
        def __init__(self, inner): self._inner = inner; self.aborted = False
        def cursor(self): return _FakePGCur(self)
    pg = _FakePGConn(raw_pg)
    _, ids_pg, sm_pg = sql_omop_taxonomy(pg, root=441840, scope="subtree")
    assert not pg.aborted and sm_pg["vocabulary_id"] == "SNOMED" and list(ids_pg) == [441840, 441841]
    raw_pg.close()

    # 2. PLP intermediate symlink named 'covariates' + np.bool_ analysis_ids
    storage = tmp_path / "storage"; storage.mkdir()
    db_file = storage / "shared.sqlite"
    sc = sqlite3.connect(db_file)
    sc.execute("CREATE TABLE covariateRef(conceptId INTEGER, analysisId INTEGER)")
    sc.execute("INSERT INTO covariateRef VALUES (99, 1)")
    sc.commit(); sc.close()
    mid = tmp_path / "mid_plp"; mid.mkdir()
    (mid / "covariates").symlink_to(db_file)
    (mid / "cohorts.rds").write_text("precious")
    outer = tmp_path / "outer_alias"
    outer.symlink_to(mid / "covariates")
    with pytest.raises(ValueError, match="differ"):
        write_plp_concepts(outer, mid / "cohorts.rds")
    assert (mid / "cohorts.rds").read_text() == "precious"
    with pytest.raises(ValueError):
        extract_plp_concepts(pl.DataFrame({"conceptId": [1], "analysisId": [1]}), analysis_ids=np.bool_(True))

    # 3. hierarchy.py non-scalar integer_id & select_taxonomy root/narrow-int seeds
    for non_scalar in (torch.tensor([1]), np.array([1]), np.array([[1]])):
        with pytest.raises(ValueError):
            integer_id(non_scalar)
    with pytest.raises(ValueError):
        select_taxonomy(np.array([1, 2], np.int64), np.array([1]), np.array([2]), None, root=True, scope="subtree")
    with pytest.raises(ValueError):
        select_taxonomy(np.array(["a", "b"], object), np.array(["a"], object), np.array(["b"], object), None, root=1, scope="subtree")
    _, ids_i32, sm_i32 = select_taxonomy(
        np.array([1, 2], np.int32), np.array([1], np.int32), np.array([2], np.int32),
        [1, (1 << 32) + 2], root=1, scope="seeds",
    )
    assert list(ids_i32) == [1] and sm_i32["excluded_unknown_ids"] == 1

    # 4. export.py provenance/generator/np.bool_/malformed payloads
    m = create_embedding(3, 2, "hyperbolic", 1.0, 0)
    with pytest.raises(ValueError, match="payload_sha256"):
        export_embedding(tmp_path / "e_bad", m, [1, 2, 3], ["a", "b", "c"], 1, provenance={"payload_sha256": "x"}, write_tsv=False)
    e_ok = tmp_path / "e_ok"; e_ok.mkdir()
    export_embedding(e_ok, m, (x for x in [1, 2, 3]), (s for s in ["a", "b", "c"]), 1, provenance={"tags": ("a", "b")}, write_tsv=False)
    loaded = load_embedding(e_ok / "embedding.pt", geometry="poincare", curvature=1.0)
    assert loaded["metadata"]["tags"] == ["a", "b"]
    with pytest.raises(ValueError):
        load_embedding(e_ok / "embedding.pt", curvature=np.bool_(True))
    bad_pt = tmp_path / "empty_meta.pt"
    torch.save({"concept_ids": torch.tensor([1, 2]), "embeddings": [[1.0, 2.0]], "metadata": {}}, bad_pt)
    bad_pt.with_suffix(".json").write_text(json.dumps({"payload_sha256": file_sha(bad_pt)}))
    with pytest.raises(ValueError):
        load_embedding(bad_pt)

    # 5. selection.py validation_fraction None/"0.2" and GraphPartition.score bfloat16
    graph_path, _, _ = rich_dag
    g = Graph.load(str(graph_path))
    ds = GraphEmbeddingDataset(g.full_graph, directed=True)
    for bad_vf in (None, "0.2", True):
        with pytest.raises(ValueError):
            split_edges(ds, Args(validation_fraction=bad_vf))
    part = split_edges(ds, Args(validation_fraction=0.2, directed=True, split_seed=1, eval_queries=4, query_seed=1))
    bf_model = create_embedding(ds.num_nodes, 4, "euclidean").to(torch.bfloat16)
    res = part.score(bf_model, "validation")
    assert res["mean_rank"] >= 1.0


def test_audit6_wave3_cli_refit_recovery_walks_panel_and_plot(tmp_path, rich_dag):
    """Audit #6 Wave 3 regression: refit bool/non-iter, train/methods Layer-3 bool, autoencoder batch_size, model_file backslash, recovery/walks corrupt states, panel malformed JSON, example_plot."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import polars as pl
    from context.methods import parse_param_overrides, resolve_method_config
    from context.panel import plan as panel_plan
    from context.recovery import completed_records, recover
    from context.refit import refit, refit_selected
    from context.train import _validate, output_folder, train
    from examples.example_plot import plot_geometry

    # 1. refit bool/non-iterable learning_rates & non-string output_directory/experiment_id
    for bad_lr in ([True], [None], None, 0.01):
        with pytest.raises(ValueError):
            refit(Args(geometry="euclidean"), bad_lr, {"graph_sha256": "x"})

    # 2. _validate extended bool/None/str guards + Layer 3 bool rejection + autoencoder batch_size + backslash model_file
    for bad_args in (
        Args(seed=True),
        Args(query_seed=True),
        Args(split_seed=True),
        Args(burn_in_epochs=True),
        Args(burn_in_lr_divisor=True),
        Args(lr_reduce_patience=True),
        Args(early_stop_patience=True),
        Args(lr_reduce_factor=True),
        Args(learning_rate=None),
        Args(learning_rate="0.02"),
        Args(validation_fraction=None),
        Args(validation_fraction="0.1"),
        Args(training_method="boxes", geometry="euclidean", embedding_dim=4, box_beta=True),
        Args(training_method="fastrp", geometry="euclidean", embedding_dim=4, diffusion_steps=True),
        Args(training_method="autoencoder", geometry="euclidean", param=["decoder=cosine_infonce"], batch_size=0),
        Args(model_file="a\\b.pt"),
    ):
        with pytest.raises(ValueError):
            _validate(bad_args)
    with pytest.raises(ValueError):
        parse_param_overrides(None, 123)
    with pytest.raises(ValueError):
        resolve_method_config(Args(training_method="fastrp", diffusion_steps=True))

    # 3. recovery.py non-dict scheduler, empty state, non-list evaluation_records
    st_dir = tmp_path / "stage"; st_dir.mkdir()
    (st_dir / "identity").write_text("id1")
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
    rng_o = torch.Generator().manual_seed(1)
    rng_n = np.random.default_rng(1)
    class _Stop: pass
    for bad_payload in (
        {"identity": "id1", "model": m.state_dict(), "optimizer": opt.state_dict(),
         "scheduler": [("patience", "corrupted")], "stopper": {}, "order": rng_o.get_state(),
         "negatives": rng_n.bit_generator.state, "state": {"burn_completed": True, "losses": [], "rates": [], "records": [], "kept": [], "best_validation": None, "best_epoch": None, "done": False}},
        {"identity": "id1", "model": m.state_dict(), "optimizer": opt.state_dict(),
         "scheduler": sched.state_dict(), "stopper": {}, "order": rng_o.get_state(),
         "negatives": rng_n.bit_generator.state, "state": {}},
    ):
        torch.save(bad_payload, st_dir / "progress.pt")
        with pytest.raises(ValueError, match="Corrupt recovery checkpoint"):
            recover(st_dir, m, opt, rng_o, rng_n, sched, _Stop())
    comp_dir = tmp_path / "comp"; comp_dir.mkdir()
    (comp_dir / "training.json").write_text(json.dumps({"fit_identity": "id1", "output_sha256": {}, "evaluation_records": "bad"}))
    with pytest.raises(ValueError, match="Malformed training summary"):
        completed_records(comp_dir, "id1")

    # 4. panel.py malformed arms / permutations / unknown settings
    for bad_spec in (
        {"schema": "context-representation-panel/1", "shared": {}, "arms": ["not_a_dict"]},
        {"schema": "context-representation-panel/1", "shared": {}, "arms": [{"name": "a"}]},
        {"schema": "context-representation-panel/1", "shared": {}, "arms": [{"name": "a", "settings": {"unknown_kw": 1}}]},
        {"schema": "context-representation-panel/1", "shared": {"geometry": "euclidean", "training_method": "random", "embedding_dim": 4, "eval_interval": 0}, "arms": [{"name": "a", "settings": {}}], "permutations": None},
        {"schema": "context-representation-panel/1", "shared": {"geometry": "euclidean", "training_method": "random", "embedding_dim": 4, "eval_interval": 0}, "arms": [{"name": "a", "settings": {}}], "permutations": [{"matching": "none", "seed": 1}]},
    ):
        p = tmp_path / f"bad_panel_{abs(hash(json.dumps(bad_spec, sort_keys=True)))}.json"
        p.write_text(json.dumps(bad_spec))
        with pytest.raises(ValueError):
            panel_plan(p)

    # 5. example_plot.py all-null/all-string loss and negative loss
    df_null = pl.DataFrame({
        "embedding_dim": [4, 4], "negative_samples": [2, 2], "directed": [False, False],
        "experiment_id": ["e1", "e1"], "epoch": [1, 2], "burn_in_epochs": [0, 0],
        "mean_rank": [3.0, 2.0], "loss": [None, None],
    })
    plot_geometry(df_null, "euclidean")
    plot_geometry(df_null.with_columns(pl.Series("loss", ["", ""])), "euclidean")
    plot_geometry(df_null.with_columns(pl.Series("loss", [-2.5, -0.5])), "euclidean")


def test_audit6_wave4_math_mps_poincare_optim_and_numerical(tmp_path):
    """Audit #6 Wave 4 regression: f16/bf16 cdist & losses, MPS hypll/normalize/box poison immunity, high-c Poincare init, overlap slices, r=1e154 Lorentz, logmap0 & collision_rate."""
    import math
    import warnings
    import numpy as np
    from context.autoencoder import _safe_l2_normalize
    from context.eval import collision_rate
    from context.loss import candidate_loss, poincare_embeddings_loss, poincare_original_loss
    from context.model import (
        ProductManifoldEmbedding, create_embedding, lorentz_logmap0,
        lorentz_pairwise_distance, pairwise_distance, poincare_logmap0, poincare_to_lorentz,
    )
    from context.optim import make_optimizer
    from context.retrieval import edge_index, rank_neighbors
    from context.sota import (
        box_intersection, box_log_probability, cone_energy, disk_subsumption_margin,
        lorentz_cone_energy, split_box_coordinates,
    )
    from context.train import train

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dt in (torch.float16, torch.bfloat16):
        x = torch.randn(4, 6, dtype=dt) * 0.1
        spec = ([(0, 2), (2, 4), (4, 6)], ["euclidean", "hyperbolic", "lorentz"], [0.0, 1.0, 0.5], [1.0, 1.5, 2.0])
        for g, kw in [("euclidean", {}), ("hyperbolic", {"curvature": 1.0}), ("lorentz", {"curvature": 1.0}), ("product", {"block_spec": spec})]:
            d = pairwise_distance(x, x, geometry=g, **kw)
            assert torch.isfinite(d).all() and d.dtype == dt

    for dev in devices:
        xm = (torch.randn(4, 6, device=dev) * 0.1).half().requires_grad_(True)
        spec = ([(0, 2), (2, 4), (4, 6)], ["euclidean", "hyperbolic", "lorentz"], [0.0, 1.0, 0.5], [1.0, 1.5, 2.0])
        pairwise_distance(xm, xm, geometry="product", block_spec=spec).sum().backward()
        assert torch.isfinite(xm.grad).all()
        for dt in (torch.float16, torch.bfloat16):
            dl = torch.tensor([[0.5, 1.0], [1.0, 0.2]], device=dev, dtype=dt, requires_grad=True)
            tl = torch.tensor([[True, False], [False, True]], device=dev)
            lo = poincare_original_loss(dl, tl); lo.backward()
            assert torch.isfinite(lo) and torch.isfinite(dl.grad).all()
        dh = torch.tensor([[2e38, -2e38]], device=dev, dtype=torch.float32, requires_grad=True)
        lh = candidate_loss(dh, temperature=1.0); lh.backward()
        assert torch.isfinite(lh) and torch.isfinite(dh.grad).all()
        d16 = torch.tensor([[0.5, 0.5, 1.0]], device=dev, dtype=torch.float16, requires_grad=True)
        l16 = candidate_loss(d16, temperature=1e-6); l16.backward()
        assert torch.isfinite(l16) and torch.isfinite(d16.grad).all()
        assert float(candidate_loss(torch.tensor([[1.0, 2.0]], device=dev), temperature=1e-35)) < 1e-5
        assert float(candidate_loss(torch.tensor([[2.0, 1.0]], device=dev), temperature=1e-35)) > 1e20
        for fn in (cone_energy, lorentz_cone_energy):
            p = torch.tensor([[0.3, 0.1, 0.0]], device=dev, dtype=torch.float16, requires_grad=True)
            c = torch.tensor([[0.3, 0.1, 0.0]], device=dev, dtype=torch.float16, requires_grad=True)
            e = fn(p, c, curvature=1.0, aperture=0.1); e.sum().backward()
            assert torch.isfinite(e).all() and torch.isfinite(p.grad).all() and torch.isfinite(c.grad).all()

    # Product hyperbolic near-boundary parity, r=1e154 Lorentz retrieval, r=1e19/1e154 pairwise
    pts_b = np.array([[0.9, 0.0], [-0.99999999999, 0.0], [1.0 - 1e-15, 0.0]], dtype=np.float64)
    assert rank_neighbors(pts_b, edge_index([(0, 1)], 3), [0], geometry="product", block_spec=([(0, 2)], ["hyperbolic"], [1.0], [1.0]))["mean_rank"] == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        pts154 = np.array([[1.0e154, 0.0], [0.99e154, 0.0], [0.5e154, 0.0]], dtype=np.float64)
        assert rank_neighbors(pts154, edge_index([(0, 1)], 3), [0], curvature=1.0, geometry="lorentz")["mean_rank"] == 1.0
        assert rank_neighbors(pts154, edge_index([(0, 1)], 3), [0], curvature=10.0, geometry="lorentz")["mean_rank"] == 1.0
        assert collision_rate(torch.tensor([[3.4028234e38, 0.0], [3.4028232e38, 0.0]], dtype=torch.float32), decimals=-2) in (0.0, 1.0)
        assert collision_rate(torch.tensor([[1e6, 0.0], [1e6 + 1.0, 0.0]], dtype=torch.float32), decimals=35) == 0.0
    for dt, r in ((torch.float32, 1e19), (torch.float64, 1e154)):
        u = torch.tensor([[r, 0.0, 0.0], [r, 0.0, 0.0]], dtype=dt)
        v = torch.tensor([[r, 0.0, 0.0], [-r, 0.0, 0.0]], dtype=dt)
        with torch.no_grad():
            dm = lorentz_pairwise_distance(u, v, curvature=10.0)
            assert torch.isfinite(dm).all() and float(dm[0, 0]) == 0.0 and float(dm[0, 1]) > 20.0

    # High-c logmap0 & f64 boundary, high-c Poincare init, overlap/subnormal/bool rejections
    x_hc = torch.tensor([[0.5 / math.sqrt(1e12), 0.0, 0.0]], dtype=torch.float64)
    assert abs(poincare_logmap0(x_hc, 1e12).norm().item() - (2 / 1e6) * math.atanh(0.5)) < 1e-18
    assert abs(lorentz_logmap0(x_hc, 1e12).norm().item() - math.asinh(0.5) / 1e6) < 1e-18
    xb64 = torch.tensor([[1.0 - 1e-8, 0.0]], dtype=torch.float64)
    assert abs(poincare_logmap0(xb64, 1.0).norm().item() - 2.0 * math.atanh(1.0 - 1e-8)) < 1e-10
    m_hc = create_embedding(24, 128, "poincare", curvature=1e6, root_concept_index=0)
    assert float((torch.linalg.vector_norm(m_hc.coordinates().detach().double(), dim=-1) * 1e3).max()) < 0.05

    for bad in (
        lambda: ProductManifoldEmbedding(10, 6, block_slices=[(0, 4), (2, 6)], block_geoms=["hyperbolic", "hyperbolic"], block_curvatures=[1e6, 1e-4], block_weights=[1.0, 1.0]),
        lambda: create_embedding(4, 4, "lorentz", curvature=1e-40),
        lambda: create_embedding(4, 4, "hyperbolic", curvature=1e-40),
        lambda: create_embedding(4, 4, "euclidean", root_concept_index=True),
        lambda: poincare_to_lorentz(torch.tensor([[0.5, 0.5]]), curvature=1e-40),
        lambda: candidate_loss(torch.tensor([[0.1, 0.5]]), temperature=np.bool_(True)),
        lambda: candidate_loss(torch.tensor([[0.1, 0.5]]), temperature=torch.tensor(True)),
        lambda: box_intersection(torch.zeros(2, 4), torch.ones(2, 4), torch.zeros(2, 4), torch.ones(2, 4), beta=np.bool_(True)),
        lambda: box_log_probability(torch.zeros(2, 4), torch.ones(2, 4), torch.zeros(2, 4), torch.ones(2, 4), temp=np.bool_(True)),
        lambda: disk_subsumption_margin(torch.tensor(1.0), torch.tensor(1.0)),
        lambda: collision_rate(torch.tensor([1.0, 2.0])),
        lambda: collision_rate(torch.zeros(2, 2), decimals=True),
    ):
        with pytest.raises(ValueError):
            bad()

    if torch.backends.mps.is_available():
        edges_csv = tmp_path / "mps_edges.csv"
        edges_csv.write_text("parent,child\n" + "\n".join(f"{(i-1)//2},{i}" for i in range(1, 16)) + "\n")
        _ = torch.zeros((16, 1), device="mps").clamp_min(0.0)
        _ = torch.zeros((19, 2), device="mps").clamp(min=-10.0 + 4.9e-7, max=6.0 - 4.9e-7)
        for opt_name in ("sgd", "adam"):
            train(Args(
                output_directory=str(tmp_path), experiment_id=f"mps_poison_{opt_name}", edges=str(edges_csv), id_type="integer",
                training_method="contrastive", geometry="poincare", optimizer=opt_name, device="mps",
                embedding_dim=8, epochs=2, burn_in=False, batch_size=4, negative_samples=3,
                learning_rate=0.05, eval_interval=0, seed=7, write_tsv=False,
            ))
        assert torch.isfinite(_safe_l2_normalize(torch.zeros((16, 8), device="mps"))).all()
        emb_b = torch.tensor([[0.0, 0.0, -20.0, 20.0]] * 19, dtype=torch.float32)
        _, hi_cpu = split_box_coordinates(emb_b)
        _, hi_mps = split_box_coordinates(emb_b.to("mps"))
        assert float((hi_mps.cpu() - hi_cpu).abs().max()) == 0.0


def test_audit6_wave4_io_sql_plp_hierarchy_and_export(tmp_path, rich_dag):
    """Audit #6 Wave 4 regression: load_model dtype preservation, symlink loops, uint64/int64 >2^53, SQLite TEXT+REAL ambiguity, concept_labels generator, complex128 & product export."""
    import argparse
    import json
    import sqlite3
    import numpy as np
    import polars as pl
    from context.dataset import GraphEmbeddingDataset
    from context.export import concept_labels, export_embedding, file_sha, load_embedding, load_model, save_checkpoint
    from context.graph import Graph
    from context.hierarchy import integer_id, select_taxonomy
    from context.model import create_embedding
    from context.plp import extract_plp_concepts, write_plp_concepts
    from context.selection import split_edges
    from context.taxonomy import sql_omop_taxonomy

    # 1. load_model preserves float64 near Poincare boundary
    m64 = create_embedding(3, 2, "hyperbolic", curvature=1.0, root_concept_index=0).to(dtype=torch.float64)
    with torch.no_grad():
        m64.coordinates()[1] = torch.tensor([1.0 - 1e-9, 0.0], dtype=torch.float64)
    ckpt = tmp_path / "m64.pt"
    save_checkpoint(ckpt, m64, argparse.Namespace(), 1, [0.1])
    m64_l = load_model(ckpt)
    assert m64_l.coordinates().dtype == torch.float64 and float(m64_l.coordinates()[1].square().sum()) < 1.0

    # 2. write_plp_concepts symlink loops -> ValueError (not RuntimeError), and 0-D tensor analysis_ids
    la, lb = tmp_path / "loop_a", tmp_path / "loop_b"
    la.symlink_to(lb); lb.symlink_to(la)
    with pytest.raises(ValueError):
        write_plp_concepts(la, tmp_path / "out.csv")
    with pytest.raises(ValueError):
        extract_plp_concepts(pl.DataFrame({"conceptId": [1], "analysisId": [1]}), analysis_ids=torch.tensor(True))
    assert extract_plp_concepts(pl.DataFrame({"conceptId": [10], "analysisId": [1]}), analysis_ids=torch.tensor(1)) == [10]

    # 3. select_taxonomy high uint64, mixed uint64/int64 >2^53, object-int bool, integer_id 0-D object bool & torch 1e20
    vu = np.array([2**63 + 5, 2**63 + 6], dtype=np.uint64)
    _, iu, _ = select_taxonomy(vu, vu[:1], vu[1:], None, 2**63 + 5, "subtree")
    assert len(iu) == 2
    vm = np.array([2**60 + 1, 2**60 + 2, 2**60 + 3], dtype=np.uint64)
    _, _, sm_m = select_taxonomy(vm, np.array([2**60 + 1], dtype=np.int64), np.array([2**60 + 2], dtype=np.int64), None, None, "all")
    assert sm_m["edges"] == 1
    for bad_id in (np.array(True, dtype=object), torch.tensor(1e20, dtype=torch.float64)):
        with pytest.raises(ValueError):
            integer_id(bad_id)
    with pytest.raises(ValueError):
        select_taxonomy(np.array([1, 2], dtype=object), np.array([1], dtype=object), np.array([2], dtype=object), None, root=True, scope="subtree")

    # 4. SQLite row-1 TEXT + row-2 REAL ambiguity + non-str vocabulary_id
    scon = sqlite3.connect(":memory:")
    scon.execute("CREATE TABLE concept (concept_id, vocabulary_id TEXT, standard_concept TEXT, invalid_reason TEXT)")
    scon.execute("CREATE TABLE concept_relationship (concept_id_1, concept_id_2, relationship_id TEXT, invalid_reason TEXT)")
    scon.executemany("INSERT INTO concept VALUES (?, ?, 'S', NULL)", [("441840", "V1"), (441840.0, "V2")])
    with pytest.raises(ValueError, match="vocabulary_id"):
        sql_omop_taxonomy(scon, root=441840, scope="subtree")
    with pytest.raises(ValueError, match="vocabulary_id"):
        sql_omop_taxonomy(scon, root=441840, vocabulary_id=123, scope="subtree")
    scon.close()

    # 5. concept_labels generator, export int64 overflow, np.complex128 rejection
    cm = tmp_path / "concept.tsv"
    cm.write_text("concept_id\tconcept_name\n10\tAlpha\n20\tBeta\n")
    assert concept_labels((x for x in [10, 20, 30]), cm) == ["Alpha", "Beta", "30"]
    with pytest.raises(ValueError):
        export_embedding(tmp_path / "ovf", create_embedding(2, 2, "euclidean"), [1 << 63, 2], ["a", "b"], 1, write_tsv=False)
    graph_path, _, _ = rich_dag
    g = Graph.load(str(graph_path))
    ds = GraphEmbeddingDataset(g.full_graph, directed=True)
    with pytest.raises(ValueError):
        split_edges(ds, Args(validation_fraction=np.complex128(0.2 + 99j)))
    with pytest.raises(ValueError):
        GraphEmbeddingDataset(g.full_graph, num_negative_samples=True)


def test_audit6_wave4_walks_recovery_methods_train_refit_and_panel(tmp_path, rich_dag):
    """Audit #6 Wave 4 regression: walk vector_size mismatch, completed_records traversal/empty, NumPy 2.x Layer-3 bool/None, NumPy scalars in train, refit/panel/plot/search."""
    import json
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    import polars as pl
    from context.methods import resolve_method_config
    from context.panel import plan as panel_plan
    from context.recovery import completed_records
    from context.refit import refit
    from context.train import _validate, train
    from examples.example_parameter_search import cached_metrics
    from examples.example_plot import plot_geometry

    # 1. completed_records rejects empty output_sha256 & path traversal
    (tmp_path / "outside.txt").write_text("secret")
    sub = tmp_path / "run"; sub.mkdir()
    (sub / "training.json").write_text(json.dumps({"fit_identity": "id1", "evaluation_records": [], "output_sha256": {}}))
    with pytest.raises(ValueError):
        completed_records(sub, "id1")
    (sub / "training.json").write_text(json.dumps({
        "fit_identity": "id1", "evaluation_records": [],
        "output_sha256": {"embedding.pt": "x", "embedding.json": "x", "../outside.txt": "y"},
    }))
    with pytest.raises(ValueError):
        completed_records(sub, "id1")

    # 2. NumPy 2.x np.bool_, None on non-optional legacy fields, walk_fresh_epochs=0
    for bad_a in (
        Args(training_method="autoencoder", geometry="euclidean", gae_negatives=np.bool_(True)),
        Args(training_method="walks", geometry="euclidean", return_p=np.bool_(True)),
        Args(training_method="cones", geometry="hyperbolic", cone_aperture=None),
        Args(training_method="walks", geometry="euclidean", walk_fresh_epochs=0),
    ):
        with pytest.raises(ValueError):
            resolve_method_config(bad_a)

    # 3. _validate extended guards & NumPy scalars in train() + cached_metrics normalization
    for bad_v in (
        Args(experiment_id=".."),
        Args(experiment_id="a/b"),
        Args(model_file="a\x00b.pt"),
        Args(device="bogus"),
        Args(device=None),
        Args(seed=-1),
        Args(query_seed=-1),
        Args(training_method=[]),
        Args(geometry="euclidean", curvature=float("nan")),
        Args(geometry="product", embedding_dim=None),
        Args(geometry="product", embedding_dim=True, geometry_param=["blocks=euclidean"]),
    ):
        with pytest.raises(ValueError):
            _validate(bad_v)

    graph_path, _, _ = rich_dag
    np_args = Args(
        output_directory=str(tmp_path / "np_run"), experiment_id="np_sc", graph_file=str(graph_path),
        training_method="sampled", geometry="poincare", euclidean_root="trainable",
        embedding_dim=np.int64(4), epochs=np.int64(2), burn_in=False, batch_size=np.int64(8),
        negative_samples=np.int64(3), learning_rate=np.float32(0.02), optimizer="adam",
        eval_interval=1, seed=np.int64(1), write_tsv=False,
    )
    train(np_args)
    from context.export import file_sha
    assert cached_metrics(np_args, file_sha(graph_path)) is not None

    # 4. refit dict learning_rates / non-dict selection_identity, panel list_methods & unhashable perm arm, empty plot_geometry
    with pytest.raises(ValueError):
        refit(Args(geometry="euclidean"), {0.01: "x"}, None)
    with pytest.raises(ValueError):
        refit(Args(geometry="euclidean"), [0.01], "not_a_dict")
    for bad_panel in (
        {"schema": "context-representation-panel/1", "shared": {"list_methods": True}, "arms": [{"name": "a", "settings": {}}]},
        {"schema": "context-representation-panel/1", "shared": {"geometry": "euclidean", "training_method": "random", "embedding_dim": 4, "eval_interval": 0}, "arms": [{"name": "a", "settings": {}}], "permutations": [{"arm": [], "matching": "none", "seed": 1}]},
    ):
        pp = tmp_path / f"bp_{abs(hash(json.dumps(bad_panel, sort_keys=True)))}.json"
        pp.write_text(json.dumps(bad_panel))
        with pytest.raises(ValueError):
            panel_plan(pp)
    with pytest.raises(ValueError):
        plot_geometry(pl.DataFrame({"embedding_dim": [], "negative_samples": [], "directed": [], "experiment_id": [], "epoch": [], "burn_in_epochs": [], "mean_rank": []}), "euclidean")

    # 5. walk.model vector_size mismatch rejected before overwrite/broadcast
    pytest.importorskip("gensim")
    from gensim.models import Word2Vec
    from context.dataset import GraphEdges
    from context.graph import Graph
    from context.walks import walk_coordinates

    g = Graph.load(str(graph_path))
    ds = GraphEdges(g.full_graph, directed=True)
    wstage = tmp_path / "wstage"; wstage.mkdir()
    wmod = Word2Vec(sentences=[["N0", "N1", "N2"]], vector_size=1, window=2, min_count=1, epochs=1)
    wmod.context_walk_epoch = 1
    wmod.save(str(wstage / "walk.model"), separately=[])
    with pytest.raises(ValueError, match="Incompatible"):
        walk_coordinates(ds, Args(training_method="deepwalk", geometry="euclidean", embedding_dim=8, walk_epochs=2), wstage)


def test_audit6_wave5_math_mps_poincare_cones_boxes(rich_dag, tmp_path):
    """Audit #6 Wave 5: MPS safe_clamp NaN, cancellation-free Mobius add, extreme cone/box/loss/eval, and high-c SOTA init."""
    import warnings
    import numpy as np
    from context.eval import _check_points, collision_rate, evaluate_mean_rank_and_map
    from context.loss import poincare_original_loss
    from context.model import (
        EuclideanEmbedding,
        create_embedding,
        lorentz_to_poincare,
        poincare_euc_to_tangent,
        poincare_expmap,
        poincare_expmap0,
        poincare_mobius_add,
        poincare_project,
        safe_clamp,
        safe_clamp_max,
        safe_clamp_min,
    )
    from context.optim import RowWiseSGD
    from context.retrieval import evaluate, rank_neighbors
    from context.sota import box_intersection, box_log_probability, lorentz_cone_energy

    # 1. MPS safe_clamp NaN preservation (Metal minNum previously swallowed NaN)
    if torch.backends.mps.is_available():
        t_nan = torch.tensor([float("nan"), -5.0, 0.5, 5.0], device="mps", dtype=torch.float32)
        assert torch.isnan(safe_clamp_min(t_nan, 0.0)[0]).item()
        assert torch.isnan(safe_clamp_max(t_nan, 1.0)[0]).item()
        assert torch.isnan(safe_clamp(t_nan, 0.0, 1.0)[0]).item()
        assert safe_clamp(t_nan, 0.0, 1.0)[1:].cpu().tolist() == [0.0, 0.5, 1.0]

    # 2. Cancellation-free poincare_mobius_add, overflow/f16-safe poincare ops & lorentz_to_poincare, RowWiseSGD huge grad
    x_a = torch.tensor([[0.9999, 0.0]], dtype=torch.float32)
    assert torch.allclose(poincare_mobius_add(x_a, -x_a, 1.0), torch.zeros_like(x_a), atol=1e-7)
    assert poincare_mobius_add(x_a, torch.tensor([[-0.9998, 0.0]]), 1.0)[0, 0].item() > 0.3
    z16 = torch.zeros((2, 4), dtype=torch.float16)
    for out in (
        poincare_project(z16, 1.0), poincare_expmap0(z16, 1.0),
        poincare_expmap(z16, z16, 1.0), poincare_mobius_add(z16, z16, 1.0),
        poincare_euc_to_tangent(z16, z16, 1.0),
    ):
        assert torch.isfinite(out).all()
    big_v = torch.tensor([[1e20, 0.0], [3e38, 3e38]], dtype=torch.float32)
    assert torch.isfinite(poincare_project(big_v, 1.0)).all()
    assert poincare_expmap0(big_v, 1.0)[0, 0].item() > 0.99
    assert poincare_expmap(torch.tensor([[0.1, 0.0], [0.1, 0.0]]), big_v, 1.0, step_scale=-20.0)[0, 0].item() < -0.9
    assert abs(lorentz_to_poincare(torch.tensor([[1e20, 0.0]]), curvature=1.0)[0, 0].item() - 1.0) < 1e-6

    m_p = create_embedding(4, 2, geometry="hyperbolic", curvature=1.0)
    opt = RowWiseSGD(m_p, lr=20.0)
    m_p.coordinates().grad = torch.full_like(m_p.coordinates(), 1e38)
    opt.step()
    assert torch.isfinite(m_p.coordinates()).all()

    # 3. poincare_original_loss extreme finite values & lorentz_cone_energy extreme f32/f64 + gradcheck
    for dt, val in ((torch.float32, 2e38), (torch.float64, 1e308)):
        d_t = torch.tensor([val, -val], dtype=dt, requires_grad=True)
        lv = poincare_original_loss(d_t, torch.tensor([True, False]))
        assert torch.isfinite(lv).item()
        lv.backward()
        assert torch.isfinite(d_t.grad).all()
    for dt, r, c in ((torch.float32, 1e19, 10.0), (torch.float32, 1e35, 1.0), (torch.float64, 1e154, 1.0)):
        p = torch.tensor([[r, 0.0], [0.0, r]], dtype=dt, requires_grad=True)
        q = torch.tensor([[r * 1.1, r * 0.5], [r, -r]], dtype=dt, requires_grad=True)
        en = lorentz_cone_energy(p, q, curvature=c, aperture=0.1)
        assert torch.isfinite(en).all()
        en.sum().backward()
        assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()

    # 4. box_intersection / box_log_probability extreme f16/f32 & scalar validation
    lo_a = torch.tensor([[3500.0, -3500.0]], dtype=torch.float16, requires_grad=True)
    hi_a = torch.tensor([[3600.0, -3400.0]], dtype=torch.float16, requires_grad=True)
    lo_b = torch.tensor([[3510.0, -3490.0]], dtype=torch.float16, requires_grad=True)
    hi_b = torch.tensor([[3590.0, -3410.0]], dtype=torch.float16, requires_grad=True)
    assert torch.isfinite(box_log_probability(lo_a, hi_a, lo_b, hi_b, beta=0.05, temp=0.25)).all()
    assert torch.isfinite(box_log_probability(lo_a.float(), hi_a.float(), lo_b.float(), hi_b.float(), beta="0.05", temp="0.25")).all()
    for bad in ("bad", torch.tensor(1 + 0j), np.array(1 + 0j), np.array(True)):
        with pytest.raises(ValueError):
            box_log_probability(lo_a.float(), hi_a.float(), lo_b.float(), hi_b.float(), beta=bad)
    big_b = torch.tensor([[1e30]], dtype=torch.float32)
    assert all(torch.isfinite(t).all() for t in box_intersection(big_b, big_b + 1e29, big_b, big_b + 1e29, beta=1e-10))

    # 5. _check_points f16, collision_rate extreme decimals, complex/non-int retrieval & EuclideanEmbedding
    _check_points(torch.tensor([[500.0, 0.0]], dtype=torch.float16), 1e-6, geometry="hyperbolic")
    with pytest.raises(ValueError):
        _check_points(torch.tensor([[1e-4, 0.0]], dtype=torch.float16), 1e10, geometry="hyperbolic")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for dec in (309, 400, 1000, -10, -25, -400):
            assert 0.0 <= collision_rate(torch.tensor([[1.0, 2.0], [1.0, 2.0]]), decimals=dec) <= 1.0
            assert 0.0 <= collision_rate(torch.tensor([[10, 20], [10, 20]], dtype=torch.int64), decimals=dec) <= 1.0
        assert not w
    for bad in (1 + 0j, np.complex128(1 + 0j), torch.tensor(1 + 0j), np.array(1 + 0j), np.array(True)):
        with pytest.raises(ValueError):
            EuclideanEmbedding(4, 2, distance_scale=bad)
    graph_path, _, _ = rich_dag
    from context.dataset import GraphEmbeddingDataset
    from context.graph import Graph
    ds = GraphEmbeddingDataset(Graph.load(str(graph_path)).full_graph)
    with pytest.raises(ValueError):
        evaluate_mean_rank_and_map(ds, torch.zeros((ds.num_nodes, 2)), ds.num_nodes, batch_size=1.5, geometry="euclidean")
    with pytest.raises(ValueError):
        rank_neighbors(np.zeros((ds.num_nodes, 2)), ds.adjacency(False), np.array([0]), geometry="euclidean", batch_size=1.5)
    with pytest.raises(ValueError):
        evaluate(np.zeros((ds.num_nodes, 2)), "euclidean", [(0, 1)], [(0, 1)], np.array([0]), distance_scale=torch.tensor(1 + 0j))

    # 6. High-curvature Poincaré & product SOTA init stays strictly inside open ball without boundary collapse
    for meth, geom, gprm, prm in (
        ("contrastive", "poincare", [], ["pairs=transitive", "init_mode=random", "landmarks=6"]),
        ("dual_context", "poincare", [], ["landmarks=6"]),
        ("disks", "poincare", [], ["init_mode=random", "landmarks=6"]),
        ("dual_context", "product", ["blocks=poincare:4@100.0,euclidean:2"], ["landmarks=6"]),
    ):
        a = Args(
            graph_file=str(graph_path), graph_id="full", output_directory=str(tmp_path),
            experiment_id=f"hc_{meth}_{geom}", training_method=meth, geometry=geom,
            curvature=100.0, embedding_dim=6, epochs=2, learning_rate=0.01,
            batch_size=32, negative_samples=4, eval_interval=0, seed=5, write_tsv=False,
            param=prm, geometry_param=gprm,
        )
        train(a)
        art = load_embedding(output_folder(a, geom) / "embedding.pt")
        assert torch.isfinite(art["embeddings"]).all()


def test_audit6_wave5_io_hierarchy_plp_export_dataset(tmp_path):
    """Audit #6 Wave 5: hierarchy object/float/0-d guards, PLP 2**63/complex, export float/f16, dataset/controls/landmarks."""
    import hashlib
    import numpy as np
    import rustworkx as rx
    from context.controls import permute_embedding
    from context.dataset import GraphEdges, GraphEmbeddingDataset
    from context.export import export_embedding
    from context.hierarchy import integer_id, select_taxonomy
    from context.landmarks import landmark_distances
    from context.model import EuclideanEmbedding, create_embedding
    from context.plp import extract_plp_concepts

    # 1. hierarchy 0-d complex/bool & object-dtype [True, 1, 2] preservation
    for bad in (torch.tensor(1 + 0j), torch.tensor(True), np.array(1 + 0j)):
        with pytest.raises(ValueError):
            integer_id(bad)
    v_obj = np.array([1, 2, 3], dtype=object)
    _, ret_ids, _ = select_taxonomy(v_obj, np.array([1, 1], dtype=object), np.array([2, 3], dtype=object), [True, 1, 2], 1, "seeds")
    assert 1 in ret_ids.tolist() and 2 in ret_ids.tolist()
    v_flt = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    with pytest.raises(ValueError):
        select_taxonomy(v_flt, np.array([1.0]), np.array([2.0]), [torch.tensor(True)], 1.0, "seeds")
    with pytest.raises(ValueError):
        select_taxonomy(v_flt, np.array([1.0]), np.array([2.0]), None, torch.tensor(1 + 0j), "all")

    # 2. PLP np.float64(2**63) & complex analysis_ids
    with pytest.raises(ValueError):
        extract_plp_concepts({"conceptId": [np.float64(2**63)]})
    for bad_aid in (1 + 0j, np.complex128(1 + 0j), torch.tensor(1 + 0j)):
        with pytest.raises(ValueError):
            extract_plp_concepts({"conceptId": [1], "analysisId": [1]}, analysis_ids=bad_aid)

    # 3. export float nodes rejected & f16 double-rounding curvature accepted
    m_e = EuclideanEmbedding(3, 2)
    export_embedding(tmp_path / "exp_f", m_e, [1, 2, 3], ["a", "b", "c"], 1, write_tsv=False)
    pt_p = tmp_path / "exp_f" / "embedding.pt"
    js_p = tmp_path / "exp_f" / "embedding.json"
    pl_d = torch.load(pt_p, weights_only=True)
    pl_d["metadata"]["nodes"] = 3.0
    torch.save(pl_d, pt_p)
    meta_s = dict(pl_d["metadata"])
    meta_s["payload_sha256"] = hashlib.sha256(pt_p.read_bytes()).hexdigest()
    js_p.write_text(json.dumps(meta_s))
    with pytest.raises(ValueError):
        load_embedding(pt_p)

    m_h = create_embedding(3, 2, geometry="hyperbolic", curvature=0.05)
    m_h.to(torch.float16)
    export_embedding(tmp_path / "exp_h16", m_h, [1, 2, 3], ["a", "b", "c"], 1, write_tsv=False)
    assert load_embedding(tmp_path / "exp_h16" / "embedding.pt", geometry="hyperbolic", curvature=0.05) is not None

    # 4. dataset seed, MPS sparse adjacency, controls seed, landmarks root/count
    g = rx.PyDiGraph()
    g.add_nodes_from([0, 1, 2])
    g.add_edges_from([(0, 1, None), (1, 2, None)])
    with pytest.raises(ValueError):
        GraphEmbeddingDataset(g, seed=True)
    with pytest.raises(ValueError):
        GraphEmbeddingDataset(g, seed=-1)
    if torch.backends.mps.is_available():
        sp = GraphEdges(g, device=torch.device("mps")).directed_adjacency_matrix
        assert sp.is_sparse and sp.device.type == "cpu"
    ds = GraphEmbeddingDataset(g)
    with pytest.raises(ValueError):
        landmark_distances(ds, root=True, count=2, seed=1)
    with pytest.raises(ValueError):
        landmark_distances(ds, root=0, count=2.5, seed=1)
    export_embedding(tmp_path / "exp_ok", m_e, [1, 2, 3], ["a", "b", "c"], 1, write_tsv=False)
    with pytest.raises(ValueError):
        permute_embedding(tmp_path / "exp_ok" / "embedding.pt", tmp_path / "perm_bad", seed=-1)
    with pytest.raises(ValueError):
        permute_embedding(tmp_path / "exp_ok" / "embedding.pt", tmp_path / "perm_bad2", seed=True)


def test_audit6_wave5_recovery_cli_methods_refit_panel(rich_dag, tmp_path):
    """Audit #6 Wave 5: recovery traversal/EarlyStopper/NaN, autoencoder/walks/refit/panel/methods/train validation."""
    import numpy as np
    from context.autoencoder import autoencoder_coordinates
    from context.dataset import GraphEdges
    from context.export import export_embedding
    from context.graph import Graph
    from context.methods import resolve_product_geometry
    from context.model import EuclideanEmbedding
    from context.panel import _permutation
    from context.recovery import recover, save_progress
    from context.refit import refit_selected
    from context.stopper import EarlyStopper
    from context.train import _args_with_defaults, _validate

    # 1. recovery state['kept'] traversal, EarlyStopper actual fields, NaN losses/rates, bad scheduler
    m_e = EuclideanEmbedding(3, 2)
    stage = tmp_path / "stage"
    (stage / "models").mkdir(parents=True)
    (stage / "identity").write_text("id1")
    opt_r = torch.optim.SGD(m_e.parameters(), lr=0.1)
    sch_r = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_r)
    stp_r = EarlyStopper(patience=5)
    ord_r = torch.Generator().manual_seed(1)
    neg_r = np.random.default_rng(1)
    base_state = {
        "burn_completed": 0, "losses": [1.0], "rates": [0.1], "records": [{"epoch": 1, "loss": 1.0}],
        "kept": [(1.0, 1, "epoch_1-loss_1.000000-m1.pt")], "best_validation": 0.5, "best_epoch": 1, "done": False,
    }
    (stage / "models" / "epoch_1-loss_1.000000-m1.pt").write_bytes(b"ckpt")
    save_progress(stage, m_e, opt_r, ord_r, neg_r, sch_r, stp_r, base_state)
    assert recover(stage, m_e, opt_r, ord_r, neg_r, sch_r, stp_r)["best_epoch"] == 1

    for mutator in (
        lambda d: d["state"].__setitem__("kept", [(1.0, 1, "../../evil.pt")]),
        lambda d: d["stopper"].__setitem__("counter", "bad"),
        lambda d: d["stopper"].__setitem__("tolerance", float("nan")),
        lambda d: d["scheduler"].__setitem__("factor", 2.0),
        lambda d: d["state"].__setitem__("losses", [float("nan")]),
        lambda d: d["state"].__setitem__("records", [{"no_epoch": 1}]),
    ):
        save_progress(stage, m_e, opt_r, ord_r, neg_r, sch_r, stp_r, base_state)
        p_d = torch.load(stage / "progress.pt", weights_only=True)
        mutator(p_d)
        torch.save(p_d, stage / "progress.pt")
        with pytest.raises(ValueError):
            recover(stage, m_e, opt_r, ord_r, neg_r, sch_r, stp_r)

    # 2. autoencoder epoch > cfg.epochs rejected
    graph_path, _, _ = rich_dag
    ds = GraphEdges(Graph.load(str(graph_path)).full_graph, directed=True)
    astage = tmp_path / "astage"
    astage.mkdir()
    (astage / "identity").write_text("ae_id")
    torch.save({"identity": "ae_id", "epoch": 99, "model": {}, "optimizer": {}, "rng": {}}, astage / "progress.pt")
    with pytest.raises(ValueError, match="Malformed autoencoder"):
        autoencoder_coordinates(ds, Args(training_method="autoencoder", geometry="euclidean", embedding_dim=4, gae_epochs=2), astage)

    # 3. methods & train validation + torch.device / np.bool_ normalization
    with pytest.raises(ValueError):
        resolve_product_geometry(Args(geometry="product", embedding_dim=np.array([2, 2])))
    with pytest.raises(ValueError):
        resolve_method_config(Args(training_method="diffusion", diffusion_steps=torch.tensor([1, 2])))
    with pytest.raises(ValueError):
        resolve_method_config(Args(training_method="hope", katz_beta=0.1 + 0j))
    a_ok = _args_with_defaults(Args(device=torch.device("cpu"), directed=np.bool_(False)))
    assert a_ok.device == "cpu" and a_ok.directed is False
    _validate(a_ok)
    for bad_a in (
        Args(geometry="euclidean", geometry_param=0),
        Args(geometry="euclidean", geometry_param={}),
        Args(directed="yes"),
        Args(box_beta=float("nan")),
        Args(katz_beta=float("inf")),
        Args(graph_file=123),
        Args(epochs=np.bool_(True)),
        Args(training_method="svd", diffusion_steps=torch.tensor([1, 2])),
    ):
        with pytest.raises(ValueError):
            _validate(_args_with_defaults(bad_a))

    # 4. panel _permutation missing payload/keys & refit non-string saved path
    export_embedding(tmp_path / "p_src", m_e, [1, 2, 3], ["a", "b", "c"], 1, write_tsv=False)
    p_emb = tmp_path / "p_src" / "embedding.pt"
    (p_emb.parent / "permutation-none-9").mkdir()
    with pytest.raises(ValueError, match="Missing embedding payload"):
        _permutation(p_emb, tmp_path, None, "arm", "euclidean", "abc", {"matching": "none", "seed": 9}, False)

    sel_dir = tmp_path / "bad_sel"
    sel_dir.mkdir()
    sel_cfg = vars(Args(output_directory=str(tmp_path), experiment_id="s1", geometry="euclidean", training_method="svd"))
    sel_cfg["concept_map"] = 12345
    (sel_dir / "training.json").write_text(json.dumps({
        "training_scope": "held_out_edge_selection", "settings": sel_cfg,
        "graph_sha256": "abc", "selected_epoch": None, "learning_rates": [],
    }))
    with pytest.raises(ValueError, match="concept_map"):
        refit_selected(sel_dir, Args(output_directory=str(tmp_path), experiment_id="r1", geometry="euclidean"))


def test_audit6_wave6_math_geometry_mps():
    import numpy as np
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context.eval import _check_points, collision_rate, effective_rank, fast_average_precision, hyperbolic_distance
    from context.loss import candidate_loss, poincare_original_loss
    from context.model import (
        create_embedding,
        lorentz_distance,
        lorentz_logmap0,
        lorentz_pairwise_distance,
        lorentz_to_poincare,
        pairwise_distance,
        poincare_expmap,
        poincare_expmap0,
        poincare_mobius_add,
        poincare_project,
        safe_clamp,
    )
    from context.optim import RowWiseSGD, _PoincareProjectedAdam
    from context.retrieval import rank_neighbors
    from context.sota import box_intersection, box_log_probability, cone_energy, disk_subsumption_margin, lorentz_cone_energy

    if torch.backends.mps.is_available():
        er, er_n = effective_rank(torch.randn((8, 4), device="mps"))
        assert math.isfinite(er) and er > 1.0 and 0.0 < er_n <= 1.0
        for dt in (torch.float16, torch.bfloat16):
            u16 = torch.tensor([[0.1, 0.2]], dtype=dt, device="mps")
            assert torch.isfinite(hyperbolic_distance(u16, u16, c=1.0)).all()
        xm = torch.tensor([0.0, 1.0], device="mps", requires_grad=True)
        safe_clamp(xm, 0.0, 1.0).sum().backward()
        assert xm.grad.cpu().tolist() == [1.0, 1.0]
        m_mps = create_embedding(4, 2, "hyperbolic", curvature=1.0).to("mps")
        m_mps.coordinates().grad = torch.ones_like(m_mps.coordinates())
        RowWiseSGD(m_mps, lr=1e40).step()
        assert torch.isfinite(m_mps.coordinates()).all()

    for pts_b, c_b in [
        (torch.tensor([[16, 0]], dtype=torch.int8), 1.0),
        (torch.tensor([[16, 0]], dtype=torch.uint8), 1.0),
        (torch.tensor([[1e-25, 0.0]], dtype=torch.float32), 1e60),
        (torch.tensor([[1e30, 0.0]], dtype=torch.float32), 1e-50),
        (torch.tensor([[True, False]]), 0.5),
        (torch.tensor([[0.1 + 0j, 0.0 + 0j]]), 1.0),
    ]:
        with pytest.raises(ValueError):
            _check_points(pts_b, c_b, geometry="hyperbolic")

    p_mix = torch.tensor([[2e19, 0.0]], requires_grad=True)
    q_mix = torch.tensor([[0.0, 0.0]], requires_grad=True)
    en_mix = lorentz_cone_energy(p_mix, q_mix, curvature=1.0, aperture=0.1)
    assert torch.isfinite(en_mix).all()
    en_mix.sum().backward()
    assert torch.isfinite(p_mix.grad).all() and torch.isfinite(q_mix.grad).all()
    for p_t, q_t, c_t in [
        (torch.tensor([[1e35, 0.0]]), torch.tensor([[1e35, 0.0]]), 1e8),
        (torch.tensor([[2e38, 0.0]]), torch.tensor([[2e38, 0.0]]), 1.0),
        (torch.tensor([[2e154, 0.0]], dtype=torch.float64), torch.tensor([[0.0, 0.0]], dtype=torch.float64), 1.0),
    ]:
        assert torch.isfinite(lorentz_cone_energy(p_t, q_t, curvature=c_t, aperture=0.1)).all()
    with torch.no_grad():
        assert abs(lorentz_cone_energy(torch.tensor([1e-8, 0.0]), torch.tensor([-1.0, 0.0]), curvature=1.0, aperture=0.1).item() - math.pi / 2) < 1e-6
        assert abs(cone_energy(torch.tensor([1e-8, 0.0]), torch.tensor([-0.5, 0.0]), curvature=1.0, aperture=0.1).item() - math.pi / 2) < 1e-6

    assert torch.autograd.gradcheck(lambda v: poincare_expmap0(v, 1.0), (torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True),))
    assert torch.autograd.gradcheck(
        lambda a, b: poincare_expmap(a, b, 1.0),
        (torch.tensor([0.3, -0.2], dtype=torch.float64, requires_grad=True), torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)),
    )
    x_h = torch.tensor([0.1, 0.0], requires_grad=True)
    v_h = torch.tensor([0.0, 1.0], requires_grad=True)
    poincare_expmap(x_h, v_h, 1.0, step_scale=1e40).sum().backward()
    assert torch.isfinite(x_h.grad).all() and torch.isfinite(v_h.grad).all()

    for u_l, v_l, c_l in [
        (torch.tensor([[1e19] * 4]), torch.tensor([[1e19] * 4]), 1.0),
        (torch.tensor([[2e19, 0.0]]), torch.tensor([[2e19, 0.0]]), 1.0),
        (torch.tensor([[1e155, 0.0]], dtype=torch.float64), torch.tensor([[1e155, 0.0]], dtype=torch.float64), 1.0),
    ]:
        assert torch.isfinite(lorentz_distance(u_l, v_l, c_l)).all()
        assert torch.isfinite(lorentz_pairwise_distance(u_l, v_l, c_l)).all()
    assert torch.isfinite(lorentz_logmap0(torch.tensor([[2e19, 0.0]]), 1.0)).all()
    assert torch.isfinite(lorentz_logmap0(torch.tensor([[2e154, 0.0]], dtype=torch.float64), 1.0)).all()
    for c_tiny in (1e-8, 1e-12, 1e-38):
        u_t = torch.tensor([[0.001, 0.0, 0.0]], requires_grad=True)
        d_t = lorentz_distance(u_t, torch.zeros_like(u_t), c_tiny)
        d_t.backward()
        assert abs(d_t.item() - 0.001) < 1e-5
        assert abs(u_t.grad[0, 0].item() - 1.0) < 1e-3

    lp_sc = lorentz_to_poincare(torch.tensor([[1e10, 0.0]], dtype=torch.float64), curvature=1e-14)
    assert abs(lp_sc[0, 0].item() - 9.990005e6) / 9.990005e6 < 1e-5
    p_int = torch.tensor([[1e-14, 0.0]])
    assert torch.allclose(poincare_project(p_int, 1e26), p_int, rtol=1e-6)
    assert abs(poincare_project(torch.tensor([[5e-13, 0.0]]), 1e26)[0, 0].item() - 0.995e-13) < 1e-18
    p12 = torch.tensor([[1e-7, 0.0], [5e-7, 0.0]])
    d12 = pairwise_distance(p12, p12, curvature=1e12, geometry="hyperbolic")
    assert abs(d12[0, 1].item() - 8.979e-7) / 8.979e-7 < 1e-3
    assert torch.isfinite(poincare_mobius_add(torch.tensor([1.5e19, 0.0]), torch.tensor([1.5e19, 0.0]), 3.5e-39)).all()

    assert torch.isfinite(box_log_probability(torch.tensor([-2e38, -2e38]), torch.tensor([2e38, 2e38]), torch.tensor([-1e38, -1e38]), torch.tensor([1e38, 1e38]))).all()
    for bad_b in (1e-50, 1e38):
        with pytest.raises(ValueError):
            box_intersection(torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([1.0]), beta=bad_b)
    assert candidate_loss(torch.tensor([[1, 2], [3, 4]])).is_floating_point()
    with pytest.raises(ValueError):
        candidate_loss(torch.tensor([[True, False]]))
    assert not torch.isfinite(candidate_loss(torch.tensor([[float("inf"), 1.0]])))
    assert not torch.isfinite(poincare_original_loss(torch.tensor([[float("inf"), 1.0]]), torch.tensor([[True, False]])))

    m16 = create_embedding(4, 4, "hyperbolic", curvature=1e-6).to(dtype=torch.float16)
    opt16 = _PoincareProjectedAdam(m16, lr=0.01)
    m16.coordinates().grad = torch.ones_like(m16.coordinates())
    opt16.step()
    assert torch.isfinite(m16.coordinates()).all()

    assert collision_rate(torch.tensor([[10**18 + 10, 0], [10**18 + 20, 0]], dtype=torch.int64), decimals=-1) == 0.0
    assert collision_rate(torch.tensor([[float("nan"), 0.0], [-float("nan"), 0.0]], dtype=torch.float64)) == 1.0
    with pytest.raises(ValueError):
        fast_average_precision(torch.tensor([1, 0]), torch.tensor([float("nan"), float("nan")]))
    dm16 = disk_subsumption_margin(torch.tensor([[0.0, 0.0, 60000.0]], dtype=torch.float16), torch.tensor([[30000.0, 0.0, 40000.0]], dtype=torch.float16), geometry="euclidean")
    assert torch.isfinite(dm16).all() and abs(dm16.item() + 10000.0) < 10.0

    r_lim = 1e-154
    pts_c = np.array([[0.0, 0.0], [1e-9 * r_lim, 0.0], [1e-8 * r_lim, 0.0], [1e-7 * r_lim, 0.0]], dtype=np.float64)
    g_r = rx.PyDiGraph()
    g_r.add_nodes_from(range(4))
    g_r.add_edge(0, 1, None)
    rr = rank_neighbors(pts_c, GraphEdges(g_r).adjacency(True), np.array([0]), curvature=1e308, geometry="hyperbolic")
    assert rr["mean_rank"] == 1.0 and rr["macro_average_precision"] == 1.0

    for bad_c in (1e40, 1e-40):
        with pytest.raises(ValueError):
            create_embedding(4, 8, "product", block_slices=[(0, 4), (4, 8)], block_geoms=["hyperbolic", "euclidean"], block_curvatures=[bad_c, 0.0], block_weights=[1.0, 1.0])


def test_audit6_wave6_curvature_invariance_and_mps_adam(tmp_path):
    import numpy as np
    import polars as pl
    import rustworkx as rx
    from context.args import Args
    from context.dataset import GraphEdges
    from context.export import load_embedding
    from context.graph import Graph
    from context.landmarks import fit_coordinates, landmark_distances
    from context.retrieval import rank_neighbors
    from context.sota import _lhydra_init_coords, cone_energy
    from context.train import output_folder, train

    g30 = rx.PyDiGraph()
    g30.add_nodes_from(range(30))
    for i in range(1, 30):
        g30.add_edge((i - 1) // 3, i, "Is a")
    gp = tmp_path / "tree30.pkl"
    Graph(pl.DataFrame({"parent": [(i - 1) // 3 for i in range(1, 30)], "child": list(range(1, 30)), "w": [1] * 29}), nodes=list(range(30))).save(gp)
    ds_u = GraphEdges(g30, directed=False)

    if torch.backends.mps.is_available():
        a_ep1 = Args(
            graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id="p_mps_ep1",
            training_method="contrastive", geometry="poincare", curvature=1000.0, embedding_dim=16,
            epochs=1, burn_in=False, optimizer="adam", learning_rate=0.02, batch_size=32,
            negative_samples=10, eval_interval=0, seed=1, device="mps", write_tsv=False, param=["pairs=direct"],
        )
        train(a_ep1)
        emb_1 = load_embedding(output_folder(a_ep1, "poincare") / "embedding.pt")["embeddings"]
        sr1 = math.sqrt(1000.0) * torch.linalg.vector_norm(emb_1, dim=-1)
        assert float((sr1 > 0.98).float().mean().item()) == 0.0

        a_mps = Args(
            graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id="p_mps",
            training_method="contrastive", geometry="poincare", curvature=100.0, embedding_dim=16,
            epochs=20, burn_in=False, optimizer="adam", learning_rate=0.02, batch_size=32,
            negative_samples=10, eval_interval=0, seed=1, device="mps", write_tsv=False, param=["pairs=direct"],
        )
        train(a_mps)
        emb_m = load_embedding(output_folder(a_mps, "poincare") / "embedding.pt")["embeddings"]
        r_m = rank_neighbors(emb_m.numpy(), ds_u.adjacency(False), np.arange(30), curvature=100.0, geometry="hyperbolic")
        assert r_m["macro_average_precision"] > 0.75

    ds30 = GraphEdges(g30, directed=True)
    basis30 = landmark_distances(ds30, 0, 16, 1)
    r_lh1 = rank_neighbors(_lhydra_init_coords(ds30, basis30, 16, "lorentz", 1.0, 0, 1).numpy(), ds30.adjacency(False), np.arange(30), curvature=1.0, geometry="lorentz")
    r_lh4 = rank_neighbors(_lhydra_init_coords(ds30, basis30, 16, "lorentz", 10000.0, 0, 1).numpy(), ds30.adjacency(False), np.arange(30), curvature=10000.0, geometry="lorentz")
    assert abs(r_lh4["macro_average_precision"] - r_lh1["macro_average_precision"]) < 0.02

    ps = torch.tensor([(i - 1) // 3 for i in range(1, 30)], dtype=torch.long)
    cs = torch.tensor(list(range(1, 30)), dtype=torch.long)
    for c_cone in (1e-6, 1000.0):
        a_c = Args(
            graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id=f"cone_{c_cone}",
            training_method="cones", geometry="poincare", curvature=c_cone, embedding_dim=16,
            epochs=15, learning_rate=0.015, batch_size=64, negative_samples=6, eval_interval=0,
            seed=1, device="cpu", write_tsv=False, param=["init_mode=random"],
        )
        train(a_c)
        emb_c = load_embedding(output_folder(a_c, "poincare") / "embedding.pt")["embeddings"]
        e_fwd = cone_energy(emb_c[ps], emb_c[cs], curvature=c_cone, aperture=0.1).mean().item()
        e_rev = cone_energy(emb_c[cs], emb_c[ps], curvature=c_cone, aperture=0.1).mean().item()
        assert e_fwd < e_rev * 0.7

    a_dc = Args(
        graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id="dc_lowc",
        training_method="dual_context", geometry="poincare", curvature=1e-6, embedding_dim=16,
        epochs=5, learning_rate=0.02, batch_size=64, negative_samples=6, eval_interval=0,
        seed=1, device="cpu", write_tsv=False,
    )
    train(a_dc)
    assert json.loads((output_folder(a_dc, "poincare") / "training.json").read_text())["final_loss"] < 15.0

    maps_tr = []
    for c_tr in (1e-6, 1.0):
        a_tr = Args(
            graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id=f"tr_{c_tr}",
            training_method="contrastive", geometry="poincare", curvature=c_tr, embedding_dim=8,
            epochs=15, learning_rate=0.03, batch_size=64, negative_samples=6, eval_interval=0,
            seed=1, device="cpu", write_tsv=False, param=["pairs=transitive"],
        )
        train(a_tr)
        emb_tr = load_embedding(output_folder(a_tr, "poincare") / "embedding.pt")["embeddings"]
        maps_tr.append(rank_neighbors(emb_tr.numpy(), ds_u.adjacency(False), np.arange(30), curvature=c_tr, geometry="hyperbolic")["macro_average_precision"])
    assert min(maps_tr) > 0.85 and abs(maps_tr[0] - maps_tr[1]) < 0.05

    _, det_16 = fit_coordinates(basis30, Args(training_method="landmark", geometry="hyperbolic", curvature=1e-16, embedding_dim=8, device="cpu"), 0)
    assert det_16["effective_dimensions"] > 0


def test_audit6_wave6_io_sql_plp_export_controls(tmp_path):
    import sqlite3
    import zipfile
    import numpy as np
    import polars as pl
    import rustworkx as rx
    from context.args import Args
    from context.controls import permute_embedding
    from context.dataset import GraphEdges
    from context.export import export_embedding, load_embedding, load_model, save_checkpoint
    from context.graph import Graph
    from context.hierarchy import select_taxonomy
    from context.landmarks import landmark_distances
    from context.model import create_embedding
    from context.plp import _integer_id, _mapped_ids, extract_plp_concepts
    from context.relations import build_sibling_table
    from context.selection import split_edges
    from context.taxonomy import sql_omop_taxonomy

    g_d = rx.PyDiGraph()
    g_d.add_nodes_from(range(4))
    g_d.add_edge(0, 1, "s")
    assert GraphEdges(g_d, device="cpu").create_sparse_adjacency_matrix(False).is_sparse
    if torch.backends.mps.is_available():
        assert landmark_distances(GraphEdges(g_d, device="mps"), root=0, count=2, seed=1).components == 3

    c64 = 1.123456789012345
    m64 = create_embedding(4, 2, "hyperbolic", curvature=c64, dtype=torch.float64)
    with torch.no_grad():
        m64.coordinates().zero_()
        m64.coordinates()[1, 0] = math.sqrt((1.0 - 1e-8) / c64)
    export_embedding(tmp_path / "f64", m64, [1, 2, 3, 4], ["a", "b", "c", "d"], 1, write_tsv=False)
    permute_embedding(tmp_path / "f64" / "embedding.pt", tmp_path / "f64_p", seed=1)

    m_tiny = create_embedding(4, 2, "lorentz", curvature=1e-46, dtype=torch.float64)
    save_checkpoint(tmp_path / "tiny.ckpt", m_tiny, Args(geometry="lorentz"), 1, [0.1])
    assert load_model(tmp_path / "tiny.ckpt").curvature.item() == 1e-46
    export_embedding(tmp_path / "tiny_e", m_tiny, [1, 2, 3, 4], ["a", "b", "c", "d"], 1, write_tsv=False)
    with pytest.raises(ValueError):
        load_embedding(tmp_path / "tiny_e" / "embedding.pt", geometry="lorentz", curvature=0.0)
    with pytest.raises(ValueError):
        load_embedding(tmp_path / "tiny_e" / "embedding.pt", geometry="lorentz", curvature=1e-45)

    # Legacy v1 payload preserves block_* & has_radius_column
    v1_path = tmp_path / "legacy_v1.pt"
    torch.save({
        "format_version": 1,
        "embeddings": torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.2, 0.5]], dtype=torch.float32),
        "concept_ids": torch.tensor([1, 2], dtype=torch.int64),
        "labels": ["a", "b"],
        "geometry": "euclidean",
        "curvature": None,
        "embedding_dim": 3,
        "epoch": 1,
        "has_radius_column": True,
    }, v1_path)
    assert load_embedding(v1_path)["metadata"]["representation_format"] == "disk_center_plus_radius"

    # Symlink guard in permute_embedding
    dangling = tmp_path / "dangling_out"
    dangling.symlink_to(tmp_path / "nonexistent_target")
    with pytest.raises(FileExistsError):
        permute_embedding(tmp_path / "f64" / "embedding.pt", dangling, seed=1)

    _, _, sum_s = select_taxonomy(np.array(["a", "b"]), np.array(["a"]), np.array(["b"]), ["a", np.str_("a")], "a", "seeds")
    assert sum_s["requested"] == 1 and sum_s["excluded_unknown_ids"] == 0
    with pytest.raises(ValueError):
        select_taxonomy([1, 2, 3], [1, 2], [2], None, None, "all")
    with pytest.raises(ValueError):
        select_taxonomy(np.array([1.0, np.nan, 2.0]), [1.0], [2.0], None, 2.0, "subtree")

    with pytest.raises(ValueError):
        _integer_id("1e10000000", "conceptId")
    assert _mapped_ids([1, np.float32("nan")]) == {1}
    df_p = pl.DataFrame({"conceptId": [10, 20], "analysisId": pl.Series([float(2**53), 5.0], dtype=pl.Float64)})
    assert extract_plp_concepts(df_p, analysis_ids=[2**53 + 1, 5]) == [20]
    bad_zip = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(bad_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("covariateRef.csv", "conceptId\n10\n")
    raw_z = bytearray(bad_zip.read_bytes())
    idx_z = raw_z.find(b"covariateRef.csv")
    assert idx_z > 0
    raw_z[idx_z + len(b"covariateRef.csv")] ^= 0xFF
    bad_zip.write_bytes(bytes(raw_z))
    with pytest.raises(ValueError):
        extract_plp_concepts(bad_zip)

    con = sqlite3.connect(":memory:")
    con.row_factory = lambda c, r: {col[0]: val for col, val in zip(c.description, r)}
    con.execute("CREATE TABLE concept (concept_id INT, vocabulary_id TEXT, standard_concept TEXT, invalid_reason TEXT)")
    con.execute("CREATE TABLE concept_relationship (concept_id_1 INT, concept_id_2 INT, relationship_id TEXT, invalid_reason TEXT)")
    con.executemany("INSERT INTO concept VALUES (?,?,?,?)", [(10, "SNOMED", "S", " "), (20, "SNOMED", "S", " ")])
    con.execute("INSERT INTO concept_relationship VALUES (20, 10, 'Is a', ' ')")
    _, ids_sql, _ = sql_omop_taxonomy(con, root=10, scope="subtree")
    assert ids_sql.tolist() == [10, 20]

    bad_pkl = tmp_path / "bad_graph.pkl"
    bad_pkl.write_bytes(b"not a pickle")
    with pytest.raises(ValueError):
        Graph.load(bad_pkl)

    g_star = rx.PyDiGraph()
    g_star.add_nodes_from(range(51))
    for i in range(1, 51):
        g_star.add_edge(0, i, None)
    _, slen = build_sibling_table(GraphEdges(g_star, directed=True), max_sibs=24, seed=1)
    assert int(slen[1:].min()) == 24
    with pytest.raises(ValueError):
        split_edges(GraphEdges(g_star, directed=True), Args(validation_fraction=0.2, split_policy="bogus"))


def test_audit6_wave6_cli_recovery_walks_refit_panel(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    import numpy as np
    from context.args import Args
    from context.methods import ProductGeometryConfig
    from context.model import create_embedding
    from context.panel import prepare
    from context.recovery import fit_identity, recover, save_progress
    from context.refit import refit
    from context.stopper import EarlyStopper
    from context.train import _validate, save_model, train

    with pytest.raises(ValueError):
        fit_identity(Args(geometry="euclidean", learning_rate=float("nan")), "abc", None, None)

    m_e = create_embedding(3, 2, "euclidean")
    opt_r = torch.optim.SGD(m_e.parameters(), lr=0.1)
    sch_r = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_r)
    stp_r = EarlyStopper(patience=2)
    ord_r = torch.Generator().manual_seed(1)
    neg_r = np.random.default_rng(1)
    stage = tmp_path / "stage_w6"
    (stage / "models").mkdir(parents=True)
    (stage / "identity").write_text("w6_id")
    (stage / "models" / "m1.pt").write_bytes(b"ckpt")
    base_state = {
        "burn_completed": 0, "losses": [1.0], "rates": [0.1], "records": [{"epoch": 1, "loss": 1.0}],
        "kept": [(1.0, 1, "m1.pt")], "best_validation": 0.5, "best_epoch": 1, "done": False,
    }
    save_progress(stage, m_e, opt_r, ord_r, neg_r, sch_r, stp_r, base_state)
    # Tamper scheduler state with unknown key -> rejected
    p_file = stage / "progress.pt"
    pl_bad = torch.load(p_file, map_location="cpu", weights_only=False)
    pl_bad["scheduler"]["injected_key"] = 123
    torch.save(pl_bad, p_file)
    with pytest.raises(ValueError):
        recover(stage, m_e, opt_r, ord_r, neg_r, sch_r, stp_r)

    with pytest.raises(ValueError):
        refit(Args(geometry="euclidean"), np.array(0.01), None)
    with pytest.raises(ValueError):
        train(Args(list_methods="false"))
    with pytest.raises(ValueError):
        _validate(Args(device="meta"))
    with pytest.raises(ValueError):
        _validate(Args(seed=2**64))
    with pytest.raises(ValueError):
        ProductGeometryConfig().parse_blocks(float("nan"))

    bad_tmpl = tmp_path / "bad.json"
    bad_tmpl.write_text('{"schema":"context-representation-panel/1","shared":{"extra_nan":NaN},"arms":[]}')
    with pytest.raises(ValueError):
        prepare(template=bad_tmpl, edges=tmp_path / "x.csv", output=tmp_path / "out")

    m_s = create_embedding(3, 2, "euclidean")
    save_model(m_s, Args(save_top=1), str(tmp_path), 1, -0.5, [-0.5])
    save_model(m_s, Args(save_top=1), str(tmp_path), 2, -0.8, [-0.5, -0.8])
    assert len(list((tmp_path / "models").glob("*.pt"))) == 1

    ex_script = Path(__file__).resolve().parent.parent / "examples" / "example_parameter_search.py"
    proc = subprocess.run([sys.executable, str(ex_script), "--list_methods"], cwd=str(tmp_path), capture_output=True, text=True)
    assert proc.returncode == 0 and "contrastive" in proc.stdout and not (tmp_path / "output").exists()

    # Corrupt Word2Vec checkpoint validation (walks.py)
    try:
        from gensim.models import Word2Vec
        import rustworkx as rx
        from context.dataset import GraphEdges
        from context.walks import walk_coordinates

        g_w = rx.PyDiGraph()
        g_w.add_nodes_from(range(4))
        for a, b in [(0, 1), (1, 2), (2, 3)]:
            g_w.add_edge(a, b, None)
        ds_w = GraphEdges(g_w, directed=False)
        w2v = Word2Vec(sentences=[["N0", "N1", "N2", "N3"]], vector_size=4, window=2, min_count=1, sg=1, hs=0, negative=2, epochs=1, workers=1, seed=1)
        w2v.context_walk_epoch = 1
        w2v.syn1neg[:] = np.nan
        w_dir = tmp_path / "walk_corrupt"
        w_dir.mkdir()
        w2v.save(str(w_dir / "walk.model"))
        with pytest.raises(ValueError):
            walk_coordinates(ds_w, Args(training_method="walks", geometry="euclidean", embedding_dim=4, epochs=2, seed=1, param=["objective=ns", "negatives=2", "walk_length=4", "walks_per_node=2"]), w_dir)
    except ImportError:
        pass


def test_audit6_wave7_math_mps_geometry_optim():
    import numpy as np
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context.eval import collision_rate, effective_rank, fast_average_precision, to_linear_features
    from context.loss import safe_infonce_loss
    from context.model import (
        create_embedding,
        lorentz_distance,
        lorentz_pairwise_distance,
        pairwise_distance,
        poincare_mobius_add,
        poincare_project,
    )
    from context.optim import ManifoldAdam, _PoincareProjectedAdam
    from context.retrieval import rank_neighbors
    from context.sota import (
        _project_cones_,
        _project_lorentz_cones_,
        box_intersection,
        box_log_probability,
        cone_energy,
        lorentz_cone_energy,
    )

    # 1. safe_infonce_loss on f16 CPU, extreme f32, and MPS bad_neg + MPS box NaN propagation
    s16 = torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float16, requires_grad=True)
    l16 = safe_infonce_loss(s16, temperature=1.0)
    assert torch.isfinite(l16).all()
    l16.backward()
    assert torch.isfinite(s16.grad).all()
    assert torch.isfinite(safe_infonce_loss(torch.tensor([[-2e38, 2e38], [1.0, -1.0]]), temperature=1.0)).all()
    if torch.backends.mps.is_available():
        _ = torch.tensor([0.5], device="mps").clamp(0.0, 0.9999999)
        sm = torch.randn(4, 5, device="mps", requires_grad=True)
        bad = torch.tensor([[True, False, False, False], [False, True, False, False], [False, False, False, False], [True, True, True, True]], device="mps")
        lm = safe_infonce_loss(sm, 0.25, bad_neg=bad)
        assert torch.isfinite(lm).all()
        lm.backward()
        assert torch.isfinite(sm.grad).all()
        assert torch.isfinite(safe_infonce_loss(torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float16, device="mps"), temperature=1e-6)).all()
        nan_row = torch.tensor([[float("nan"), 0.2], [0.3, 0.4]], device="mps")
        ok_row = torch.tensor([[0.1, 0.5], [0.2, 0.1]], device="mps")
        bi_lo, _ = box_intersection(nan_row, ok_row + 1, ok_row, ok_row + 1)
        assert torch.isnan(bi_lo[0, 0]) and torch.isfinite(bi_lo[1]).all()
        blp = box_log_probability(nan_row, ok_row + 1, ok_row, ok_row + 0.5)
        assert torch.isnan(blp[0]) and torch.isfinite(blp[1])
        am = torch.tensor([[0.0, 0.0]], device="mps", requires_grad=True)
        bm = torch.tensor([[1.0, 1.0]], device="mps", requires_grad=True)
        assert torch.isfinite(box_log_probability(am, bm, am + 0.1, bm - 0.1, beta=1e20, temp=1e-20)).all()
        um = torch.tensor([[1e38, 0.0]], device="mps")
        vm = torch.tensor([[1e-5, 0.0]], device="mps")
        assert torch.isfinite(lorentz_distance(um, vm, 1e12)).all()
        assert torch.isfinite(lorentz_pairwise_distance(um, vm, 1e12)).all()
        assert torch.isfinite(lorentz_cone_energy(um, vm, 1e12)).all()

    # 2. create_embedding Poincare f16/bf16 curvature preservation
    for dt in (torch.float16, torch.bfloat16):
        for c_test in (1e-8, 0.05, 1e5):
            m = create_embedding(6, 4, "poincare", curvature=c_test, dtype=dt)
            assert m.curvature.dtype == torch.float32 and math.isfinite(m.curvature.item()) and m.curvature.item() > 0
            assert torch.isfinite(m(torch.tensor([[0, 1]]))).all()

    # 3. lorentz_distance / lorentz_pairwise_distance / lorentz_cone_energy / cone_energy / box / mobius / project
    for r in (1e12, 1e15, 1e30):
        a = torch.tensor([[r, 0.0]], requires_grad=True)
        b = torch.tensor([[2 * r, 0.0]], requires_grad=True)
        assert abs(lorentz_distance(a, b, 1.0).item() - math.log(2)) < 1e-4
        assert abs(lorentz_pairwise_distance(a, b, 1.0).item() - math.log(2)) < 1e-4
        assert lorentz_distance(a, a, 1.0).item() == 0.0
    sc32 = math.sqrt(1e-32)
    assert abs(sc32 * lorentz_distance(torch.tensor([[0.0, 0.0]], requires_grad=True), torch.tensor([[0.2 / sc32, 0.0]], requires_grad=True), 1e-32).item() - math.asinh(0.2)) < 1e-4
    u38 = torch.tensor([[3e38, 3e38]], requires_grad=True)
    v0 = torch.tensor([[0.0, 0.0]], requires_grad=True)
    d38 = lorentz_distance(u38, v0, 1.0)
    assert torch.isfinite(d38).all()
    d38.sum().backward()
    assert torch.isfinite(u38.grad).all() and torch.isfinite(v0.grad).all()
    assert torch.isfinite(lorentz_cone_energy(u38.detach(), v0.detach(), 1.0)).all()
    assert torch.isfinite(lorentz_distance(torch.tensor([[1e300, 0.0]], dtype=torch.float64), torch.tensor([[1e-70, 0.0]], dtype=torch.float64), 1e150)).all()
    assert torch.isfinite(lorentz_cone_energy(torch.tensor([[1e300, 0.0]], dtype=torch.float64), torch.tensor([[1e-70, 0.0]], dtype=torch.float64), 1e150)).all()
    with torch.no_grad():
        assert lorentz_cone_energy(torch.tensor([[1e12, 0.0]]), torch.tensor([[2e12, 0.0]]), 1.0, 0.1).item() == 0.0
    sc28 = math.sqrt(1e-28)
    assert abs(lorentz_cone_energy(torch.tensor([[0.2 / sc28, 0.0]], requires_grad=True), torch.tensor([[0.08 / sc28, 0.0]], requires_grad=True), 1e-28, 0.1).item() - math.pi / 2) < 0.02
    p_nb = torch.tensor([[0.984, 0.0]], requires_grad=True)
    c_nb = torch.tensor([[0.985, 0.0]], requires_grad=True)
    e_nb = cone_energy(p_nb, c_nb, 1.0, 0.1)
    assert e_nb.item() < 1e-6
    e_nb.sum().backward()
    assert abs(p_nb.grad[0, 0].item()) < 1e-4

    for a_box, b_t in [(torch.tensor([[1e38, 1e38]], requires_grad=True), (0.05, 0.25)), (torch.tensor([[1e30, 1e30]], requires_grad=True), (0.05, 1e-10))]:
        lp_b = box_log_probability(a_box, a_box, a_box, a_box, beta=b_t[0], temp=b_t[1])
        assert torch.isfinite(lp_b).all()
        lp_b.sum().backward()
        assert torch.isfinite(a_box.grad).all()

    x_m3 = torch.tensor([[3e38, 0.0]], requires_grad=True)
    y_m3 = torch.tensor([[3e38, 0.0]], requires_grad=True)
    out_m3 = poincare_mobius_add(x_m3, y_m3, 1.0)
    assert torch.isfinite(out_m3).all()
    out_m3.sum().backward()
    assert torch.isfinite(x_m3.grad).all()
    xb = poincare_project(torch.tensor([[10.0, 0.0], [0.0, 10.0]], dtype=torch.bfloat16), c=1.0, max_scaled=0.999)
    assert (xb.float().norm(dim=-1) < 1.0).all() and torch.isfinite(pairwise_distance(xb, xb, curvature=1.0, geometry="hyperbolic")).all()
    w_c = torch.tensor([[3e38, 3e38]])
    _project_cones_(w_c, 1.0, 0.1, 0.985)
    assert torch.isfinite(w_c).all() and w_c.norm().item() > 0.5
    w_l = torch.tensor([[3e38, 3e38]])
    _project_lorentz_cones_(w_l, 0.2, 40.0)
    assert torch.isfinite(w_l).all() and w_l.norm().item() > 10.0
    m_sc = create_embedding(4, 3, geometry="hyperbolic", curvature=1e-16)
    dg = m_sc(torch.tensor([[0, 1]])).item()
    with torch.no_grad():
        dng = m_sc(torch.tensor([[0, 1]])).item()
    assert abs(dg - dng) / max(dng, 1e-12) < 1e-4

    # 4. _PoincareProjectedAdam f16 reload / sparse disk / c=1e38; ManifoldAdam c=1e-16; product hypot & retrieval 1e160
    m16_a = create_embedding(4, 4, "hyperbolic", curvature=1.0, dtype=torch.float16)
    opt1 = _PoincareProjectedAdam(m16_a, lr=0.01)
    m16_a.coordinates().grad = torch.ones_like(m16_a.coordinates())
    opt1.step()
    opt2 = _PoincareProjectedAdam(m16_a, lr=0.01)
    opt2.load_state_dict(opt1.state_dict())
    w_before = m16_a.coordinates().detach().clone()
    m16_a.coordinates().grad = torch.full_like(m16_a.coordinates(), 500.0)
    opt2.step()
    assert (m16_a.coordinates() - w_before).abs().max().item() > 0.0 and torch.isfinite(m16_a.coordinates()).all()

    m_dsk = create_embedding(4, 4, "hyperbolic", curvature=1.0, has_radius_column=True)
    m_dsk.coordinates().grad = torch.sparse_coo_tensor(torch.tensor([[0, 1]]), torch.ones((2, 4)), (4, 4))
    _PoincareProjectedAdam(m_dsk, lr=0.01, has_radius_column=True).step()
    assert torch.isfinite(m_dsk.coordinates()).all()

    m_c38 = create_embedding(4, 16, "hyperbolic", curvature=1e38)
    opt_c38 = _PoincareProjectedAdam(m_c38, lr=0.01)
    m_c38.coordinates().grad = torch.full_like(m_c38.coordinates(), 1e19)
    opt_c38.step()
    assert torch.isfinite(opt_c38.state[m_c38.coordinates()]["exp_avg_sq"]).all()

    sc16 = math.sqrt(1e-16)
    u0_16 = torch.tensor([[0.4, 0.3], [-0.3, 0.4]])
    w16 = torch.nn.Parameter(u0_16 / sc16)
    opt_m16 = ManifoldAdam(w16, lr=0.01, geometry="lorentz", curvature=1e-16)
    for _ in range(5):
        opt_m16.zero_grad()
        (sc16 * w16 - 0.1).square().sum().backward()
        opt_m16.step()
    assert (sc16 * w16.detach() - u0_16).norm(dim=-1).max().item() > 0.05

    p_hyp = create_embedding(4, 4, "product", block_slices=[(0, 2), (2, 4)], block_geoms=["hyperbolic", "euclidean"], block_curvatures=[1e-30, 0.0], block_weights=[1e10, 1.0])
    with torch.no_grad():
        p_hyp.coordinates()[0, :2] = torch.tensor([0.1e15, 0.0])
        p_hyp.coordinates()[1, :2] = torch.tensor([-0.1e15, 0.0])
    assert torch.isfinite(p_hyp(torch.tensor([[0, 1]]))).all()
    g_r = rx.PyDiGraph()
    g_r.add_nodes_from(range(3))
    g_r.add_edge(0, 1, None)
    assert rank_neighbors(np.array([[0.0, 0.0], [1e160, 0.0], [2e160, 0.0]]), GraphEdges(g_r).adjacency(True), np.array([0]), geometry="euclidean")["mean_rank"] == 1.0

    with pytest.raises(ValueError):
        collision_rate(torch.tensor([[1 + 2j, 3 + 4j], [1 + 2j, 3 + 4j]]), decimals=-1)
    with pytest.raises(ValueError):
        effective_rank(torch.tensor([[1 + 2j, 3 + 4j], [2 + 1j, 4 + 3j]]))
    with pytest.raises(ValueError):
        to_linear_features(torch.tensor([1.0, 2.0]), geometry="euclidean")
    with pytest.raises(ValueError):
        fast_average_precision(torch.tensor([1, 0, 1]), torch.tensor([0.9, 0.5]))


def test_audit6_wave7_curvature_product_and_mps_trainers(tmp_path):
    import numpy as np
    import polars as pl
    import rustworkx as rx
    from context.args import Args
    from context.dataset import GraphEdges
    from context.export import load_embedding
    from context.graph import Graph
    from context.landmarks import fit_coordinates, landmark_distances
    from context.retrieval import rank_neighbors
    from context.train import output_folder, train

    g40 = rx.PyDiGraph()
    g40.add_nodes_from(range(40))
    for i in range(1, 40):
        g40.add_edge((i - 1) // 3, i, "Is a")
    gp = tmp_path / "tree40.pkl"
    Graph(pl.DataFrame({"parent": [(i - 1) // 3 for i in range(1, 40)], "child": list(range(1, 40)), "w": [1] * 39}), nodes=list(range(40))).save(gp)
    ds40_u = GraphEdges(g40, directed=False)

    for c_p in (1e-6, 1e4):
        a_dc = Args(
            graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id=f"dc_prod_{c_p}",
            training_method="dual_context", geometry="product", embedding_dim=12,
            geometry_param=[f"blocks=poincare:4@{c_p},lorentz:4@{c_p},euclidean:4"],
            epochs=10, learning_rate=0.025, batch_size=64, negative_samples=6, eval_interval=0, seed=42, device="cpu", write_tsv=False,
        )
        train(a_dc)
        assert json.loads((output_folder(a_dc, "product") / "training.json").read_text())["final_loss"] < 10.0

    a_pm = Args(
        graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id="pm_1e-6",
        training_method="product_manifold", geometry="product", embedding_dim=12,
        geometry_param=["blocks=poincare:6@1e-6,euclidean:6"],
        epochs=10, learning_rate=0.025, batch_size=64, negative_samples=6, eval_interval=0, seed=42, device="cpu", write_tsv=False,
    )
    train(a_pm)
    assert json.loads((output_folder(a_pm, "product") / "training.json").read_text())["final_loss"] < 5.0

    a_p4 = Args(
        graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id="p_direct_1e4",
        training_method="contrastive", geometry="poincare", curvature=10000.0, embedding_dim=8,
        epochs=15, burn_in=False, optimizer="adam", learning_rate=0.03, batch_size=32, negative_samples=5,
        eval_interval=0, seed=42, device="cpu", write_tsv=False, param=["pairs=direct"],
    )
    train(a_p4)
    emb_p4 = load_embedding(output_folder(a_p4, "poincare") / "embedding.pt")["embeddings"]
    assert float(((math.sqrt(10000.0) * emb_p4.norm(dim=-1)) > 0.98).float().mean().item()) < 0.05

    a_l6 = Args(
        graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id="l_direct_1e-6",
        training_method="contrastive", geometry="lorentz", curvature=1e-6, embedding_dim=8,
        epochs=15, burn_in=False, optimizer="adam", learning_rate=0.03, batch_size=32, negative_samples=5,
        eval_interval=0, seed=42, device="cpu", write_tsv=False, param=["pairs=direct"],
    )
    train(a_l6)
    emb_l6 = load_embedding(output_folder(a_l6, "lorentz") / "embedding.pt")["embeddings"]
    assert rank_neighbors(emb_l6.numpy(), ds40_u.adjacency(False), np.arange(40), curvature=1e-6, geometry="lorentz")["macro_average_precision"] > 0.80

    a_rg = Args(
        graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id="rg_false_1e4",
        training_method="contrastive", geometry="poincare", curvature=10000.0, embedding_dim=8,
        epochs=15, learning_rate=0.025, batch_size=64, negative_samples=6, eval_interval=0, seed=42,
        device="cpu", write_tsv=False, param=["pairs=transitive", "riemannian_grad=false"],
    )
    train(a_rg)
    emb_rg = load_embedding(output_folder(a_rg, "poincare") / "embedding.pt")["embeddings"]
    assert rank_neighbors(emb_rg.numpy(), ds40_u.adjacency(False), np.arange(40), curvature=10000.0, geometry="hyperbolic")["macro_average_precision"] > 0.75

    ds40_d = GraphEdges(g40, directed=True)
    basis40 = landmark_distances(ds40_d, 0, count=8, seed=1)
    fit_coordinates(
        basis40,
        Args(training_method="landmark", geometry="product", embedding_dim=4, geometry_param=["blocks=poincare:2@1e-38,euclidean:2"], param=["refine_epochs=2"], device="cpu", seed=1, batch_size=32, negative_samples=4),
        0,
        dataset=ds40_d,
    )

    if torch.backends.mps.is_available():
        for mth_m, geom_m, prm_m in [
            ("dual_context", "poincare", []),
            ("disks", "lorentz", []),
            ("landmark", "poincare", ["refine_epochs=2"]),
            ("autoencoder", "euclidean", ["decoder=cosine_infonce"]),
        ]:
            train(Args(
                graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id=f"mps_{mth_m}",
                training_method=mth_m, geometry=geom_m, curvature=1.0, embedding_dim=6,
                epochs=2, learning_rate=0.02, batch_size=32, negative_samples=4, eval_interval=0,
                seed=1, device="mps", write_tsv=False, param=prm_m,
            ))


def test_audit6_wave7_io_tensor_ids_duckdb_hierarchy_taxonomy(tmp_path):
    import zipfile
    import duckdb
    import numpy as np
    import polars as pl
    from context.controls import permute_embedding
    from context.export import concept_labels, export_embedding, load_embedding
    from context.graph import Graph
    from context.hierarchy import select_taxonomy
    from context.model import create_embedding
    from context.plp import extract_plp_concepts
    from context.relations import load_extra_relationships, load_lexical_tokens
    from context.taxonomy import omop_taxonomy

    m_c = create_embedding(4, 2, "euclidean")
    with torch.no_grad():
        m_c.coordinates().copy_(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    export_embedding(tmp_path / "src", m_c, [10, 20, 30, 40], ["a", "b", "c", "d"], 1, write_tsv=False)
    loaded = load_embedding(tmp_path / "src" / "embedding.pt")
    info_p = permute_embedding(tmp_path / "src" / "embedding.pt", tmp_path / "dst1", seed=1, observed_ids=loaded["concept_ids"][1:])
    assert info_p["rows_observed"] == 3 and info_p["rows_reassigned"] == 3
    info_nan = permute_embedding(tmp_path / "src" / "embedding.pt", tmp_path / "dst2", seed=1, strata={10: float("nan"), 20: float("nan"), 30: float("nan"), 40: float("nan")})
    assert info_nan["rows_reassigned"] == 4
    c_tsv = tmp_path / "concept.tsv"
    c_tsv.write_text("concept_id\tconcept_name\n10\tAlpha\n20\tBeta\n")
    assert concept_labels(loaded["concept_ids"][:2], c_tsv) == ["Alpha", "Beta"]
    rel_tsv = tmp_path / "rel.tsv"
    rel_tsv.write_text("source\trelation\ttarget\n10\tfinding_site\t20\n")
    assert load_extra_relationships(rel_tsv, loaded["concept_ids"]) is not None
    lex_tsv = tmp_path / "lex.tsv"
    lex_tsv.write_text("concept_id\ttext\n10\talpha beta\n20\talpha beta\n")
    assert load_lexical_tokens(lex_tsv, loaded["concept_ids"]) is not None
    g_t = Graph(pl.DataFrame({"p": [10, 20], "c": [20, 30], "r": ["Is a", "Is a"]}))
    assert g_t.ancestral_subgraph(torch.tensor([30])).num_nodes() == 3
    assert g_t.selective_subgraph(torch.tensor([10, 30])).num_nodes() == 2

    sidecar = tmp_path / "src" / "embedding.json"
    sidecar.write_text(sidecar.read_text().replace('"selected_epoch": 1', '"selected_epoch": true'))
    with pytest.raises(ValueError):
        load_embedding(tmp_path / "src" / "embedding.pt")
    dir_emb = tmp_path / "dir_emb.pt"
    dir_emb.write_bytes((tmp_path / "src" / "embedding.pt").read_bytes())
    (tmp_path / "dir_emb.json").mkdir()
    with pytest.raises(ValueError):
        load_embedding(dir_emb)

    for sql_type, val, req in [("DOUBLE", 9007199254740992.0, [(1 << 53) + 1]), ("FLOAT", 16777216.0, [16777217]), ("BOOLEAN", True, [1])]:
        con = duckdb.connect(":memory:")
        con.execute(f"CREATE TABLE covariateRef (conceptId BIGINT, analysisId {sql_type})")
        con.execute("INSERT INTO covariateRef VALUES (100, ?)", [val])
        with pytest.raises(ValueError):
            extract_plp_concepts(con, analysis_ids=req)

    lz_zip = tmp_path / "corrupt_lzma.zip"
    with zipfile.ZipFile(lz_zip, "w", compression=zipfile.ZIP_LZMA) as zf:
        zf.writestr("a.sqlite", b"SQLite format 3\x00" + b"A" * 200)
    raw_lz = bytearray(lz_zip.read_bytes())
    raw_lz[45] ^= 0xFF
    raw_lz[46] ^= 0xFF
    lz_zip.write_bytes(bytes(raw_lz))
    with pytest.raises(ValueError):
        extract_plp_concepts(lz_zip)

    p53 = 1 << 53
    assert len(select_taxonomy(np.array([p53 + 1, p53 + 2], dtype=np.int64), np.array([float(p53)]), np.array([float(p53 + 2)]), None, None, "all")[0]) == 0
    assert len(select_taxonomy(np.array([0, 1, 2], dtype=np.int64), np.array([False]), np.array([True]), None, None, "all")[0]) == 0
    assert len(select_taxonomy(np.array([1, 2, 3], dtype=object), np.array([1, None], dtype=object), np.array([2, 3], dtype=object), None, 1, "subtree")[0]) == 1
    assert select_taxonomy(np.array([np.str_("a"), np.str_("b")], dtype=object), np.array([np.str_("a")], dtype=object), np.array([np.str_("b")], dtype=object), [np.str_("b")], np.str_("a"), "seeds")[2]["requested"] == 1
    with pytest.raises(ValueError):
        select_taxonomy(np.array([1 + 0j, 2 + 0j]), [], [], None, None, "all")
    with pytest.raises(ValueError):
        select_taxonomy(np.array([float("nan")], dtype=object), [], [], None, None, "all")

    ctsv = tmp_path / "c_omop.tsv"
    rtsv = tmp_path / "r_omop.tsv"
    ctsv.write_text("concept_id\tvocabulary_id\tstandard_concept\tinvalid_reason\n10\tSNOMED\tS\t\n20\t   \tS\t\n")
    rtsv.write_text("concept_id_1\tconcept_id_2\trelationship_id\tinvalid_reason\n")
    assert omop_taxonomy(ctsv, rtsv, None, None, "all", vocabulary_id=None)[1].tolist() == [10]
    with pytest.raises(ValueError):
        omop_taxonomy(ctsv, rtsv, None, None, "all", vocabulary_id="")


def test_audit6_wave7_recovery_walks_autoencoder_stopper_train(tmp_path):
    import numpy as np
    import rustworkx as rx
    from context.args import Args
    from context.autoencoder import autoencoder_coordinates
    from context.dataset import GraphEdges
    from context.model import create_embedding
    from context.recovery import recover, save_progress
    from context.stopper import EarlyStopper
    from context.train import save_model, train

    with pytest.raises(ValueError):
        EarlyStopper(patience=0)
    with pytest.raises(ValueError):
        train(Args(refit_from="", edges="/nonexistent"))
    m_sm = create_embedding(3, 2, "euclidean")
    with pytest.raises(ValueError):
        save_model(m_sm, Args(save_top=1), str(tmp_path), 1, float("nan"), [float("nan")])

    g_ae = rx.PyDiGraph()
    g_ae.add_nodes_from(range(4))
    g_ae.add_edges_from([(0, 1, None), (1, 2, None), (2, 3, None)])
    ae_dir = tmp_path / "ae_inf"
    ae_dir.mkdir()
    with pytest.raises(ValueError):
        autoencoder_coordinates(GraphEdges(g_ae, directed=False), Args(training_method="autoencoder", geometry="euclidean", embedding_dim=4, gae_epochs=1, gae_hidden=8, gae_lr=1e30, param=["decoder=dot"]), ae_dir)
    assert not (ae_dir / "progress.pt").exists()

    m_lor = create_embedding(3, 2, "lorentz", curvature=1.0)
    opt_l = torch.optim.Adam(m_lor.parameters(), lr=0.01)
    sch_l = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_l)
    stp_l = EarlyStopper(patience=2)
    ord_l = torch.Generator().manual_seed(1)
    neg_l = np.random.default_rng(1)
    st_dir = tmp_path / "stage_rec"
    (st_dir / "models").mkdir(parents=True)
    (st_dir / "identity").write_text("rec_id")
    (st_dir / "models" / "m1.pt").write_bytes(b"a")
    (st_dir / "models" / "m2.pt").write_bytes(b"b")
    save_progress(st_dir, m_lor, opt_l, ord_l, neg_l, sch_l, stp_l, {
        "burn_completed": 0, "losses": [1.5, 1.2], "rates": [0.01, 0.01], "records": [{"epoch": 1, "loss": 1.5}],
        "kept": [(1.5, 1, "m1.pt"), (1.2, 2, "m2.pt")], "best_validation": 0.5, "best_epoch": 2, "done": True,
    })
    with pytest.raises(ValueError):
        recover(st_dir, m_lor, opt_l, ord_l, neg_l, sch_l, stp_l)

    try:
        from gensim.models import Word2Vec
        from context.walks import walk_coordinates

        w2v = Word2Vec(sentences=[["N0", "N1", "N2", "N3"]], vector_size=4, window=2, min_count=1, sg=1, hs=1, negative=0, epochs=1, workers=1, seed=1)
        w2v.context_walk_epoch = 1
        w2v.wv.vectors = w2v.wv.vectors.astype(np.float16)
        w_dir = tmp_path / "walk_f16"
        w_dir.mkdir()
        w2v.save(str(w_dir / "walk.model"))
        with pytest.raises(ValueError):
            walk_coordinates(GraphEdges(g_ae, directed=False), Args(training_method="walks", geometry="euclidean", embedding_dim=4, epochs=2, seed=1, param=["objective=hs", "window=2"]), w_dir)
    except ImportError:
        pass


def test_audit6_wave8_math_geometry_mps():
    """Audit #6 Wave 8: Lorentz hysteresis & Metal FTZ, cone_energy, box_log_probability, _ScaledL2Norm, ManifoldAdam, low-prec open ball."""
    import numpy as np
    from context.loss import safe_infonce_loss
    from context.model import (
        _safe_l2,
        _weighted_hypot,
        create_embedding,
        lorentz_distance,
        lorentz_pairwise_distance,
        pairwise_distance,
        poincare_project,
    )
    from context.optim import ManifoldAdam, _PoincareProjectedAdam, lorentz_adam_post_step_, poincare_adam_post_step_
    from context.retrieval import _block_scores, _lorentz_sinh_half_np, edge_index, rank_neighbors
    from context.sota import _geom_distance, _project_cones_, box_log_probability, cone_energy, lorentz_cone_energy

    # 1. Lorentz hysteresis across 0.1/sqrt(c) + gradcheck + tiny-coord underflow
    for eps in (1e-3, 1e-4, 1e-7):
        p = torch.tensor([[0.1 - eps, 0.0]], dtype=torch.float32, requires_grad=True)
        q = torch.tensor([[0.1 + eps, 0.0]], dtype=torch.float32, requires_grad=True)
        d = lorentz_distance(p, q, 1.0)
        d_pw = lorentz_pairwise_distance(p, q, 1.0)[0, 0]
        true_d = lorentz_distance(p.detach().double(), q.detach().double(), 1.0).item()
        assert abs(d.item() - true_d) / true_d < 1e-5
        assert abs(d_pw.item() - true_d) / true_d < 1e-5
        d.sum().backward()
        assert abs(p.grad[0, 0].item() - (-1.0 / math.sqrt(1.01))) < 5e-3
        assert lorentz_cone_energy(p.detach(), q.detach(), curvature=1.0, aperture=0.01).item() < 1e-6

    p64 = torch.tensor([[0.1 - 1e-7, 0.01, -0.02]], dtype=torch.float64, requires_grad=True)
    q64 = torch.tensor([[0.1 + 1e-7, 0.015, 0.01]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: lorentz_distance(a, b, 1.0), (p64, q64))
    assert torch.autograd.gradcheck(lambda a, b: lorentz_pairwise_distance(a, b, 1.0), (p64, q64))
    assert torch.autograd.gradcheck(lambda a, b: lorentz_cone_energy(a, b, 1.0, 0.01), (p64, q64))
    assert abs(_lorentz_sinh_half_np(np.array([[1e-170, 0.0]]), np.array([[2e-170, 0.0]]), 1.0)[0, 0] - 5e-171) / 5e-171 < 1e-12

    # 2. cone_energy tiny-origin & unprojected huge norms
    p_s = torch.tensor([[1e-20, 0.0]], requires_grad=True)
    q_s = torch.tensor([[2e-20, 0.0]], requires_grad=True)
    cone_energy(p_s, q_s, 1.0, 0.1).sum().backward()
    assert torch.isfinite(p_s.grad).all() and torch.isfinite(q_s.grad).all()
    p_h = torch.tensor([[3e38, 0.0]], requires_grad=True)
    q_h = torch.tensor([[1e38, 0.0]], requires_grad=True)
    eh = cone_energy(p_h, q_h, 1.0, 0.1)
    eh.sum().backward()
    assert torch.isfinite(eh).all() and torch.isfinite(p_h.grad).all()

    # 3. _ScaledL2Norm grad_out * scale overflow & float64 high-curvature create_embedding
    lh = torch.tensor([[2e38, 0.0]], requires_grad=True)
    (5.0 * _safe_l2(lh, torch.zeros_like(lh))).sum().backward()
    assert torch.allclose(lh.grad, torch.tensor([[5.0, 0.0]]))
    t1 = torch.tensor([2e38], requires_grad=True)
    t2 = torch.tensor([0.0], requires_grad=True)
    (5.0 * _weighted_hypot([t1, t2])).sum().backward()
    assert t1.grad.item() == 5.0 and t2.grad.item() == 0.0
    assert create_embedding(4, 32, "hyperbolic", curvature=1e300, dtype=torch.float64).coordinates().abs().max().item() > 0.0
    assert create_embedding(4, 32, "lorentz", curvature=1e307, dtype=torch.float64).coordinates().abs().max().item() > 0.0

    # 4. box_log_probability exact huge-pos & subnormal/overflow-free backward
    lp_exact = box_log_probability(torch.tensor([[0.0]]), torch.tensor([[2.0]]), torch.tensor([[0.0]]), torch.tensor([[1.0]]), beta=0.5, temp=1e-16)
    assert abs(lp_exact.item() - (-3.5016)) < 0.01
    p_hi_sub = torch.tensor([[1e-9, 1e-9]], requires_grad=True)
    box_log_probability(torch.zeros(1, 2), p_hi_sub, torch.zeros(1, 2), torch.full((1, 2), 1e30), beta=1e-12, temp=1e-10).sum().backward()
    assert torch.isfinite(p_hi_sub.grad).all()
    c_lo_h = torch.tensor([[1e8, 1e8]], requires_grad=True)
    c_hi_h = torch.tensor([[0.0, 0.0]], requires_grad=True)
    box_log_probability(torch.full((1, 2), 1e20), torch.full((1, 2), 1e20), c_lo_h, c_hi_h, beta=0.05, temp=1e-20).sum().backward()
    assert torch.isfinite(c_lo_h.grad).all() and torch.isfinite(c_hi_h.grad).all()

    # 5. safe_infonce_loss +inf & _geom_distance f16 unit_scale
    assert safe_infonce_loss(torch.tensor([[float("inf"), 0.0, 1.0]])).item() == 0.0
    assert math.isinf(safe_infonce_loss(torch.tensor([[1.0, float("inf"), 0.5]])).item())
    gd16 = _geom_distance(torch.tensor([[0.0, 0.0]], dtype=torch.float16), torch.tensor([[40000.0, 0.0]], dtype=torch.float16), "hyperbolic", curvature=1e-12, unit_scale=True)
    assert abs(gd16.item() - 0.08004) < 0.002

    # 6. retrieval mixed-scale _euclidean_cdist & product NaN/inf propagation
    pts_m = np.array([[1e200, 0.0], [0.0, 0.0], [1.0, 0.0], [100.0, 0.0]])
    rk = rank_neighbors(pts_m, edge_index([[1, 2]], 4), queries=[1], geometry="euclidean")
    assert rk["mean_rank"] == 1.0 and rk["macro_average_precision"] == 1.0
    ps_r = (((0, 1), (1, 2)), ("euclidean", "euclidean"), (0.0, 0.0), (1.0, 1.0))
    assert np.isnan(_block_scores(np.array([[np.nan, 0.0]]), np.array([[0.0, 0.0]]), "product", None, None, None, block_spec=ps_r)[0, 0])
    assert np.isinf(_block_scores(np.array([[np.inf, 0.0]]), np.array([[0.0, 0.0]]), "product", None, None, None, block_spec=ps_r)[0, 0])

    # 7. ManifoldAdam alias, NaN/huge-grad row isolation, f16 load_state_dict, lr=1e40, f16/bf16 open-ball invariant
    p_ma = torch.nn.Parameter(torch.full((64, 16), 1e-3))
    opt_ma = ManifoldAdam(p_ma, lr=0.05, geometry="poincare", curvature=1e-16, clip_grad_norm=2.0)
    p_ma.grad = torch.ones_like(p_ma) * 1e25
    p_ma.grad[0, 0] = float("nan")
    opt_ma.step()
    assert torch.isfinite(p_ma.data[1:]).all() and not torch.allclose(p_ma.data[1:], torch.full((63, 16), 1e-3))

    p16 = torch.nn.Parameter(torch.full((4, 4), 0.1, dtype=torch.float16))
    opt16 = ManifoldAdam(p16, lr=0.01, geometry="poincare", curvature=1.0)
    p16.grad = torch.full_like(p16, 1e4)
    opt16.step()
    opt16_b = ManifoldAdam(p16, lr=0.01, geometry="poincare", curvature=1.0)
    opt16_b.load_state_dict(opt16.state_dict())
    assert opt16_b.state[p16]["v_0"].dtype == torch.float32 and torch.isfinite(opt16_b.state[p16]["v_0"]).all()

    for c_hi in (1e10, 1e14):
        pr = poincare_project(torch.ones((1, 16), dtype=torch.float16), c_hi)
        assert float((c_hi * pr.double().square().sum()).item()) < 1.0
        wc = torch.ones((1, 16), dtype=torch.float16)
        _project_cones_(wc, c_hi, 0.1, 0.985)
        assert float((c_hi * wc.double().square().sum()).item()) < 1.0
    p_bf = torch.nn.Parameter(torch.tensor([[0.9]], dtype=torch.bfloat16))
    opt_bf = ManifoldAdam(p_bf, lr=1.0, geometry="hyperbolic", curvature=1.0, riemannian_grad=False, max_poincare_scaled=0.999)
    p_bf.grad = torch.tensor([[-1.0]], dtype=torch.bfloat16)
    opt_bf.step()
    assert float(p_bf.data.double().abs().item()) < 1.0

    xc = torch.tensor([[1e25, 0.0]])
    poincare_adam_post_step_(xc, torch.zeros_like(xc), 1e-36, riemannian_grad=True)
    assert torch.isfinite(xc).all()
    zc = torch.tensor([[1e25, 0.0]])
    lorentz_adam_post_step_(zc, torch.zeros_like(zc), 1e-36, max_scaled_norm=40.0)
    assert torch.isfinite(zc).all()

    # 8. MPS-specific Metal FTZ, _pairwise_l2 row isolation, and MPS->CPU float64 state transfer
    if torch.backends.mps.is_available():
        pm = torch.tensor([[1e38, 0.0]], device="mps", requires_grad=True)
        qm = torch.tensor([[0.5e38, 0.0]], device="mps", requires_grad=True)
        em = lorentz_cone_energy(pm, qm, curvature=1.0, aperture=0.1)
        assert abs(em.item() - math.pi) < 0.02
        em.sum().backward()
        assert torch.isfinite(pm.grad).all() and torch.isfinite(qm.grad).all()
        zm = torch.zeros(2, 4, device="mps")
        vm = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]], device="mps") / math.sqrt(1e38)
        assert torch.isfinite(lorentz_distance(zm, vm, 1e38)).all()
        assert torch.isfinite(lorentz_pairwise_distance(zm, vm, 1e38)).all()
        ln = torch.tensor([[float("nan"), 0.0], [0.0, 0.0]], device="mps", requires_grad=True)
        rn = torch.tensor([[0.0, 0.0], [3.0, 4.0]], device="mps", requires_grad=True)
        dn = pairwise_distance(ln, rn, geometry="euclidean")
        assert abs(dn[1, 1].item() - 5.0) < 1e-5
        dn[1, 1].backward()
        assert torch.isfinite(ln.grad[1]).all() and torch.isfinite(rn.grad[1]).all()
        m_mv = create_embedding(4, 4, "hyperbolic", curvature=1.0).to("mps")
        opt_mv = _PoincareProjectedAdam(m_mv, lr=0.01)
        m_mv.coordinates().grad = torch.ones_like(m_mv.coordinates())
        opt_mv.step()
        m_mv.to("cpu").to(torch.float64)
        m_mv.coordinates().grad = torch.ones_like(m_mv.coordinates())
        opt_mv.step()
        assert m_mv.coordinates().dtype == torch.float64 and torch.isfinite(m_mv.coordinates()).all()


def test_audit6_wave8_io_sql_export_controls_hierarchy(tmp_path):
    """Audit #6 Wave 8: PLP DuckDB/Polars types, hierarchy exact float/object, graph bool/pickle, controls, export, relations, taxonomy."""
    from decimal import Decimal
    import duckdb
    import numpy as np
    import polars as pl
    from context.controls import permute_embedding
    from context.export import _strict_json_equal, concept_labels, export_embedding, file_sha, load_embedding
    from context.graph import Graph
    from context.hierarchy import select_taxonomy
    from context.model import EuclideanEmbedding
    from context.plp import extract_plp_concepts
    from context.relations import load_extra_relationships, load_lexical_tokens
    from context.taxonomy import omop_taxonomy, sql_omop_taxonomy

    # 1. PLP Polars UInt64 & DuckDB DOUBLE/UHUGEINT overflow
    df_u64 = pl.DataFrame({"conceptId": pl.Series([100, 200], dtype=pl.Int64), "analysisId": pl.Series([1 << 53, (1 << 53) + 1], dtype=pl.UInt64)})
    assert extract_plp_concepts(df_u64, analysis_ids=[1 << 53]) == [100]
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE covariateRef (conceptId BIGINT, analysisId DOUBLE)")
    con.execute("INSERT INTO covariateRef VALUES (100, 10.0), (200, 1e30), (300, 9223372036854775808.0)")
    assert extract_plp_concepts(con, analysis_ids=[10]) == [100]
    con2 = duckdb.connect(":memory:")
    con2.execute("CREATE TABLE covariateRef (conceptId BIGINT, analysisId UHUGEINT)")
    con2.execute("INSERT INTO covariateRef VALUES (100, 10), (200, 1000000000000000000000000)")
    assert extract_plp_concepts(con2, analysis_ids=[10]) == [100]

    # 2. hierarchy.py float precision, non-scalar/string root/seeds, Decimal NaN, torch 0-D object edges, exotic edge dtype
    for bad in (
        lambda: select_taxonomy(np.array([float(1 << 53)], dtype=np.float64), [], [], None, (1 << 53) + 1, "subtree"),
        lambda: select_taxonomy(np.array([float(1 << 24)], dtype=np.float32), [], [], [(1 << 24) + 1], None, "seeds"),
        lambda: select_taxonomy(np.array([1.0, 2.0]), [], [], None, [1.0], "subtree"),
        lambda: select_taxonomy(np.array([1.0, 2.0]), [], [], ["1.0"], None, "seeds"),
        lambda: select_taxonomy(np.array([[1], [2]], dtype=object), [[1]], [[2]], None, None, "all"),
    ):
        with pytest.raises(ValueError):
            bad()
    _, ids_h, _ = select_taxonomy(np.array([1.0, 2.0]), [], [], [1.0, 10**400], None, "seeds")
    assert list(ids_h) == [1.0]
    _, ids_dec, _ = select_taxonomy(np.array([Decimal("1.0"), Decimal("2.0")], dtype=object), [], [], [Decimal("1.0"), Decimal("NaN")], None, "seeds")
    assert list(ids_dec) == [Decimal("1.0")]
    tab_t, _, _ = select_taxonomy(np.array([1, 2], dtype=object), np.array([torch.tensor(1)], dtype=object), np.array([torch.tensor(2)], dtype=object), None, None, "all")
    assert len(tab_t) == 1
    _, ids_mix, _ = select_taxonomy(np.array([1, 2.5], dtype=object), [], [], [2.5], 2.5, "seeds")
    assert list(ids_mix) == [2.5]
    tab_dt, _, _ = select_taxonomy(np.array([1, 2], dtype=np.int64), np.array(["2020-01-01"], dtype="datetime64[D]"), np.array(["2020-01-02"], dtype="datetime64[D]"), None, None, "all")
    assert len(tab_dt) == 0

    # 3. graph.py bool-vs-int & non-1D & corrupt pickle MemoryError
    g_i = Graph(pl.DataFrame({"parent": [0, 0], "child": [1, 2], "relation": ["r", "r"]}))
    assert list(g_i.selective_subgraph(torch.tensor([True])).nodes()) == []
    assert list(g_i.ancestral_subgraph([True]).nodes()) == []
    with pytest.raises(ValueError):
        g_i.selective_subgraph(torch.tensor(1))
    with pytest.raises(ValueError):
        g_i.ancestral_subgraph(torch.tensor([[1]]))
    corrupt_p = tmp_path / "corrupt_p5.pkl"
    corrupt_p.write_bytes(b"\x80\x05\x95corrupt_bytes")
    with pytest.raises(ValueError):
        Graph.load(corrupt_p)

    # 4. export, relations, taxonomy, controls
    assert not _strict_json_equal({"nodes": 4}, {"nodes": 4.0})
    assert not _strict_json_equal({True: "a"}, {1: "a"})
    ex_dir = tmp_path / "ex"
    export_embedding(ex_dir, EuclideanEmbedding(3, 2), torch.tensor([10, 20, 30]), ["a", "b", "c"], 1, write_tsv=False)
    assert load_embedding(ex_dir / "embedding.pt")["concept_ids"].tolist() == [10, 20, 30]
    rel_f = tmp_path / "rel.csv"
    rel_f.write_text("source,relation,target\n10,r,20\n")
    syn_f = tmp_path / "syn.csv"
    syn_f.write_text("concept_id,text\n10,hello\n")
    for bad_ids in (torch.tensor(10), torch.tensor([[10, 20]]), np.array(10)):
        with pytest.raises(ValueError):
            concept_labels(bad_ids, None)
        with pytest.raises(ValueError):
            load_extra_relationships(rel_f, bad_ids)
        with pytest.raises(ValueError):
            load_lexical_tokens(syn_f, bad_ids)
    with pytest.raises(ValueError):
        omop_taxonomy("c", "r", None, None, "all", vocabulary_id="SNOMED", relationship_id=" ")
    with pytest.raises(ValueError):
        sql_omop_taxonomy(con, None, None, "all", vocabulary_id="SNOMED", relationship_id=None)

    permute_embedding(ex_dir / "embedding.pt", tmp_path / "p_ok", seed=1, strata={torch.tensor(10): "A", torch.tensor(20): "A"})
    for bad_st in ({10: [1, 2]}, {10: torch.tensor([1, 2])}, {torch.tensor([1, 2]): "A"}, "bad"):
        with pytest.raises(ValueError):
            permute_embedding(ex_dir / "embedding.pt", tmp_path / "p_bad", seed=1, strata=bad_st)
    for bad_ob in (torch.tensor(10), torch.tensor([[10, 20]]), True):
        with pytest.raises(ValueError):
            permute_embedding(ex_dir / "embedding.pt", tmp_path / "p_bado", seed=1, observed_ids=bad_ob)


def test_audit6_wave8_walks_recovery_panel_train(tmp_path):
    """Audit #6 Wave 8: walks Huffman/lockf/key_to_index/workers, recovery optimizer/kept/euclidean-disk, panel output/root, lr>1e35 & save_model."""
    import numpy as np
    import polars as pl
    from context.dataset import GraphEdges
    from context.graph import Graph
    from context.model import EuclideanEmbedding
    from context.panel import prepare
    from context.recovery import recover, save_progress
    from context.stopper import EarlyStopper
    from context.train import save_model

    # 1. recovery validation
    m_d = EuclideanEmbedding(4, 3, has_radius_column=True)
    with torch.no_grad():
        m_d.weight[:, -1].fill_(1.0)
    st = tmp_path / "stage_r"
    (st / "models").mkdir(parents=True)
    (st / "identity").write_text("id_w8")
    opt_a = torch.optim.Adam(m_d.parameters(), lr=0.01)
    m_d.weight.grad = torch.ones_like(m_d.weight)
    opt_a.step()
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_a)
    stp = EarlyStopper(patience=3)
    ord_g = torch.Generator().manual_seed(1)
    neg_g = np.random.default_rng(1)
    (st / "models" / "epoch_1-loss_1.000000-model.pt").write_bytes(b"ckpt")
    bstate = {
        "burn_completed": 0, "losses": [1.0, 0.9], "rates": [0.01, 0.01], "records": [],
        "kept": [(1.0, 1, "epoch_1-loss_1.000000-model.pt")], "best_validation": 0.0, "best_epoch": None, "done": False,
    }
    for mut in (
        lambda d: d["model"]["weight"].__setitem__((slice(None), -1), -2.0),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 0.0),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", float("nan")),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("lr", 1e39),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("amsgrad", True),
        lambda d: d["optimizer"]["state"][0].pop("exp_avg"),
        lambda d: d["optimizer"]["state"][0].__setitem__("exp_avg_sq", torch.ones(4, 1)),
        lambda d: d["state"].__setitem__("kept", [(0.5, 2, "epoch_1-loss_1.000000-model.pt")]),
        lambda d: d["state"].__setitem__("kept", [(1.0, 1, "epoch_1-loss_1.000000-model.pt"), (1.0, 1, "epoch_1-loss_1.000000-model.pt")]),
    ):
        save_progress(st, m_d, opt_a, ord_g, neg_g, sch, stp, bstate)
        pd_t = torch.load(st / "progress.pt", weights_only=True)
        mut(pd_t)
        torch.save(pd_t, st / "progress.pt")
        with pytest.raises(ValueError):
            recover(st, m_d, opt_a, ord_g, neg_g, sch, stp)

    # 2. save_model bool save_top & lr > 1e35 & panel output/root pre-validation
    with pytest.raises(ValueError):
        save_model(m_d, Args(save_top=True), tmp_path, 1, 0.5, [0.5])
    g = Graph(pl.DataFrame({"parent": [0, 0, 1, 1], "child": [1, 2, 3, 4], "relation": ["r"] * 4}))
    gf = tmp_path / "g.pkl"
    g.save(gf)
    with pytest.raises(ValueError):
        train(Args(training_method="contrastive", geometry="euclidean", learning_rate=1e39, graph_file=str(gf), output_directory=str(tmp_path), experiment_id="lr_hi", eval_interval=0))
    for bad_out in ("", "  ", 123, True):
        with pytest.raises(ValueError):
            prepare(graph=str(gf), output=bad_out)
    out_p = tmp_path / "panel_bad_root"
    with pytest.raises(ValueError):
        prepare(graph=str(gf), output=str(out_p), root=True)
    assert not (out_p / "panel.identity").exists()

    # 3. walks checkpoint Huffman / key_to_index / lockf / workers validation
    try:
        from gensim.models import Word2Vec
        from context.walks import walk_coordinates

        ds = GraphEdges(g.full_graph, directed=True)
        ws = tmp_path / "w_hs"
        ws.mkdir()
        walk_coordinates(ds, Args(training_method="walks", param=["objective=hs", "epochs=1", "walks_per_node=2", "walk_length=6", "window=2"], embedding_dim=4, seed=1), ws)
        a2 = Args(training_method="walks", param=["objective=hs", "epochs=2", "walks_per_node=2", "walk_length=6", "window=2"], embedding_dim=4, seed=1)
        for idx_m, mut in enumerate((
            lambda m: m.wv.expandos["point"].__setitem__(0, m.wv.expandos["point"][0].astype(np.float32)),
            lambda m: m.wv.expandos["code"].__setitem__(0, np.full(len(m.wv.expandos["code"][0]), 255, dtype=np.uint8)),
            lambda m: m.wv.key_to_index.__setitem__("N0", len(m.wv) + 50),
            lambda m: setattr(m.wv, "vectors_lockf", np.full(len(m.wv), np.nan, dtype=np.float32)),
            lambda m: setattr(m, "workers", 0),
        )):
            sub = tmp_path / f"w_bad_{idx_m}"
            sub.mkdir()
            wm = Word2Vec.load(str(ws / "walk.model"))
            mut(wm)
            wm.save(str(sub / "walk.model"), separately=[])
            with pytest.raises(ValueError):
                walk_coordinates(ds, a2, sub)
    except ImportError:
        pass


def test_audit6_wave8_curvature_product_landmarks(tmp_path):
    """Audit #6 Wave 8: product training-vs-eval consistency, curvature invariance, direct+landmark c=1e-16, high-c SGD, extreme euclidean Hydra+."""
    import numpy as np
    import polars as pl
    from context.dataset import GraphEdges
    from context.export import load_embedding
    from context.graph import Graph
    from context.landmarks import fit_coordinates, landmark_distances
    from context.train import output_folder

    edges = [(f"N{(i - 1) // 2}", f"N{i}", "is_a") for i in range(1, 16)]
    g = Graph(pl.DataFrame({"parent": [e[0] for e in edges], "child": [e[1] for e in edges], "relation": [e[2] for e in edges]}))
    gf = str(tmp_path / "dag.pkl")
    g.save(gf)

    # 1. Exact product manifold curvature invariance & training-vs-eval consistency
    maps = {}
    for c_val in (0.05, 1e4):
        a = Args(training_method="dual_context", geometry="product", geometry_param=[f"blocks=lorentz:4@{c_val},euclidean:4"],
                 embedding_dim=8, epochs=8, learning_rate=0.03, graph_file=gf, output_directory=str(tmp_path),
                 experiment_id=f"prod_{c_val}", device="cpu", seed=7, eval_interval=8, write_tsv=False)
        recs = train(a)
        maps[c_val] = recs[-1]["macro_average_precision"]
    assert abs(maps[0.05] - maps[1e4]) < 1e-4

    # 2. Dimensionless curvature invariance across c=1 vs c=1e-12 in dual_context, disks, and landmark Hydra+
    for name, method, geom, extra_p in (
        ("dual_h", "dual_context", "poincare", []),
        ("disks_h", "disks", "poincare", []),
        ("lm_h", "landmark", "poincare", ["refine_epochs=2"]),
    ):
        us = {}
        for c_val in (1.0, 1e-12):
            a = Args(training_method=method, geometry=geom, param=extra_p, curvature=c_val, embedding_dim=6, epochs=2,
                     learning_rate=0.02, batch_size=16, negative_samples=4, graph_file=gf, output_directory=str(tmp_path),
                     experiment_id=f"{name}_{c_val}", device="cpu", seed=11, eval_interval=0, write_tsv=False)
            train(a)
            pts = load_embedding(output_folder(a, geom) / "embedding.pt")["embeddings"].numpy()
            us[c_val] = (pts[:, :-1] if method == "disks" else pts) * math.sqrt(c_val)
        assert float(np.max(np.abs(us[1.0] - us[1e-12]))) < 1e-4

    # 3. Direct contrastive + landmark init at c=1e-16 has bounded loss; high-c SGD does not pin
    a_dl = Args(training_method="contrastive", param=["pairs=direct", "init_mode=landmark"], geometry="poincare",
                curvature=1e-16, embedding_dim=4, optimizer="adam", learning_rate=0.03, epochs=2, batch_size=8,
                negative_samples=2, graph_file=gf, output_directory=str(tmp_path), experiment_id="dir_lm",
                device="cpu", seed=1, eval_interval=1, write_tsv=False)
    assert train(a_dl)[0]["loss"] < 20.0
    a_sgd = Args(training_method="contrastive", param=["pairs=direct"], geometry="poincare", curvature=10000.0,
                 embedding_dim=4, optimizer="sgd", learning_rate=6.144, epochs=5, batch_size=16, negative_samples=4,
                 burn_in=True, graph_file=gf, output_directory=str(tmp_path), experiment_id="hi_sgd",
                 device="cpu", seed=1, eval_interval=0, write_tsv=False)
    train(a_sgd)
    pts_s = load_embedding(output_folder(a_sgd, "poincare") / "embedding.pt")["embeddings"].numpy()
    assert float(np.mean(np.linalg.norm(pts_s, axis=1) * 100.0 >= 0.98)) < 0.1

    # 4. Extreme euclidean_distance_scale Hydra+ refinement (1e35 & 1e-35)
    ds = GraphEdges(g.full_graph, directed=True)
    basis = landmark_distances(ds, 0, 4, 1)
    for eds in (1e35, 1e-35):
        mdl, _ = fit_coordinates(basis, Args(training_method="landmark", geometry="euclidean", euclidean_distance_scale=eds,
                                             param=["refine_epochs=2"], embedding_dim=4, batch_size=8, negative_samples=2, device="cpu", seed=1), 0, dataset=ds)
        assert torch.isfinite(mdl.coordinates()).all()


def test_audit6_wave9_math_geometry_optim_mps():
    """Audit #6 Wave 9: _project_lorentz_cones_ f16/bf16, cone_energy huge-child, box MPS temp>=3403, lorentz_to_poincare FTZ,
    Sterbenz Lorentz polar half_diff, chunked pairwise, bad-row backward isolation, f16 open-ball, ManifoldAdam & retrieval."""
    import copy
    import math
    import numpy as np
    from context.loss import safe_infonce_loss
    from context.model import (
        _ScaledL2Norm,
        create_embedding,
        lorentz_distance,
        lorentz_logmap0,
        lorentz_pairwise_distance,
        lorentz_to_poincare,
        pairwise_distance,
        poincare_expmap,
        poincare_expmap0,
        poincare_logmap0,
        poincare_mobius_add,
        poincare_project,
        poincare_to_lorentz,
    )
    from context.optim import ManifoldAdam, _PoincareProjectedAdam, lorentz_adam_post_step_, poincare_adam_post_step_
    from context.retrieval import _euclidean_cdist, _lorentz_sinh_half_np, edge_index, rank_neighbors
    from context.sota import _geom_distance, _project_lorentz_cones_, box_log_probability, cone_energy, lorentz_cone_energy

    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devs:
        # 1. _project_lorentz_cones_ f16/bf16
        for dt in (torch.float16, torch.bfloat16):
            w = torch.tensor([[1.0, 2.0], [0.0, 0.0]], dtype=dt, device=dev)
            _project_lorentz_cones_(w, 0.2, 10.0)
            assert torch.isfinite(w).all()

        # 2. cone_energy interior-parent + huge-child continuity & grad
        p = torch.tensor([[0.8, 0.0], [0.8, 0.0]], device=dev, requires_grad=True)
        ch = torch.tensor([[7.38, 0.0], [7.40, 0.0]], device=dev, requires_grad=True)
        e = cone_energy(p, ch, curvature=1.0, aperture=0.1)
        assert abs(e[0].item() - e[1].item()) < 1e-3
        e[1].backward()
        assert torch.isfinite(p.grad).all() and p.grad[1].abs().sum().item() > 0.1
        assert torch.isfinite(ch.grad).all() and ch.grad[1].abs().sum().item() > 1e-4

        # 3. box_log_probability extreme temp backward (MPS temp >= 3403)
        p_lo = torch.tensor([[-1.0, -1.0]], device=dev, requires_grad=True)
        p_hi = torch.tensor([[1.0, 1.0]], device=dev, requires_grad=True)
        c_lo = torch.tensor([[0.0, 0.0]], device=dev, requires_grad=True)
        c_hi = torch.tensor([[2.0, 2.0]], device=dev, requires_grad=True)
        box_log_probability(p_lo, p_hi, c_lo, c_hi, beta=0.05, temp=1e10).backward()
        assert torch.isfinite(p_lo.grad).all()

        # 4. lorentz_to_poincare Metal FTZ at c=1e38/3e38
        z_ftz = torch.tensor([[1.0 / math.sqrt(1e38), 0.0]], device=dev, requires_grad=True)
        p_ftz = lorentz_to_poincare(z_ftz, curvature=1e38)
        exact_ftz = (1.0 / (1.0 + math.sqrt(2.0))) / math.sqrt(1e38)
        assert abs(p_ftz[0, 0].item() - exact_ftz) / exact_ftz < 1e-4
        p_ftz.sum().backward()
        assert torch.isfinite(z_ftz.grad).all()

        # 5. Low-precision open-ball strictness across all 5 Poincaré primitives
        c_adv = 9.382499223707e13
        y_pp = poincare_project(torch.full((1, 3), 1e-4, dtype=torch.float16, device=dev), c_adv, max_scaled=0.995)
        assert math.sqrt(c_adv) * float(np.linalg.norm(y_pp.cpu().double().numpy())) < 1.0
        for dt in (torch.float16, torch.bfloat16):
            y_e0 = poincare_expmap(torch.full((1, 64), 1e-4, dtype=dt, device=dev), torch.zeros(1, 64, dtype=dt, device=dev), 2.092e12, step_scale=0.0)
            assert math.sqrt(2.092e12) * float(np.linalg.norm(y_e0.cpu().double().numpy())) < 1.0
            y_0 = poincare_expmap0(torch.full((1, 64), 1.0, dtype=dt, device=dev), 2.092e12)
            assert math.sqrt(2.092e12) * float(np.linalg.norm(y_0.cpu().double().numpy())) < 1.0
            y_l2p = lorentz_to_poincare(torch.tensor([[5000.0, 0.0]], dtype=dt, device=dev), curvature=1.0)
            assert float(np.linalg.norm(y_l2p.cpu().double().numpy())) < 1.0
            y_ma = poincare_mobius_add(torch.tensor([[0.99, 0.0]], dtype=dt, device=dev), torch.tensor([[0.99, 0.0]], dtype=dt, device=dev), c=1.0)
            assert float(np.linalg.norm(y_ma.cpu().double().numpy())) < 1.0

        # 6. f16 c=1e-12 no +-inf overflow & ManifoldAdam extreme euc_block_scale
        pf = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float16, device=dev))
        optf = ManifoldAdam(pf, lr=0.2, geometry="hyperbolic", curvature=1e-12)
        pf.grad = torch.ones_like(pf)
        optf.step()
        assert torch.isfinite(pf.data).all()
        xc = torch.full((2, 2), 0.2, dtype=torch.float16, device=dev)
        poincare_adam_post_step_(xc, torch.zeros_like(xc), c=1e-12)
        assert torch.isfinite(xc).all()
        zc = torch.full((2, 2), 0.5, dtype=torch.float16, device=dev)
        lorentz_adam_post_step_(zc, torch.zeros_like(zc), c=1e-12, max_scaled_norm=30.0)
        assert torch.isfinite(zc).all()
        pe = torch.nn.Parameter(torch.full((2, 2), 1e5, dtype=torch.float32, device=dev))
        oe = ManifoldAdam(pe, lr=1e-2, geometry="euclidean", euc_block_scale=1e39)
        pe.grad = torch.ones_like(pe)
        oe.step()
        assert torch.isfinite(pe.data).all() and (pe.data > 1e4).all()

        # 7. Backward bad-row isolation, +-inf -> +inf, pairwise_distance 1e+-30, product extreme weights
        sc = torch.tensor([[float("nan"), 1.0], [1.0, 0.0]], device=dev, requires_grad=True)
        safe_infonce_loss(sc, reduction="none")[1].backward()
        assert (sc.grad[0] == 0).all()
        pl_t = torch.tensor([[float("nan"), 0.5], [0.3, 0.4]], device=dev, requires_grad=True)
        ql_t = torch.tensor([[0.2, 0.3], [0.1, 0.8]], device=dev, requires_grad=True)
        lorentz_distance(pl_t, ql_t, 1.0)[1].backward()
        assert (pl_t.grad[0] == 0).all()
        assert torch.isinf(lorentz_distance(torch.tensor([[float("inf"), 0.5]], device=dev), torch.tensor([[10.0, 0.3]], device=dev), 1.0)).all()
        for fn in (poincare_to_lorentz, lorentz_to_poincare, poincare_logmap0, lorentz_logmap0):
            xt = torch.tensor([[float("nan"), 0.1], [0.2, 0.3]], device=dev, requires_grad=True)
            fn(xt, 1.0)[1].sum().backward()
            assert (xt.grad[0] == 0).all()
        a30 = torch.tensor([[1e30, 0.0]], device=dev)
        with torch.no_grad():
            assert abs(pairwise_distance(a30, torch.zeros_like(a30), geometry="euclidean").item() - 1e30) / 1e30 < 1e-5
        spec_ov = ([(0, 2), (2, 4)], ["lorentz", "euclidean"], [1e38, 0.0], [1e-20, 1e20])
        assert torch.isfinite(_geom_distance(torch.ones(1, 4, device=dev) * 1e-19, torch.zeros(1, 4, device=dev), "product", prod_spec=spec_ov, unit_scale=True)).all()

    # 8. Sterbenz polar precision, retrieval underflow, MPS->CPU f64 load_state_dict, __init__ validations, zero-width
    p_38 = torch.tensor([[1.05e19, 0.0]], dtype=torch.float32)
    q_38 = torch.tensor([[1.05e19 * (1.0 + 1e-5), 0.0]], dtype=torch.float32)
    d_ex = lorentz_distance(p_38.double(), q_38.double(), curvature=1e-38).item()
    d_32 = lorentz_distance(p_38, q_38, curvature=1e-38).item()
    assert abs(d_32 - d_ex) / d_ex < 1e-4
    u_300 = np.array([[0.54e150, 0.72e150]], dtype=np.float64)
    v_300 = np.array([[(0.54 + 0.8e-13) * 1e150, (0.72 - 0.6e-13) * 1e150]], dtype=np.float64)
    assert abs(_lorentz_sinh_half_np(u_300, v_300, 1e-300)[0, 0] - 5.0006508335501979e-14) < 1e-25
    assert np.isinf(_lorentz_sinh_half_np(np.array([[np.inf, 0.0]]), np.array([[10.0, 0.0]]), 1.0)[0, 0])
    a_u = np.array([[1.0, 0.0], [1.0, 1e-200], [1.0, 2e-200]], dtype=np.float64)
    assert abs(_euclidean_cdist(a_u[:1], a_u[1:2])[0, 0] - 1e-200) < 1e-210
    assert rank_neighbors(a_u, edge_index([[0, 1]], 3), [0], geometry="euclidean")["mean_rank"] == 1.0
    assert _ScaledL2Norm.apply(torch.empty(4, 0)).shape == (4,)
    with pytest.raises(ValueError):
        safe_infonce_loss(torch.empty(3, 0))
    for bad_kw in (dict(geometry="euclidean", clip_grad_norm=-1.0), dict(geometry="hyperbolic", curvature=0.0), dict(geometry="product", prod_spec=None)):
        with pytest.raises(ValueError):
            ManifoldAdam(torch.nn.Parameter(torch.ones(2, 2)), **bad_kw)
    if torch.backends.mps.is_available():
        pm = torch.nn.Parameter(torch.randn(4, 4, device="mps", dtype=torch.float32) * 0.1)
        om = ManifoldAdam(pm, lr=1e-2, geometry="poincare", curvature=1.0)
        pm.grad = torch.ones_like(pm)
        om.step()
        pc64 = torch.nn.Parameter(torch.randn(4, 4, dtype=torch.float64) * 0.1)
        oc64 = ManifoldAdam(pc64, lr=1e-2, geometry="poincare", curvature=1.0)
        oc64.load_state_dict(copy.deepcopy(om.state_dict()))
        pc64.grad = torch.ones_like(pc64)
        oc64.step()
        assert torch.isfinite(pc64).all()


def test_audit6_wave9_io_sql_controls_graph_landmarks(tmp_path):
    """Audit #6 Wave 9: controls uint64/bad-labels, FIFO guards, hierarchy NaT/numeric-dedup/concept_ids,
    DuckDB DECIMAL(38,25) taxonomy & PLP, graph ImportError/bool-vs-int, relations hub_cap, landmarks scale-aware collisions."""
    from decimal import Decimal
    import json
    import os
    import duckdb
    import numpy as np
    import polars as pl
    import rustworkx as rx
    from context.controls import permute_embedding
    from context.dataset import GraphEdges
    from context.export import concept_labels, file_sha, load_embedding, load_model
    from context.graph import Graph
    from context.hierarchy import select_taxonomy
    from context.landmarks import fit_coordinates, landmark_distances
    from context.plp import extract_plp_concepts
    from context.relations import load_extra_relationships
    from context.taxonomy import sql_omop_taxonomy
    from context.train import output_folder

    # 1. FIFO rejection (POSIX)
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        for fn in (
            lambda: load_embedding(fifo),
            lambda: load_model(fifo),
            lambda: concept_labels([1], fifo),
            lambda: extract_plp_concepts(fifo),
            lambda: file_sha(fifo),
            lambda: Graph.load(fifo),
            lambda: Graph.from_omop(fifo, [1]),
        ):
            with pytest.raises(ValueError):
                fn()

    # 2. controls uint64 train edges & corrupt labels.tsv
    edges15 = [(i, 2 * i + 1) for i in range(7)] + [(i, 2 * i + 2) for i in range(7)]
    g15 = Graph(pl.DataFrame({"parent": [u for u, _ in edges15], "child": [v for _, v in edges15], "relation": ["subsumes"] * len(edges15)}))
    gp = tmp_path / "g15.pkl"
    g15.save(gp)
    c_args = Args(training_method="svd", geometry="euclidean", graph_file=str(gp), graph_id="full",
                  root_node_label=0, output_directory=str(tmp_path), experiment_id="ctrl_w9", embedding_dim=4,
                  validation_fraction=0.2, eval_interval=1, write_tsv=True)
    train(c_args)
    ed = output_folder(c_args, "euclidean")
    with np.load(ed / "partitions.npz") as oldp:
        tr, va, te = oldp["train"], oldp["validation"], oldp["test"]
    np.savez(ed / "partitions.npz", train=tr.astype(np.uint64), validation=va, test=te)
    new_sha = file_sha(ed / "partitions.npz")
    pt = torch.load(ed / "embedding.pt", map_location="cpu", weights_only=True)
    pt["metadata"]["split_sha256"] = new_sha
    torch.save(pt, ed / "embedding.pt")
    meta = json.loads((ed / "embedding.json").read_text())
    meta["split_sha256"] = new_sha
    meta["payload_sha256"] = file_sha(ed / "embedding.pt")
    (ed / "embedding.json").write_text(json.dumps(meta))
    permute_embedding(ed / "embedding.pt", tmp_path / "perm_u64", matching="degree", graph_file=gp)
    (ed / "labels.tsv").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ValueError):
        permute_embedding(ed / "embedding.pt", tmp_path / "perm_badlbl", matching="none", write_tsv=True)

    # 3. hierarchy NaT, numeric object dedup, concept_ids validation
    v_nat = np.array(["2020-01-02", "NaT", "2020-01-01"], dtype="datetime64[D]")
    with pytest.raises(ValueError):
        select_taxonomy(v_nat, np.array(["2020-01-01"], dtype="datetime64[D]"), np.array(["2020-01-02"], dtype="datetime64[D]"), None, np.datetime64("2020-01-01", "D"), "subtree")
    summ = select_taxonomy(
        np.array([Decimal("1"), Decimal("2")], dtype=object),
        np.array([Decimal("1")], dtype=object),
        np.array([Decimal("2")], dtype=object),
        [1, Decimal("1"), 1.0, np.float64(1.0), 2],
        Decimal("1"),
        "seeds",
    )[2]
    assert summ["requested"] == 2 and summ["covered"] == 2 and summ["excluded_unknown_ids"] == 0
    for bad_cids in (torch.tensor(1), np.array(1), 123, "ab", ["a", np.array(["b", "c"])]):
        with pytest.raises(ValueError):
            select_taxonomy(np.array(["a", "b"]), np.array(["a"]), np.array(["b"]), bad_cids, "a", "seeds")

    # 4. DuckDB DECIMAL(38, 25) taxonomy & PLP
    dc = duckdb.connect(":memory:")
    dc.execute("CREATE TABLE concept (concept_id DECIMAL(38, 25), vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
    dc.execute("CREATE TABLE concept_relationship (concept_id_1 DECIMAL(38, 25), concept_id_2 DECIMAL(38, 25), relationship_id VARCHAR, invalid_reason VARCHAR)")
    dc.execute("INSERT INTO concept VALUES (1, 'SNOMED', 'S', NULL), (2, 'SNOMED', 'S', NULL)")
    dc.execute("INSERT INTO concept_relationship VALUES (2, 1, 'Is a', NULL)")
    assert list(sql_omop_taxonomy(dc, None, 1, "subtree")[1]) == [1, 2]
    with pytest.raises(ValueError):
        sql_omop_taxonomy(dc, None, 10**14, "subtree")
    with pytest.raises(ValueError):
        sql_omop_taxonomy(dc, "2", 1, "seeds")
    dc2 = duckdb.connect(":memory:")
    dc2.execute("CREATE TABLE covariateRef (conceptId BIGINT, analysisId DECIMAL(38, 25))")
    dc2.execute("INSERT INTO covariateRef VALUES (100, 1), (200, 2)")
    assert extract_plp_concepts(dc2, analysis_ids=[1, 10**13]) == [100]

    # 5. graph ImportError/bool-vs-int & relations hub_cap & landmarks collisions/negative_samples
    gb = tmp_path / "g_corrupt.pkl"
    gb.write_bytes(gp.read_bytes().replace(b"numpy", b"nuXpy"))
    with pytest.raises(ValueError):
        Graph.load(gb)
    g_nb = Graph.__new__(Graph)
    g_nb.full_graph = rx.PyDiGraph()
    g_nb.full_graph.add_nodes_from([np.bool_(True), 2])
    g_nb.subgraph = {}
    assert list(g_nb.ancestral_subgraph([1]).nodes()) == []
    assert list(g_nb.ancestral_subgraph([True]).nodes()) == [np.bool_(True)]
    g_bt = Graph.__new__(Graph)
    g_bt.full_graph = rx.PyDiGraph()
    g_bt.full_graph.add_nodes_from([1, 2])
    g_bt.subgraph = {"bools": rx.PyDiGraph()}
    g_bt.subgraph["bools"].add_nodes_from([True, 2])
    g_bt.save(tmp_path / "g_bt.pkl")
    assert [type(x).__name__ for x in Graph.load(tmp_path / "g_bt.pkl").subgraph["bools"].nodes()] == ["bool", "int"]
    rel_f = tmp_path / "rel.tsv"
    rel_f.write_text("source\trelation\ttarget\n0\tr\t1\n")
    for bad_hc in ("10", 0, False):
        with pytest.raises(ValueError):
            load_extra_relationships(rel_f, [0, 1], hub_cap=bad_hc)
    ds15 = GraphEdges(g15.full_graph, directed=True)
    b15 = landmark_distances(ds15, 0, 8, 1)
    _, det = fit_coordinates(b15, Args(training_method="landmark", geometry="euclidean", euclidean_distance_scale=1e6, embedding_dim=4, param=["refine_epochs=2"]), 0, dataset=ds15)
    assert det["distinct_coordinate_rows"] == 15 and det["nodes_sharing_coordinates"] == 0
    with pytest.raises(ValueError):
        fit_coordinates(b15, Args(training_method="landmark", geometry="euclidean", embedding_dim=4, negative_samples=5.5, param=["refine_epochs=1"]), 0, dataset=ds15)


def test_audit6_wave9_walks_recovery_panel_train_refit(tmp_path):
    """Audit #6 Wave 9: walks layer1_size/deadlock/sample/lockf, recovery/autoencoder optimizer flags & step dtypes,
    burn_in_lr_divisor & refit lr<=1e35, save_model validation, panel identity cleanup & np.int64 root."""
    import json
    import pickle
    import numpy as np
    import polars as pl
    from context.dataset import GraphEdges
    from context.graph import Graph
    from context.model import create_embedding
    from context.panel import plan as panel_plan, prepare as panel_prepare
    from context.recovery import recover, save_progress
    from context.refit import refit
    from context.stopper import EarlyStopper
    from context.train import save_model

    edges15 = [(i, 2 * i + 1) for i in range(7)] + [(i, 2 * i + 2) for i in range(7)]
    g15 = Graph(pl.DataFrame({"parent": [u for u, _ in edges15], "child": [v for _, v in edges15], "relation": ["subsumes"] * len(edges15)}))
    gp = tmp_path / "g15.pkl"
    g15.save(gp)
    ds15 = GraphEdges(g15.full_graph, directed=True)

    # 1. walks tamper rejection (layer1_size SIGSEGV, deadlock fields, sample mismatch, lockf)
    try:
        from gensim.models import Word2Vec
        from context.walks import walk_coordinates

        ws = tmp_path / "wstage"
        ws.mkdir()
        walk_coordinates(ds15, Args(training_method="deepwalk", geometry="euclidean", embedding_dim=8, param=["epochs=1", "walks_per_node=2", "walk_length=8"]), ws)
        orig = (ws / "walk.model").read_bytes()
        w2 = Args(training_method="deepwalk", geometry="euclidean", embedding_dim=8, param=["epochs=2", "walks_per_node=2", "walk_length=8"])
        for mut in (
            lambda m: setattr(m, "layer1_size", 1),
            lambda m: setattr(m, "batch_words", "bad"),
            lambda m: setattr(m, "random", None),
            lambda m: setattr(m, "wv", 123),
            lambda m: setattr(m, "sample", 0.001),
            lambda m: m.wv.vectors_lockf.fill(3e38),
            lambda m: setattr(m, "lifecycle_events", "bad"),
        ):
            (ws / "walk.model").write_bytes(orig)
            m = Word2Vec.load(str(ws / "walk.model"))
            mut(m)
            with (ws / "walk.model").open("wb") as wf:
                pickle.dump(m, wf)
            with pytest.raises(ValueError):
                walk_coordinates(ds15, w2, ws)
    except ImportError:
        pass

    # 2. recovery optimizer param_groups & state hardening
    st = tmp_path / "rec_st"
    (st / "models").mkdir(parents=True)
    (st / "identity").write_text("id1")
    mdl = create_embedding(5, 4, geometry="euclidean")
    opt = torch.optim.Adam(mdl.parameters(), lr=0.01)
    mdl.coordinates().grad = torch.ones_like(mdl.coordinates())
    opt.step()
    save_progress(st, mdl, opt, torch.Generator().manual_seed(1), np.random.default_rng(1),
                  torch.optim.lr_scheduler.ReduceLROnPlateau(opt), EarlyStopper(patience=3),
                  {"burn_completed": 0, "losses": [1.0], "rates": [0.01], "records": [], "kept": [], "best_validation": -1.0, "best_epoch": None, "done": False})
    orig_p = (st / "progress.pt").read_bytes()
    for mut in (
        lambda d: d["optimizer"]["param_groups"][0].pop("weight_decay"),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("weight_decay", 1e300),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("eps", 1e-300),
        lambda d: d["optimizer"]["param_groups"][0].__setitem__("capturable", True),
        lambda d: d["optimizer"]["param_groups"][0].update({"foreach": True, "differentiable": True}),
        lambda d: d["optimizer"]["state"][0].__setitem__("step", torch.tensor(255, dtype=torch.uint8)),
        lambda d: d["optimizer"]["state"][0].__setitem__("exp_avg", "bad"),
    ):
        (st / "progress.pt").write_bytes(orig_p)
        d = torch.load(st / "progress.pt", map_location="cpu", weights_only=True)
        mut(d)
        torch.save(d, st / "progress.pt")
        mdl2 = create_embedding(5, 4, geometry="euclidean")
        opt2 = torch.optim.Adam(mdl2.parameters(), lr=0.01)
        with pytest.raises(ValueError):
            recover(st, mdl2, opt2, torch.Generator(), np.random.default_rng(1),
                    torch.optim.lr_scheduler.ReduceLROnPlateau(opt2), EarlyStopper(patience=3))

    # 3. burn_in_lr_divisor, refit lr<=1e35, whitespace output_directory, save_model, panel
    with pytest.raises(ValueError):
        train(Args(training_method="contrastive", geometry="euclidean", graph_file=str(gp), graph_id="full",
                   output_directory=str(tmp_path), experiment_id="bi_ov", learning_rate=1e34, burn_in=True, burn_in_epochs=1, burn_in_lr_divisor=0.01, eval_interval=0))
    with pytest.raises(ValueError):
        refit(Args(training_method="contrastive", geometry="euclidean", graph_file=str(gp), graph_id="full",
                   output_directory=str(tmp_path), experiment_id="rf_ov", eval_interval=0), [1e36], None)
    with pytest.raises(ValueError):
        train(Args(training_method="svd", geometry="euclidean", graph_file=str(gp), graph_id="full",
                   output_directory="   ", experiment_id="ws", eval_interval=0))
    for bad_ep in (True, 0, -1, 1.5, "1"):
        with pytest.raises(ValueError):
            save_model(mdl, Args(save_top=1), tmp_path / "sm", bad_ep, 0.5, [0.5])
    with pytest.raises(ValueError):
        save_model(mdl, Args(save_top=1, model_file="../escape.pt"), tmp_path / "sm", 1, 0.5, [0.5])
    save_model(mdl, Args(save_top=1), tmp_path / "sm_big", 1, 1e300, [1e300])

    tpl = tmp_path / "tpl.json"
    tpl.write_text(json.dumps({
        "schema": "context-representation-panel/1",
        "shared": {"graph_id": "full", "directed": True, "embedding_dim": 4, "validation_fraction": 0.0, "eval_interval": 0},
        "arms": [{"name": "svd", "settings": {"training_method": "svd", "geometry": "euclidean"}}],
    }))
    p_out = tmp_path / "panel_out"
    with pytest.raises(ValueError):
        panel_prepare(template=tpl, graph=gp, output=p_out, root="NONEXISTENT")
    assert not (p_out / "panel.identity").exists()
    assert panel_prepare(template=tpl, graph=gp, output=p_out, root=np.int64(0))["root_node_label"] == 0
    with pytest.raises(ValueError):
        panel_plan(123)
    with pytest.raises(ValueError):
        panel_prepare(template=tpl, graph=gp, output=tmp_path / "p_bad", extra_relationships=123)


def test_audit6_wave9_scale_weighted_product_flat_landmark(tmp_path):
    """Audit #6 Wave 9: Euclidean scale invariance across neural trainers, weighted-Euclidean product manifolds,
    product+extra_relationships curvature invariance, and tiny-c (1e-16) landmark flat limit."""
    import math
    import numpy as np
    import polars as pl
    from context.dataset import GraphEdges
    from context.export import load_embedding
    from context.graph import Graph
    from context.landmarks import fit_coordinates, landmark_distances
    from context.retrieval import rank_neighbors
    from context.train import output_folder

    dag_edges = sorted(set(
        [((i - 1) // 2, i) for i in range(1, 25)]
        + [((i - 3) // 2, i) for i in range(5, 25) if i % 3 == 0]
    ))
    g = Graph(pl.DataFrame({"parent": [u for u, _ in dag_edges], "child": [v for _, v in dag_edges], "relation": ["subsumes"] * len(dag_edges)}))
    gp = tmp_path / "dag.pkl"
    g.save(gp)
    ds_u = GraphEdges(g.full_graph, directed=False)
    ds_d = GraphEdges(g.full_graph, directed=True)

    # 1. Euclidean distance_scale invariance (s=1 vs 1e-12 vs 1e12) across dual_context, disks, contrastive(direct/transitive)
    for tag, kw in (
        ("dc", dict(training_method="dual_context", epochs=5, learning_rate=0.03)),
        ("dk", dict(training_method="disks", param=["init_mode=landmark"], epochs=5, learning_rate=0.03)),
        ("ct", dict(training_method="contrastive", param=["pairs=transitive"], epochs=5, learning_rate=0.03)),
        ("cd", dict(training_method="contrastive", param=["pairs=direct"], optimizer="adam", epochs=6, learning_rate=0.05, directed=False)),
    ):
        ref = None
        for s_val in (1.0, 1e-12, 1e12):
            a = Args(geometry="euclidean", euclidean_distance_scale=s_val, graph_file=str(gp), graph_id="full",
                     root_node_label=0, output_directory=str(tmp_path), experiment_id=f"{tag}_{s_val}",
                     embedding_dim=6, device="cpu", eval_interval=0, seed=7, **kw)
            train(a)
            pts = load_embedding(output_folder(a, "euclidean") / "embedding.pt")["embeddings"].double().numpy()
            c_pts = pts[:, :-1] if tag == "dk" else pts
            u = c_pts * s_val
            if ref is None:
                ref = u
            else:
                assert float(np.max(np.abs(u - ref))) < 1e-4

    # 2. Weighted-Euclidean & pure-Euclidean product manifolds
    for spec_str in ("euclidean:3*1e-12,euclidean:3*1e-12", "lorentz:3@1e4*1.0,euclidean:3*1e12"):
        a = Args(training_method="dual_context", geometry="product", geometry_param=[f"blocks={spec_str}"],
                 graph_file=str(gp), graph_id="full", root_node_label=0, output_directory=str(tmp_path),
                 experiment_id=f"wp_{abs(hash(spec_str)) % 10000}", embedding_dim=6, epochs=12,
                 learning_rate=0.03, device="cpu", eval_interval=0, seed=7)
        train(a)
        emb = load_embedding(output_folder(a, "product") / "embedding.pt")
        m = emb["metadata"]
        bs = ([tuple(x) for x in m["block_slices"]], m["block_geoms"], m["block_curvatures"], m["block_weights"])
        assert rank_neighbors(emb["embeddings"].double().numpy(), ds_u.neighbor_rows, np.arange(25), geometry="product", block_spec=bs)["macro_average_precision"] > 0.65

    # 3. product_manifold + extra_relationships curvature invariance
    rel = tmp_path / "rel.tsv"
    rel.write_text("source\trelation\ttarget\n" + "\n".join(f"{i}\tr\tA{i % 4}" for i in range(1, 25)) + "\n")
    u_ref = None
    for c_val in (1e-12, 1.0, 1e4):
        a = Args(training_method="product_manifold", geometry="product", geometry_param=[f"blocks=lorentz:3@{c_val},euclidean:3"],
                 graph_file=str(gp), graph_id="full", root_node_label=0, output_directory=str(tmp_path),
                 experiment_id=f"pr_{c_val}", embedding_dim=6, epochs=5, learning_rate=0.03,
                 extra_relationships=str(rel), eval_interval=0, seed=7)
        train(a)
        u_euc = load_embedding(output_folder(a, "product") / "embedding.pt")["embeddings"].numpy()[:, 3:] * math.sqrt(c_val)
        if u_ref is None:
            u_ref = u_euc
        else:
            assert float(np.max(np.abs(u_euc - u_ref))) < 1e-4

    # 4. Tiny-c (1e-16) hyperbolic/lorentz landmark flat limit (full rank)
    basis = landmark_distances(ds_d, 0, 10, 1)
    for g_name in ("hyperbolic", "lorentz"):
        m_t, det_t = fit_coordinates(basis, Args(training_method="landmark", geometry=g_name, curvature=1e-16, embedding_dim=6, landmark_edge_length=0.75), 0)
        assert det_t["effective_dimensions"] == 6 and float(m_t.coordinates().abs().max().item()) > 0.5


def test_audit6_wave10_math_broadcast_lowp_optim_and_eval():
    """Wave 10 regression: _IsolateBadRows broadcast, _scaled_euc_dist, f16 +-inf & NaN grad, bf16 eval, MPS _check_points, _div_row_safe, losses, zero-width & chunked _pairwise_l2."""
    import numpy as np
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context.eval import _check_points, evaluate_model, to_linear_features
    from context.loss import candidate_loss, poincare_embeddings_loss
    from context.model import (
        _ScaledL2Norm,
        _pairwise_l2,
        _scaled_euc_dist,
        create_embedding,
        lorentz_distance,
        lorentz_logmap0,
        lorentz_to_poincare,
        pairwise_distance,
        poincare_expmap,
        poincare_expmap0,
        poincare_logmap0,
        poincare_mobius_add,
        poincare_project,
        poincare_to_lorentz,
    )
    from context.optim import ManifoldAdam, _div_row_safe
    from context.sota import _product_global_scale, box_log_probability, cone_energy, lorentz_cone_energy

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    g = rx.PyDiGraph()
    g.add_nodes_from(range(6))
    for i in range(1, 6):
        g.add_edge((i - 1) // 2, i, "r")
    ds = GraphEdges(g, directed=False)

    for dev in devices:
        # 1. _IsolateBadRows broadcasted inputs & B == K isolation
        a = torch.randn(2, 1, 4, device=dev, requires_grad=True)
        b = torch.randn(3, 4, device=dev, requires_grad=True)
        lorentz_distance(a, b, 1.0).sum().backward()
        assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()

        a3 = torch.tensor([[[float("nan"), 0.0, 0.0, 0.0]], [[0.2, 0.1, 0.0, 0.0]], [[0.3, 0.2, 0.0, 0.0]]], device=dev, requires_grad=True)
        b3 = torch.tensor([[0.1, 0.2, 0.0, 0.0], [0.4, 0.1, 0.0, 0.0], [0.2, 0.3, 0.0, 0.0]], device=dev, requires_grad=True)
        lorentz_distance(a3, b3, 1.0)[0, 2].backward()
        assert torch.isnan(b3.grad).any(dim=-1).tolist() == [False, False, True]

        p_b = torch.randn(2, 1, 4, device=dev, requires_grad=True)
        q_b = torch.randn(3, 4, device=dev, requires_grad=True)
        cone_energy(p_b * 0.2, q_b * 0.2, 1.0).sum().backward()
        lorentz_cone_energy(p_b * 0.2, q_b * 0.2, 1.0).sum().backward()
        p_lo = torch.zeros(2, 1, 3, device=dev, requires_grad=True)
        p_hi = torch.ones(2, 1, 3, device=dev, requires_grad=True)
        c_lo = torch.full((3, 3), 0.1, device=dev, requires_grad=True)
        c_hi = torch.full((3, 3), 0.9, device=dev, requires_grad=True)
        box_log_probability(p_lo, p_hi, c_lo, c_hi).sum().backward()

        # 2. _scaled_euc_dist d(x, x) == 0 at huge scale & scale > fmax^2
        x = torch.tensor([[1000.0, 0.0]], dtype=torch.float32, device=dev)
        assert _scaled_euc_dist(x, x, 1e36).item() == 0.0
        m80 = create_embedding(4, 3, geometry="euclidean", root_concept_index=0, euclidean_distance_scale=1e80).to(dev)
        assert m80(torch.tensor([[0, 0]], device=dev)).item() == 0.0

        # 3. float16 +-inf & CPU NaN grad preserved
        lf = torch.tensor([[float("nan"), 0.0], [float("inf"), 0.0]], dtype=torch.float16, device=dev, requires_grad=True)
        rf = torch.tensor([[0.1, 0.2], [0.1, 0.2]], dtype=torch.float16, device=dev, requires_grad=True)
        df = lorentz_distance(lf, rf, 1.0)
        assert torch.isnan(df[0]).item() and df[1].item() == float("inf")
        df[0].backward()
        assert torch.isnan(lf.grad[0]).all().item()

        # 4. bfloat16 evaluate_model & float16 small-ds init
        m_bf = create_embedding(6, 3, geometry="euclidean", dtype=torch.bfloat16).to(dev)
        mr, mp = evaluate_model(m_bf, ds)
        assert math.isfinite(mr) and 0.0 <= mp <= 1.0
        m_f16 = create_embedding(6, 4, geometry="euclidean", euclidean_distance_scale=1e-8, dtype=torch.float16).to(dev)
        assert torch.isfinite(m_f16.weight).all()

        # 5. MPS/CPU near-boundary _check_points & zero-width
        _check_points(torch.zeros((3, 0), device=dev), 1.0, geometry="hyperbolic")
        c1 = 3.511191734215142e-20
        x1 = float(np.nextafter(np.float32(1.0 / math.sqrt(c1)), np.float32(np.inf)))
        with pytest.raises(ValueError):
            _check_points(torch.tensor([[x1, 0.0]], device=dev, dtype=torch.float32), c1, geometry="hyperbolic")
        c2 = 1e-38
        x2 = float(np.nextafter(np.float32(1.0 / math.sqrt(c2)), np.float32(0.0)))
        _check_points(torch.tensor([[x2, 0.0]], device=dev, dtype=torch.float32), c2, geometry="hyperbolic")

        # 6. _div_row_safe exactness & ManifoldAdam dtype curvature check
        assert torch.allclose(_div_row_safe(torch.tensor([[1e35, -1e35]], device=dev), 1e40, 1e5), torch.tensor([[1e-5, -1e-5]], device=dev), rtol=1e-4)
        assert torch.allclose(_div_row_safe(torch.tensor([[1e-35]], device=dev), 1e-100, 1e37), torch.tensor([[1e37]], device=dev), rtol=1e-4)
        with pytest.raises(ValueError):
            ManifoldAdam(torch.nn.Parameter(torch.zeros(2, 2, device=dev)), geometry="hyperbolic", curvature=1e100)

        # 7. candidate_loss / poincare_embeddings_loss +-inf
        assert candidate_loss(torch.tensor([[float("inf"), 1.0]], device=dev)).item() == float("inf")
        assert candidate_loss(torch.tensor([[float("-inf"), 1.0]], device=dev)).item() == 0.0
        assert poincare_embeddings_loss(torch.tensor([[float("-inf"), 1.0]], device=dev), torch.tensor([[True, False]], device=dev)).item() == 0.0

        # 8. product pairwise_distance & to_linear_features extreme bw
        spec_h = ([(0, 2)], ["euclidean"], [0.0], [1e80])
        pts_h = torch.tensor([[0.0, 0.0], [1e-35, 0.0]], dtype=torch.float32, device=dev)
        dm_h = pairwise_distance(pts_h, pts_h, geometry="product", block_spec=spec_h)
        assert torch.isfinite(dm_h).all() and math.isclose(dm_h[0, 1].item(), 1e5, rel_tol=1e-4)
        lf_h = to_linear_features(pts_h, "product", metadata={"block_slices": [(0, 2)], "block_geoms": ["euclidean"], "block_curvatures": [0.0], "block_weights": [1e80]})
        assert torch.isfinite(lf_h).all() and math.isclose(lf_h[1, 0].item(), 1e5, rel_tol=1e-4)

        # 9. _ScaledL2Norm bad grad & zero-width primitives
        xn = torch.tensor([[float("nan"), 1.0], [float("inf"), 1.0]], device=dev, requires_grad=True)
        _ScaledL2Norm.apply(xn).sum().backward()
        assert torch.isnan(xn.grad[0]).all().item() and xn.grad[1, 0].item() == 1.0 and xn.grad[1, 1].item() == 0.0
        z0 = torch.zeros((3, 0), device=dev)
        assert poincare_project(z0, 1.0).shape == (3, 0)
        assert poincare_mobius_add(z0, z0, 1.0).shape == (3, 0)
        assert poincare_expmap0(z0, 1.0).shape == (3, 0)
        assert poincare_expmap(z0, z0, 1.0).shape == (3, 0)
        assert lorentz_distance(z0, z0, 1.0).shape == (3,)
        assert lorentz_to_poincare(z0, 1.0).shape == (3, 0)
        assert poincare_to_lorentz(z0, 1.0).shape == (3, 0)
        assert poincare_logmap0(z0, 1.0).shape == (3, 0)
        assert lorentz_logmap0(z0, 1.0).shape == (3, 0)
        assert cone_energy(z0, z0, 1.0).shape == (3,)
        assert lorentz_cone_energy(z0, z0, 1.0).shape == (3,)

    # 10. _product_global_scale float64 overflow/underflow immunity & ManifoldAdam log_euc_s & chunked _pairwise_l2
    assert math.isclose(_product_global_scale(([(0, 2)], ["lorentz"], [1e-200], [1e200]), comp_dtype=torch.float64), 1e-200, rel_tol=1e-12)
    p64 = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    o64 = ManifoldAdam(p64, lr=1e-2, geometry="product", prod_spec=(((0, 2),), ("euclidean",), (0.0,), (1e-250,)), euc_block_scale=1e-200)
    p64.grad = torch.tensor([[1.0, -1.0], [0.0, 0.0]], dtype=torch.float64)
    o64.step()
    assert torch.isfinite(p64.data).all()
    with torch.no_grad():
        a_dup = torch.ones((512, 32), dtype=torch.float32)
        assert float(_pairwise_l2(a_dup, a_dup).abs().max().item()) == 0.0


def test_audit6_wave10_io_fifo_sql_classical_hierarchy_and_landmarks(tmp_path):
    """Wave 10 regression: 5 FIFO read guards, DECIMAL SQL format/pyformat, asymmetric product landmarks, flat-limit jitter, classical NEP-50, timedelta64 units."""
    import os
    import re
    import sys
    import types
    import duckdb
    import numpy as np
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context import classical, eval as ceval, hierarchy, landmarks, panel, refit, taxonomy
    from context.train import build_graph

    # 1. All 5 FIFO read guards reject immediately with ValueError
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.csv"
        os.mkfifo(fifo)
        valid_csv = tmp_path / "valid.csv"
        valid_csv.write_text("parent,child\n0,1\n")
        for kw in ({"edges": fifo}, {"edges": valid_csv, "nodes": fifo}, {"edges": valid_csv, "seeds": fifo}):
            with pytest.raises(ValueError):
                hierarchy.table_taxonomy(**kw)
        with pytest.raises(ValueError):
            taxonomy.omop_taxonomy(fifo, valid_csv, None, 1, "all", vocabulary_id="SNOMED")
        with pytest.raises(ValueError):
            build_graph(Args(concept_id_file=str(fifo), relationship_file_path=str(valid_csv), concept_map=str(valid_csv), taxonomy_scope="seeds"))
        sel_d = tmp_path / "sel_fifo"
        sel_d.mkdir()
        os.mkfifo(sel_d / "training.json")
        with pytest.raises(ValueError):
            refit.refit_selected(sel_d, Args(output_directory=str(tmp_path / "out"), experiment_id="e", geometry="euclidean"))
        g_p = tmp_path / "g.pkl"
        Graph.from_edge_table(valid_csv, id_type="integer", name="full").save(g_p)
        tpl = tmp_path / "tpl.json"
        tpl.write_text(json.dumps({
            "schema": "context-representation-panel/1",
            "shared": {"graph_id": "full", "embedding_dim": 4, "device": "cpu"},
            "arms": [{"name": "a", "settings": {"training_method": "random", "geometry": "euclidean"}}],
        }))
        out_f = tmp_path / "panel_fifo"
        out_f.mkdir()
        os.mkfifo(out_f / "panel.identity")
        with pytest.raises(ValueError):
            panel.prepare(template=tpl, graph=g_p, output=out_f)

    # 2. sql_omop_taxonomy DECIMAL on format & pyformat drivers
    dcon = duckdb.connect(":memory:")
    dcon.execute("CREATE TABLE concept (concept_id DECIMAL(18, 6), vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
    dcon.execute("CREATE TABLE concept_relationship (concept_id_1 DECIMAL(18, 6), concept_id_2 DECIMAL(18, 6), relationship_id VARCHAR, invalid_reason VARCHAR)")
    dcon.execute("INSERT INTO concept VALUES (1.0, 'SNOMED', 'S', NULL), (2.0, 'SNOMED', 'S', NULL)")
    dcon.execute("INSERT INTO concept_relationship VALUES (2.0, 1.0, 'Is a', NULL)")
    for style in ("format", "pyformat"):
        mod = types.ModuleType(f"_test_w10_{style}")
        mod.paramstyle = style
        sys.modules[mod.__name__] = mod
        class _Cur:
            def execute(self, sql, params=()):
                if params:
                    if isinstance(params, dict):
                        _ = sql % {k: "'x'" for k in params}
                        qp = []
                        qsql = re.sub(r"%\(([^)]+)\)s", lambda m: (qp.append(params[m.group(1)]), "?")[1], sql).replace("%%", "%")
                        self._r = dcon.execute(qsql, qp)
                    else:
                        _ = sql % tuple("'x'" for _ in params)
                        self._r = dcon.execute(sql.replace("%s", "?").replace("%%", "%"), list(params))
                else:
                    self._r = dcon.execute(sql)
            def fetchall(self): return self._r.fetchall()
            def fetchmany(self, n=65536): return self._r.fetchmany(n)
            def close(self): pass
        Conn = type(f"C_{style}", (), {"__module__": mod.__name__, "cursor": lambda self: _Cur()})
        _, ids_s, _ = taxonomy.sql_omop_taxonomy(Conn(), root=1, scope="subtree")
        assert list(ids_s) == [1, 2]

    # 3. Landmarks asymmetric product weights + flat-limit explicit edge_length jitter
    g15 = rx.PyDiGraph()
    g15.add_nodes_from(range(15))
    for i in range(1, 15):
        g15.add_edge((i - 1) // 2, i, "r")
    ds15 = GraphEdges(g15, directed=True)
    b15 = landmarks.landmark_distances(ds15, root=0, count=8, seed=1)
    m_asym, _ = landmarks.fit_coordinates(
        b15, Args(geometry="product", geometry_param=["block_geometries=euclidean,poincare", "block_dims=2,2", "block_curvatures=0.0,1.0", "block_weights=1e34,1e-34"],
                  embedding_dim=4, training_method="landmark", param=["refine_epochs=2"], batch_size=16, negative_samples=4, device="cpu"),
        root=0, dataset=ds15,
    )
    assert torch.isfinite(m_asym.coordinates()).all()
    m_cl, _ = landmarks.fit_coordinates(b15, Args(training_method="landmark", geometry="poincare", curvature=1e-16, embedding_dim=4, landmark_edge_length=0.5, device="cpu"), 0, dataset=ds15)
    m_rf, _ = landmarks.fit_coordinates(b15, Args(training_method="landmark", geometry="poincare", curvature=1e-16, embedding_dim=4, landmark_edge_length=0.5, param=["refine_epochs=1", "refine_lr=1e-9"], device="cpu"), 0, dataset=ds15)
    assert ceval.evaluate_model(m_rf, ds15)[1] >= ceval.evaluate_model(m_cl, ds15)[1] - 0.05

    # 4. Classical post-scaling overflow / NEP-50 rejection & hierarchy incompatible timedelta64 units
    with pytest.raises(ValueError):
        classical.fit_classical(ds15, Args(geometry="euclidean", training_method="order", embedding_dim=4, euclidean_distance_scale=1e-100), root=0, stage=tmp_path)
    v_td = np.array([1, 2], dtype="timedelta64[ms]")
    df_td, ids_td, _ = hierarchy.select_taxonomy(v_td, np.array([1], dtype="timedelta64[M]"), np.array([2], dtype="timedelta64[M]"), None, v_td[0], "all")
    assert len(ids_td) == 2 and len(df_td) == 0


def test_audit6_wave10_walks_recovery_autoencoder_panel_and_validators(tmp_path):
    """Wave 10 regression: walks corpus_count/Cython UB, panel int --root & anti-poisoning, recovery step/stride/sparse/records, autoencoder guards, OverflowError, save_single_model, threads."""
    import importlib.util
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context import autoencoder, panel, recovery, walks
    from context.model import create_embedding
    from context.train import _validate, save_single_model

    # 1. Panel int-graph --root coercion & anti-poisoning
    ep = tmp_path / "edges.csv"
    ep.write_text("parent,child\n" + "\n".join(f"{(i - 1) // 2},{i}" for i in range(1, 10)) + "\n")
    gp = tmp_path / "g.pkl"
    Graph.from_edge_table(ep, id_type="integer", name="ancestral").save(gp)
    tpl = tmp_path / "tpl.json"
    tpl.write_text(json.dumps({
        "schema": "context-representation-panel/1",
        "shared": {"graph_id": "ancestral", "embedding_dim": 4, "device": "cpu", "write_tsv": False},
        "arms": [{"name": "r1", "settings": {"training_method": "random", "geometry": "euclidean"}}],
    }))
    assert len(panel.prepare(template=tpl, graph=gp, root="0", output=tmp_path / "ok_panel")["representations"]) == 1

    bad_rel = tmp_path / "bad_rel.tsv"
    bad_rel.write_text("col_x\tcol_y\n0\t1\n")
    retry_out = tmp_path / "retry_panel"
    with pytest.raises(ValueError):
        panel.prepare(template=tpl, graph=gp, root="0", extra_relationships=bad_rel, output=retry_out)
    assert not (retry_out / "panel.identity").exists()
    good_rel = tmp_path / "good_rel.tsv"
    good_rel.write_text("source\trelation\ttarget\n0\tassoc\t1\n")
    assert len(panel.prepare(template=tpl, graph=gp, root="0", extra_relationships=good_rel, output=retry_out)["representations"]) == 1

    # 2. Recovery optimizer validation: int64 Adam step, stride-0 expanded view, sparse tensor
    p = torch.nn.Parameter(torch.zeros(4, 3))
    opt = torch.optim.Adam([p], lr=1e-2, foreach=True)
    opt.state[p] = {"step": torch.tensor(1, dtype=torch.int64), "exp_avg": torch.zeros(4, 3), "exp_avg_sq": torch.zeros(4, 3)}
    with pytest.raises(ValueError):
        recovery._validate_loaded_optimizer(opt, has_rad=False, label="test")
    opt.state[p]["step"] = torch.tensor(1.0, dtype=torch.float32)
    opt.state[p]["exp_avg"] = torch.zeros(1).expand(4, 3)
    with pytest.raises(ValueError):
        recovery._validate_loaded_optimizer(opt, has_rad=False, label="test")
    opt.state[p]["exp_avg"] = torch.sparse_coo_tensor(torch.zeros((2, 1), dtype=torch.long), torch.ones(1), (4, 3))
    with pytest.raises(ValueError):
        recovery._validate_loaded_optimizer(opt, has_rad=False, label="test")

    # 3. Autoencoder directory progress.pt / identity guards
    g6 = rx.PyDiGraph()
    g6.add_nodes_from(range(6))
    for i in range(1, 6):
        g6.add_edge((i - 1) // 2, i, "r")
    ds6 = GraphEdges(g6, directed=True)
    ae_stage = tmp_path / "ae_stage"
    ae_stage.mkdir()
    (ae_stage / "progress.pt").mkdir()
    with pytest.raises(ValueError):
        autoencoder.autoencoder_coordinates(ds6, Args(geometry="euclidean", training_method="autoencoder", embedding_dim=4), ae_stage)
    (ae_stage / "progress.pt").rmdir()
    (ae_stage / "identity").mkdir()
    with pytest.raises(ValueError):
        autoencoder.autoencoder_coordinates(ds6, Args(geometry="euclidean", training_method="autoencoder", embedding_dim=4), ae_stage)

    # 4. Walks huge corpus_count & Cython EXP_TABLE NaN magnitude guards
    if importlib.util.find_spec("gensim") is not None:
        from gensim.models import Word2Vec
        w_stage = tmp_path / "w_stage"
        w_stage.mkdir()
        a_w = Args(geometry="euclidean", training_method="deepwalk", embedding_dim=4, param=["epochs=2", "walks_per_node=2", "walk_length=6"], threads=1)
        walks.walk_coordinates(ds6, a_w, w_stage)
        chk = w_stage / "walk.model"
        m_w = Word2Vec.load(str(chk))
        m_w.context_walk_epoch = 1
        m_w.corpus_count = 10**400
        m_w.save(str(chk), separately=[])
        with pytest.raises(ValueError):
            walks.walk_coordinates(ds6, a_w, w_stage)
        m_w.corpus_count = 12
        m_w.wv.vectors[:, 0] = 1e20
        m_w.wv.vectors[:, 1] = -1e20
        m_w.syn1[:, 0] = 1e20
        m_w.syn1[:, 1] = 1e20
        m_w.save(str(chk), separately=[])
        with pytest.raises(ValueError):
            walks.walk_coordinates(ds6, a_w, w_stage)

    # 5. OverflowError -> ValueError, float32 scale bounds, threads upper bound & save_single_model validation
    for bad_a in (
        Args(learning_rate=10**400),
        Args(geometry="euclidean", euclidean_distance_scale=1e40),
        Args(geometry="euclidean", euclidean_distance_scale=1e-40),
        Args(geometry="product", geometry_param=["block_geometries=poincare,euclidean", "block_dims=2,2", "block_curvatures=1.0,0.0", "block_weights=1.0,1e80"], embedding_dim=4),
        Args(threads=2**31),
        Args(method_params='{"temperature": ' + "9" * 400 + "}"),
    ):
        with pytest.raises(ValueError):
            _validate(bad_a)
    m_sv = create_embedding(4, 3, geometry="euclidean")
    for bad_ep, bad_loss, bad_fn in ((0, 1.0, "m.pt"), (True, 1.0, "m.pt"), (1, float("nan"), "m.pt"), (1, 10**400, "m.pt"), (1, 1.0, "../x.pt")):
        with pytest.raises(ValueError):
            save_single_model(m_sv, Args(model_file=bad_fn), tmp_path, bad_ep, bad_loss, [1.0])


def test_audit6_wave10_mps_uniform_scale_invariance_product_and_export(tmp_path):
    """Wave 10 regression: MPSGraph uniform_ cache immunity, Euclidean disk effective_rank & exact_collision_frac invariance, s=1e34 scale invariance, direct product curved block_weights."""
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context.eval import evaluate_model, to_linear_features
    from context.export import load_embedding
    from context.model import ProductManifoldEmbedding, create_embedding

    ep = tmp_path / "edges31.csv"
    rows = [(f"{(i - 1) // 2}", f"{i}") for i in range(1, 31)] + [("1", "5"), ("2", "6")]
    ep.write_text("parent,child\n" + "\n".join(f"{u},{v}" for u, v in rows) + "\n")
    gp = tmp_path / "g31.pkl"
    Graph.from_edge_table(ep, id_type="integer", name="full").save(gp)
    g31 = rx.PyDiGraph()
    g31.add_nodes_from(range(31))
    for u, v in rows:
        g31.add_edge(int(u), int(v), "r")
    ds31_u = GraphEdges(g31, directed=False)

    # 1. MPSGraph uniform_ 6-decimal cache collision immunity
    if torch.backends.mps.is_available():
        torch.empty(31, 3, device="mps").uniform_(-1e-9, 1e-9)
        mp_t = ProductManifoldEmbedding(31, 6, block_slices=[(0, 3), (3, 6)], block_geoms=["hyperbolic", "hyperbolic"], block_curvatures=[1e10, 1e16], block_weights=[1.0, 1.0]).to("mps")
        mp_t.reset_parameters()
        assert (mp_t.weight[:, 3:6].norm(dim=-1) * math.sqrt(1e16)).max().item() < 0.05

    # 2. Euclidean disk effective_rank & exact_collision_frac invariance across s in {1.0, 1e12}
    eranks = {}
    for s_val in (1.0, 1e12):
        a = Args(graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id=f"dk_{int(math.log10(s_val))}",
                 geometry="euclidean", euclidean_distance_scale=s_val, training_method="disks",
                 embedding_dim=6, epochs=4, learning_rate=0.02, batch_size=32, negative_samples=4,
                 device="cpu", write_tsv=False, root_node_label=0)
        train(a)
        art = load_embedding(output_folder(a, "euclidean") / "embedding.pt")
        eranks[s_val] = art["metadata"]["effective_rank"]
        assert art["metadata"]["exact_collision_frac"] < 0.5
        assert to_linear_features(art).shape == (31, 6)
    assert abs(eranks[1e12] - eranks[1.0]) < 0.1

    # 3. Direct contrastive product curved block_weights invariance (bw=1e12 vs 1.0 vs 1e-12)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    maps_dc = {}
    for tag, bw_v in (("one", 1.0), ("hi", 1e12), ("lo", 1e-12)):
        a = Args(graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id=f"pdc_{tag}",
                 geometry="product", geometry_param=[f"blocks=poincare:3@1.0*{bw_v},euclidean:3*{bw_v}"],
                 training_method="contrastive", param=["pairs=direct"], optimizer="sgd",
                 learning_rate=0.2, epochs=5, burn_in=False, embedding_dim=6, directed=False,
                 batch_size=32, negative_samples=4, device=dev, write_tsv=False, root_node_label=0)
        train(a)
        art = load_embedding(output_folder(a, "product") / "embedding.pt")
        m = create_embedding(31, 6, "product",
                             block_slices=[tuple(x) for x in art["metadata"]["block_slices"]],
                             block_geoms=art["metadata"]["block_geoms"],
                             block_curvatures=art["metadata"]["block_curvatures"],
                             block_weights=art["metadata"]["block_weights"])
        m.coordinates().data.copy_(art["embeddings"])
        maps_dc[tag] = evaluate_model(m, ds31_u)[1]
    assert abs(maps_dc["hi"] - maps_dc["one"]) < 0.05 and abs(maps_dc["lo"] - maps_dc["one"]) < 0.05

    # 4. Scale invariance beyond 1e15 (s=1e30)
    losses_si = {}
    for tag, s_val in (("one", 1.0), ("hi", 1e30)):
        a = Args(graph_file=str(gp), graph_id="full", output_directory=str(tmp_path), experiment_id=f"si_{tag}",
                 geometry="euclidean", euclidean_distance_scale=s_val, training_method="sampled",
                 optimizer="adam", burn_in=False, directed=False, learning_rate=0.02,
                 embedding_dim=6, epochs=3, batch_size=32, negative_samples=4, device=dev,
                 write_tsv=False, root_node_label=0)
        train(a)
        rec = json.loads((output_folder(a, "euclidean") / "training.json").read_text())
        losses_si[tag] = rec["training_loss"][-1]
    assert abs(losses_si["hi"] - losses_si["one"]) < 0.05


def test_audit6_wave11_math_check_points_optim_isolation_and_retrieval():
    """Wave 11 regression: _ScaledL2Norm inf*0=0, _check_points exact CPU/MPS/f64 parity, _scaled_euc_dist scale<1 & MPS FTZ, ManifoldAdam Lorentz, RowWiseSGD f16, poincare_expmap FTZ, (B,0) autograd, hyperbolic isolation, collision_rate (N,0), retrieval tiny bw."""
    import numpy as np
    from context import eval as ceval, model as cmodel, optim as coptim, retrieval, sota

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    big = torch.finfo(torch.float32).max * 0.75
    t3 = torch.tensor([[0.5337095856666565, 0.22019849717617035]], dtype=torch.float32)
    x_out76 = torch.tensor([[-1.0000000694406173e38]], dtype=torch.float32)
    x_ftz76 = torch.full((1, 4), 1e-38, dtype=torch.float32)

    for dev in devices:
        # 1. _ScaledL2Norm inf * 0 == 0 (no NaN)
        pts = torch.tensor([[0.0, 0.0], [1e-35, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        cmodel.pairwise_distance(pts, pts, geometry="product", block_spec=([(0, 2)], ["euclidean"], [0.0], [1e80])).sum().backward()
        assert not torch.isnan(pts.grad).any().item() and pts.grad[0, 1].item() == 0.0

        # 2. _check_points exact CPU/MPS parity
        ceval._check_points(t3.to(dev), 3.0, geometry="hyperbolic")
        for bad_t, bad_c in ((x_out76, 1e-76), (x_ftz76, 1e76)):
            with pytest.raises(ValueError):
                ceval._check_points(bad_t.to(dev), bad_c, geometry="hyperbolic")

        # 3. _scaled_euc_dist / _scaled_euc_norm / pairwise_distance scale in [lo_thr, 1) & MPS FTZ diff
        a = torch.tensor([[big, 0.0]], device=dev)
        b = torch.tensor([[-big, 0.0]], device=dev)
        assert math.isclose(cmodel._scaled_euc_dist(a, b, 0.1).item(), 2 * big * 0.1, rel_tol=1e-4)
        assert math.isclose(sota._scaled_euc_norm(torch.tensor([[big, big]], device=dev), 0.1).item(), math.sqrt(2) * big * 0.1, rel_tol=1e-4)
        assert math.isclose(cmodel.pairwise_distance(a, b, geometry="product", block_spec=([(0, 2)], ["euclidean"], [0.0], [1e-20])).item(), 2 * big * 1e-10, rel_tol=1e-4)
        d_ftz = cmodel._scaled_euc_dist(torch.tensor([[1e-32, 0.0]], device=dev), torch.tensor([[1.000001e-32, 0.0]], device=dev), 1e20).item()
        assert d_ftz > 0.0 and math.isfinite(d_ftz)

        # 4. ManifoldAdam Lorentz overflow & RowWiseSGD f16 overflow
        for val_i, lr_i, c_i in ((1e14, 1e35, 1e-30), (1e25, 0.01, 1e30)):
            p_l = torch.nn.Parameter(torch.full((2, 4), val_i, dtype=torch.float32, device=dev))
            o_l = coptim.ManifoldAdam(p_l, lr=lr_i, geometry="lorentz", curvature=c_i, max_lorentz_scaled=None)
            p_l.grad = torch.ones_like(p_l)
            o_l.step()
            assert torch.isfinite(p_l.data).all().item()
        m_f16 = cmodel.create_embedding(4, 4, geometry="hyperbolic", curvature=1.0, has_radius_column=True, dtype=torch.float16).to(dev)
        o_r = coptim.RowWiseSGD(m_f16, lr=100.0, curvature_damp=True)
        m_f16.coordinates().grad = torch.full_like(m_f16.coordinates(), 1000.0)
        o_r.step()
        assert torch.isfinite(m_f16.coordinates()).all().item()

        # 5. poincare_expmap small-c & tiny step_scale FTZ, (B, 0) autograd, hyperbolic isolation
        x0 = torch.zeros((1, 2), device=dev)
        assert math.isclose(cmodel.poincare_expmap(x0, torch.tensor([[1e-30, 0.0]], device=dev), 1e-20)[0, 0].item(), 1e-30, rel_tol=1e-4)
        assert math.isclose(cmodel.poincare_expmap(x0, torch.tensor([[1e27, 0.0]], device=dev), 1.0, step_scale=1e-40)[0, 0].item(), 1e-13, rel_tol=1e-4)
        a0, b0 = torch.empty((2, 0), device=dev, requires_grad=True), torch.empty((2, 0), device=dev, requires_grad=True)
        cmodel.lorentz_distance(a0, b0, 1.0).sum().backward()
        sota.cone_energy(a0, b0, 1.0).sum().backward()
        sota.lorentz_cone_energy(a0, b0, 1.0).sum().backward()
        cmodel.pairwise_distance(a0, b0, geometry="euclidean").sum().backward()
        xh = torch.tensor([[float("nan"), 0.1], [0.2, -0.1]], device=dev, requires_grad=True)
        cmodel.pairwise_distance(xh, torch.full((2, 2), 0.1, device=dev), curvature=1.0, geometry="hyperbolic")[1].sum().backward()
        assert (xh.grad[0] == 0).all().item() and torch.isfinite(xh.grad).all().item()

    # 6. CPU f64 c=1e-300 boundary, collision_rate (N,0), retrieval tiny bw, extreme f64 w_eff
    v300 = 1e150
    for _ in range(10):
        v300 = math.nextafter(v300, 0.0)
    ceval._check_points(torch.tensor([[v300, 0.0]], dtype=torch.float64), 1e-300, geometry="hyperbolic")
    assert ceval.collision_rate(torch.empty((5, 0))) == 1.0 and ceval.collision_rate(torch.empty((1, 0))) == 0.0
    pts_r = np.random.default_rng(0).uniform(-1.0, 1.0, size=(6, 2)) * 1.5e308
    res_r = retrieval.rank_neighbors(pts_r, retrieval.edge_index([[0, 1], [1, 2]], 6), np.array([0, 1]), geometry="product", block_spec=([(0, 2)], ["euclidean"], [0.0], [1e-300]))
    assert math.isfinite(res_r["mean_rank"])
    d64 = sota._geom_distance(
        torch.tensor([[0.0, 0.0, 1e300, 0.0]], dtype=torch.float64),
        torch.zeros((1, 4), dtype=torch.float64),
        "product", prod_spec=([(0, 2), (2, 4)], ["hyperbolic", "euclidean"], [1e-300, 0.0], [1e300, 1e-300]), unit_scale=True,
    ).item()
    assert math.isclose(d64, 1e-150, rel_tol=1e-6)


def test_audit6_wave11_hierarchy_plp_sql_landmarks_classical_and_relations(tmp_path):
    """Wave 11 regression: temporal hierarchy mixed-unit/no-forgery/no-truncation/object(NaT), plp Decimal NaN, DECIMAL(18,18) root=0, flat-limit Hydra+, classical/landmark underflow, per-block multiplicity, relations seed."""
    from decimal import Decimal
    import os
    import duckdb
    import numpy as np
    import rustworkx as rx
    from context import classical, eval as ceval, hierarchy, landmarks, plp, recovery, relations, taxonomy
    from context.dataset import GraphEdges

    # 1. Hierarchy temporal mixed-unit edges, int rejection, truncation immunity, object(NaT)
    vd = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]")
    assert len(hierarchy.select_taxonomy(vd, np.array(["2020-01-01"], dtype="datetime64[ms]"), np.array(["2020-01-02"], dtype="datetime64[ms]"), None, None, "all")[0]) == 1
    assert len(hierarchy.select_taxonomy(np.array([0, 1], dtype="datetime64[ns]"), np.array([0]), np.array([1]), None, None, "all")[0]) == 0
    for fn in (
        lambda: hierarchy.select_taxonomy(vd, vd[:1], vd[1:], [np.datetime64("2020-01-02T12:34:56", "s")], None, "seeds"),
        lambda: hierarchy.select_taxonomy(vd, vd[:1], vd[1:], [18262], None, "seeds"),
        lambda: hierarchy.select_taxonomy(np.array([1000, 2000], dtype="timedelta64[ms]"), np.array([1000], dtype="timedelta64[ms]"), np.array([2000], dtype="timedelta64[ms]"), None, 1000, "subtree"),
        lambda: hierarchy.select_taxonomy(np.array([np.datetime64("2020-01-01"), np.datetime64("NaT")], dtype=object), [], [], None, None, "all"),
    ):
        with pytest.raises(ValueError):
            fn()

    # 2. plp Decimal NaN / >Decimal128, recovery publish_file FIFO, DECIMAL(18,18) root=0, relations bool seed
    for bad_t in ({"conceptId": [Decimal("100"), Decimal("NaN")], "analysisId": [1, 1]}, {"conceptId": [100, Decimal("1e50")], "analysisId": [1, 1]}):
        with pytest.raises(ValueError):
            plp.extract_plp_concepts(bad_t, analysis_ids=[1])
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pub.fifo"
        os.mkfifo(fifo)
        with pytest.raises(ValueError):
            recovery.publish_file(fifo, tmp_path / "dst")
    dcon = duckdb.connect(":memory:")
    dcon.execute("CREATE TABLE concept (concept_id DECIMAL(18,18), vocabulary_id VARCHAR, standard_concept VARCHAR, invalid_reason VARCHAR)")
    dcon.execute("CREATE TABLE concept_relationship (concept_id_1 DECIMAL(18,18), concept_id_2 DECIMAL(18,18), relationship_id VARCHAR, invalid_reason VARCHAR)")
    dcon.execute("INSERT INTO concept VALUES (0, 'SNOMED', 'S', '')")
    assert taxonomy.sql_omop_taxonomy(dcon, root=0, scope="subtree", vocabulary_id=None)[1].tolist() == [0]
    rel_f = tmp_path / "r.tsv"
    rel_f.write_text("source\trelation\ttarget\n0\tr\t1\n")
    with pytest.raises(ValueError):
        relations.load_extra_relationships(rel_f, [0, 1], seed=True)

    # 3. Flat-limit Hydra+ refinement + classical/landmark underflow-to-zero rejection
    g25 = rx.PyDiGraph()
    g25.add_nodes_from(range(25))
    for i in range(1, 25):
        g25.add_edge((i - 1) // 2, i, "r")
    ds25 = GraphEdges(g25, directed=True)
    b25 = landmarks.landmark_distances(ds25, root=0, count=10, seed=1)
    for g_name in ("hyperbolic", "lorentz"):
        m_rf, _ = landmarks.fit_coordinates(b25, Args(training_method="landmark", geometry=g_name, curvature=1e-16, embedding_dim=6, landmark_edge_length=0.5, param=["refine_epochs=2", "refine_lr=0.05"], device="cpu"), 0, dataset=ds25)
        assert float(m_rf.coordinates().norm(dim=-1).max().item()) < 100.0 and ceval.evaluate_model(m_rf, ds25)[1] > 0.85
    with pytest.raises(ValueError):
        classical.fit_classical(ds25, Args(geometry="euclidean", training_method="order", embedding_dim=4, euclidean_distance_scale=1e50), root=0, stage=tmp_path)
    with pytest.raises(ValueError):
        landmarks.fit_coordinates(b25, Args(geometry="euclidean", training_method="landmark", embedding_dim=4, euclidean_distance_scale=1e50), root=0)


def test_audit6_wave11_walks_batch_words_recovery_symlinks_save_model_panel_and_overflow(tmp_path):
    """Wave 11 regression: walks batch_words>10000 SIGBUS guard, eval_models symlink escape, save_model nan stray, panel taxonomy.pkl & root norm, stopper/selection/export/Args 10**400."""
    import importlib.util
    import rustworkx as rx
    from context import export, model as cmodel, panel, selection, stopper, train as ctrain, walks
    from context.dataset import GraphEdges

    g12 = rx.PyDiGraph()
    g12.add_nodes_from(range(12))
    for i in range(1, 12):
        g12.add_edge((i - 1) // 2, i, "r")
    ds12 = GraphEdges(g12, directed=True)

    # 1. walks batch_words > 10000 rejected cleanly
    if importlib.util.find_spec("gensim") is not None:
        from gensim.models import Word2Vec
        w_st = tmp_path / "wst"
        w_st.mkdir()
        a_w = Args(geometry="euclidean", training_method="deepwalk", embedding_dim=4, param=["epochs=2", "walks_per_node=2", "walk_length=6"], threads=1)
        walks.walk_coordinates(ds12, a_w, w_st)
        mw = Word2Vec.load(str(w_st / "walk.model"))
        mw.context_walk_epoch = 1
        mw.batch_words = 20004
        mw.save(str(w_st / "walk.model"), separately=[])
        with pytest.raises(ValueError):
            walks.walk_coordinates(ds12, a_w, w_st)

    # 2. save_model(kept=None) ignores nan / -inf / dir stray entries
    exp = tmp_path / "exp"
    (exp / "models").mkdir(parents=True)
    (exp / "models" / "epoch_1-loss_nan-embedding-model.pt").write_text("x")
    (exp / "models" / "epoch_1-loss_-inf-embedding-model.pt").write_text("x")
    (exp / "models" / "epoch_1-loss_9.000000-embedding-model.pt").mkdir()
    m_sm = cmodel.create_embedding(4, 3, geometry="euclidean")
    ctrain.save_model(m_sm, Args(save_top=1), exp, 2, 0.5, [1.0, 0.5], kept=None, prune=True)
    assert (exp / "models" / "epoch_2-loss_0.500000-embedding-model.pt").is_file()

    # 3. panel stale taxonomy.pkl cleanup & CLI/Python root normalization
    e1 = tmp_path / "e1.csv"
    e1.write_text("parent,child\n0,1\n0,2\n")
    e2 = tmp_path / "e2.csv"
    e2.write_text("parent,child\n0,1\n1,2\n")
    bad_rel = tmp_path / "bad.tsv"
    bad_rel.write_text("x\ty\n0\t1\n")
    tpl_bad = tmp_path / "tpl_bad.json"
    tpl_bad.write_text(json.dumps({"schema": "context-representation-panel/1", "shared": {"embedding_dim": 4, "device": "cpu", "write_tsv": False}, "arms": [{"name": "a", "settings": {"training_method": "random", "geometry": "euclidean", "extra_relationships": str(bad_rel)}}]}))
    tpl_ok = tmp_path / "tpl_ok.json"
    tpl_ok.write_text(json.dumps({"schema": "context-representation-panel/1", "shared": {"embedding_dim": 4, "device": "cpu", "write_tsv": False}, "arms": [{"name": "a", "settings": {"training_method": "random", "geometry": "euclidean"}}]}))
    out_p = tmp_path / "p_out"
    with pytest.raises(ValueError):
        panel.prepare(template=tpl_bad, edges=e1, id_type="integer", output=out_p)
    assert not (out_p / "taxonomy.pkl").exists()
    panel.prepare(template=tpl_ok, edges=e2, id_type="integer", root="0", output=out_p)
    panel.prepare(template=tpl_ok, edges=e2, id_type="integer", root=0, output=out_p)

    # 4. Huge int 10**400 rejected across Args, EarlyStopper, split_edges, save_checkpoint
    with pytest.raises(ValueError):
        stopper.EarlyStopper(2).update(10**400)
    with pytest.raises(ValueError):
        selection.split_edges(ds12, Args(validation_fraction=10**400))
    with pytest.raises(ValueError):
        export.save_checkpoint(tmp_path / "c.pt", m_sm, Args(), 1, [10**400])
    for bad_a in (Args(batch_size=10**400), Args(eval_queries=10**400), Args(save_top=10**400)):
        with pytest.raises(ValueError):
            ctrain._validate(bad_a)


def test_audit6_wave11_direct_product_forward_norm_dual_context_and_cones_c16(tmp_path):
    """Wave 11 regression: direct product weight_scale inside forward(), product _validate ratio/sqrt(bw/bc) & ds<=1e30 bounds, dual_context _unit_feat & cones c=1e16."""
    import rustworkx as rx
    from context.dataset import GraphEdges
    from context.eval import evaluate_model
    from context.export import load_embedding
    from context.model import create_embedding
    from context.train import _validate

    ep = tmp_path / "e25.csv"
    rows = [(f"{(i - 1) // 2}", f"{i}") for i in range(1, 25)] + [("1", "5"), ("2", "6")]
    ep.write_text("parent,child\n" + "\n".join(f"{u},{v}" for u, v in rows) + "\n")
    gp = tmp_path / "g25.pkl"
    Graph.from_edge_table(ep, id_type="integer", name="full").save(gp)
    g25 = rx.PyDiGraph()
    g25.add_nodes_from(range(25))
    for u, v in rows:
        g25.add_edge(int(u), int(v), "r")
    ds25_u = GraphEdges(g25, directed=False)

    # 1. Direct contrastive equal tiny weights (poincare@1e12*1e-40 + lorentz@1e12*1e-40) matches bw=1.0 on CPU/MPS
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    aps = {}
    for tag, bw_v in (("one", 1.0), ("lo", 1e-40)):
        a = Args(graph_file=str(gp), graph_id="full", root_node_label=0, output_directory=str(tmp_path), experiment_id=f"eq_{tag}",
                 training_method="contrastive", geometry="product",
                 geometry_param=[f"blocks=poincare:4@1e12*{bw_v},lorentz:4@1e12*{bw_v}"],
                 embedding_dim=8, epochs=5, batch_size=16, negative_samples=5, optimizer="adam",
                 learning_rate=0.05, directed=False, burn_in=False, device=dev, seed=42, write_tsv=False)
        train(a)
        art = load_embedding(output_folder(a, "product") / "embedding.pt")
        m = create_embedding(25, 8, "product",
                             block_slices=[tuple(x) for x in art["metadata"]["block_slices"]],
                             block_geoms=art["metadata"]["block_geoms"],
                             block_curvatures=art["metadata"]["block_curvatures"],
                             block_weights=art["metadata"]["block_weights"])
        m.coordinates().data.copy_(art["embeddings"])
        aps[tag] = evaluate_model(m, ds25_u)[1]
    assert aps["lo"] > 0.7 and abs(aps["lo"] - aps["one"]) < 0.05

    # 2. _validate rejects out-of-range ratios, sqrt(bw/bc), and ds > 1e30
    for bad_a in (
        Args(geometry="product", geometry_param=["blocks=poincare:4@1.0*1e-40,euclidean:4*1e40"], embedding_dim=8),
        Args(geometry="product", geometry_param=["blocks=poincare:3@1e-16*1e60,lorentz:3@1e-16*1e60"], embedding_dim=6),
        Args(geometry="euclidean", euclidean_distance_scale=1e34),
    ):
        with pytest.raises(ValueError):
            _validate(bad_a)

    # 3. dual_context asymmetric product weights stay bounded (no 1e-30 _unit_feat explosion)
    a_dc = Args(graph_file=str(gp), graph_id="full", root_node_label=0, output_directory=str(tmp_path), experiment_id="dc_asym",
                training_method="dual_context", geometry="product",
                geometry_param=["blocks=euclidean:3*1e30,euclidean:3*1e-30"],
                embedding_dim=6, epochs=4, learning_rate=0.02, seed=13, device="cpu", write_tsv=False)
    train(a_dc)
    assert json.loads((output_folder(a_dc, "product") / "training.json").read_text())["final_loss"] < 20.0

    # 4. Poincare cones curvature invariance at c=1e16
    u_norms = {}
    for tag, cv in (("c1", 1.0), ("c16", 1e16)):
        a_cn = Args(graph_file=str(gp), graph_id="full", root_node_label=0, output_directory=str(tmp_path), experiment_id=f"cn_{tag}",
                    training_method="cones", geometry="poincare", curvature=cv, param=["init_mode=landmark"],
                    embedding_dim=6, epochs=3, learning_rate=0.02, seed=7, device="cpu", write_tsv=False)
        train(a_cn)
        art_cn = load_embedding(output_folder(a_cn, "hyperbolic") / "embedding.pt")
        u_norms[tag] = float((art_cn["embeddings"].norm(dim=-1) * math.sqrt(cv)).max().item())
    assert abs(u_norms["c16"] - u_norms["c1"]) < 1e-4


def test_audit6_wave12_math_geometry_optim_retrieval_and_mps():
    import numpy as np
    from context.args import Args
    from context import eval as ceval, loss as closs, model as cm, optim as co, retrieval, sota

    devs = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    for dev in devs:
        # 1. Unselected finite huge/out-of-ball rows never poison clean shared/broadcast grads
        m = cm.create_embedding(4, 2, geometry="hyperbolic", curvature=1.0).to(dev)
        with torch.no_grad():
            m.coordinates().copy_(torch.tensor([[0.2, 0.1], [0.1, -0.1], [2e38, 0.0], [-0.1, 0.2]], device=dev))
        d = m(torch.tensor([[0, 1], [0, 2], [0, 3]], device=dev))
        (d[0] + d[2]).backward()
        assert torch.isfinite(m.coordinates().grad[0]).all() and (m.coordinates().grad[2] == 0).all()

        for fn_name, fn in [
            ("mobius_add", lambda a, b: cm.poincare_mobius_add(a, b, 1e38)),
            ("expmap", lambda a, b: cm.poincare_expmap(a, b, 1e38)),
            ("euc_to_tangent", lambda a, b: cm.poincare_euc_to_tangent(a, b, 1e38)),
            ("poincare_dist", lambda a, b: sota._poincare_distance(a, b, 1e38)),
            ("pairwise_hyp", lambda a, b: cm.pairwise_distance(a, b, curvature=1e38, geometry="hyperbolic")),
        ]:
            a = torch.tensor([[1e-20, 0.5e-20]], device=dev, requires_grad=True)
            b = torch.tensor([[0.5e-20, -0.5e-20], [1e30, 0.0], [-0.5e-20, 0.5e-20]], device=dev, requires_grad=True)
            out = fn(a, b)
            if fn_name in ("mobius_add", "expmap", "euc_to_tangent"):
                assert torch.isfinite(out).all()
                (out[0].sum() + out[2].sum()).backward()
            elif fn_name == "pairwise_hyp":
                (out[0, 0] + out[0, 2]).backward()
            else:
                (out[0] + out[2]).backward()
            assert torch.isfinite(a.grad).all() and (b.grad[1] == 0).all()

        for fn in (cm.poincare_to_lorentz, cm.poincare_logmap0):
            x = torch.tensor([[0.2, 0.1], [2e38, 0.0], [-0.1, 0.2]], device=dev, requires_grad=True)
            out = fn(x, 1.0)
            (out[0].sum() + out[2].sum()).backward()
            assert torch.isfinite(x.grad[0]).all() and (x.grad[1] == 0).all()

        # 2. Width-0 MPS uninitialized-memory safety & (0, D) autograd
        if dev == "mps":
            junk = [torch.ones(4, dtype=torch.bool, device="mps") for _ in range(32)]
            del junk
            torch.mps.synchronize()
        dl = cm.lorentz_pairwise_distance(torch.zeros((4, 0), device=dev), torch.zeros((4, 0), device=dev), 1.0)
        assert torch.isfinite(dl).all() and (dl == 0).all()
        lp = sota.box_log_probability(
            torch.zeros((4, 0), device=dev), torch.ones((4, 0), device=dev),
            torch.zeros((4, 0), device=dev), torch.ones((4, 0), device=dev),
        )
        assert torch.isfinite(lp).all() and torch.allclose(lp, torch.full((4,), -1e-7, device=dev))
        l1 = closs.safe_infonce_loss(torch.zeros((4, 1), device=dev, requires_grad=True), 1.0)
        assert torch.isfinite(l1) and abs(float(l1.item())) < 1e-6
        u0 = torch.zeros((0, 4), device=dev, requires_grad=True)
        v3 = torch.zeros((3, 4), device=dev, requires_grad=True)
        cm.lorentz_pairwise_distance(u0, v3, 1.0).sum().backward()
        assert u0.grad is not None and (v3.grad == 0).all()

        # 3. _scaled_euc_dist D>=5 hi_lim sqrt(D), poincare_expmap small-branch & step_scale=0 broadcast
        fmax = torch.finfo(torch.float32).max
        d16 = cm._scaled_euc_dist(torch.full((1, 16), 0.24 * fmax, device=dev), torch.full((1, 16), -0.24 * fmax, device=dev), 0.01)
        assert torch.isfinite(d16).all() and abs(float(d16.item()) - 6.5334e36) / 6.5334e36 < 1e-3

        x_e = torch.tensor([[0.99999, 0.0]], device=dev, requires_grad=True)
        v_e = torch.tensor([[1e35, 0.0]], device=dev, requires_grad=True)
        o_e = cm.poincare_expmap(x_e, v_e, 1.0, step_scale=1e-55)
        assert torch.isfinite(o_e).all()
        o_e.sum().backward()
        assert torch.isfinite(x_e.grad).all() and torch.isfinite(v_e.grad).all()
        assert cm.poincare_expmap(torch.zeros((1, 2), device=dev), torch.zeros((4, 2), device=dev), 1.0, step_scale=0.0).shape == (4, 2)

        # 4. make_optimizer float16/bfloat16, ManifoldAdam near-fmax, _PoincareProjectedAdam (N, 0)
        for dtype in (torch.float16, torch.bfloat16):
            for geom in ("hyperbolic", "euclidean"):
                for opt_name in ("sgd", "adam"):
                    ml = cm.create_embedding(6, 4, geometry=geom, curvature=1.0 if geom == "hyperbolic" else None, root_concept_index=0, dtype=dtype).to(dev)
                    optl = co.make_optimizer(ml, Args(optimizer=opt_name, sgd_updates="dense", batch_size=4, negative_samples=2), 0.05)
                    ml(torch.tensor([[0, 1], [1, 2]], device=dev)).sum().backward()
                    optl.step()
                    assert torch.isfinite(ml.coordinates()).all()
                    if geom == "hyperbolic":
                        ceval._check_points(ml.coordinates(), 1.0, geometry="hyperbolic")

        p_hi = torch.nn.Parameter(torch.full((2, 4), 3.35e38, dtype=torch.float32, device=dev))
        opt_hi = co.ManifoldAdam(p_hi, lr=1e30, geometry="lorentz", curvature=1e-30, max_lorentz_scaled=None)
        p_hi.grad = torch.full_like(p_hi, -1.0)
        opt_hi.step()
        assert torch.isfinite(p_hi.data).all()

        class _EmptyHyp(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros((4, 0), device=dev))
                self.register_buffer("curvature", torch.tensor(1.0, device=dev))
                self.root_concept_index = None
            def coordinates(self):
                return self.weight

        m0 = _EmptyHyp()
        opt0 = co._PoincareProjectedAdam(m0, lr=0.05)
        m0.weight.grad = torch.zeros((4, 0), device=dev)
        opt0.step()

    if torch.backends.mps.is_available():
        # 5. MPS FTZ fixes in pairwise_distance (product), _scaled_euc_norm, and _geom_distance(unit_scale=True)
        d_p1 = cm.pairwise_distance(torch.tensor([[1e-32, 0.0]], device="mps"), torch.tensor([[1.000001e-32, 0.0]], device="mps"),
                                    geometry="product", block_spec=([(0, 2)], ["euclidean"], [0.0], [1e40])).item()
        assert d_p1 > 5e-19
        d_p2 = cm.pairwise_distance(torch.tensor([[1e-28, 0.0]], device="mps"), torch.tensor([[3e-28, 0.0]], device="mps"),
                                    geometry="product", block_spec=([(0, 2)], ["euclidean"], [0.0], [1e-20])).item()
        assert abs(d_p2 - 2e-38) / 2e-38 < 1e-3
        n_m = sota._scaled_euc_norm(torch.tensor([[1e-28, 1e-28]], device="mps"), 1e-10).item()
        assert abs(n_m - math.sqrt(2) * 1e-38) / (math.sqrt(2) * 1e-38) < 1e-3
        for gu in ("hyperbolic", "lorentz"):
            uu = torch.tensor([[1e-35, 0.0]], device="mps", requires_grad=True)
            vv = torch.tensor([[1.0001e-35, 0.0]], device="mps", requires_grad=True)
            dg = sota._geom_distance(uu, vv, gu, curvature=1e38, unit_scale=True)
            dg.sum().backward()
            exp_d = 2e-20 if gu == "hyperbolic" else 1e-20
            assert abs(float(dg.item()) - exp_d) / exp_d < 0.05 and abs(float(uu.grad[0, 0].item())) > 1e18

    # 6. Retrieval product common-weight invariance, _EdgeDistances extreme weight_scale, collision_rate decimals>300, validate_sota_settings f32
    rng_r = np.random.default_rng(7)
    pts_s = rng_r.uniform(-1e-200, 1e-200, size=(10, 4))
    adj_r = retrieval.edge_index(np.array([[i, (i + 1) % 10] for i in range(10)]), 10)
    q_r = np.arange(10)
    m_1 = retrieval.rank_neighbors(pts_s, adj_r, q_r, geometry="product", block_spec=([(0, 2), (2, 4)], ["euclidean", "euclidean"], [0.0, 0.0], [1.0, 1.0]))
    m_2 = retrieval.rank_neighbors(pts_s, adj_r, q_r, geometry="product", block_spec=([(0, 2), (2, 4)], ["euclidean", "euclidean"], [0.0, 0.0], [1e-250, 1e-250]))
    assert math.isclose(m_1["macro_average_precision"], m_2["macro_average_precision"], rel_tol=1e-12)
    pts_h = rng_r.uniform(-0.2, 0.2, size=(10, 4))
    mh1 = retrieval.rank_neighbors(pts_h, adj_r, q_r, geometry="product", block_spec=([(0, 2), (2, 4)], ["hyperbolic", "hyperbolic"], [1e-308, 1e-308], [1.0, 1.0]))
    mh2 = retrieval.rank_neighbors(pts_h, adj_r, q_r, geometry="product", block_spec=([(0, 2), (2, 4)], ["hyperbolic", "hyperbolic"], [1e-308, 1e-308], [1e308, 1e308]))
    assert math.isclose(mh1["mean_rank"], mh2["mean_rank"], rel_tol=1e-12)

    pm64 = cm.create_embedding(4, 4, geometry="product", block_slices=[(0, 2), (2, 4)], block_geoms=["euclidean", "euclidean"], block_curvatures=[0.0, 0.0], block_weights=[1e-250, 1e-250], dtype=torch.float64)
    with torch.no_grad():
        pm64.coordinates().zero_()
        pm64.coordinates()[1, 0] = 1e300
    d_ext = pm64(torch.tensor([[0, 1]]), weight_scale=1e-200)
    assert abs(float(d_ext.item()) - 1e-25) / 1e-25 < 1e-6
    assert ceval.collision_rate(torch.tensor([[1e-302], [2e-302]], dtype=torch.float64), decimals=301) == 1.0
    with pytest.raises(ValueError):
        sota.validate_sota_settings(Args(training_method="cones", geometry="hyperbolic", curvature=1e-50, embedding_dim=4))


def test_audit6_wave12_temporal_plp_sql_export_and_relations(tmp_path):
    from decimal import Decimal
    from fractions import Fraction
    import sqlite3
    import numpy as np
    from context.args import Args
    from context import export as cexport, hierarchy, model as cm, plp, relations, taxonomy

    # 1. Temporal datetime64[ns], year>9999, int64 wraparound immunity, mixed-unit dedup, object edges
    v_ns = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    _, _, s_ns = hierarchy.select_taxonomy(v_ns, v_ns[:2], v_ns[1:], None, v_ns[0], "subtree")
    assert s_ns["nodes"] == 3 and s_ns["edges"] == 2
    _, _, s_ns2 = hierarchy.select_taxonomy(v_ns, v_ns[:2], v_ns[1:], [v_ns[2]], None, "seeds")
    assert s_ns2["covered"] == 1
    v_yr = np.array(["2020-01-01", "10000-01-01"], dtype="datetime64[us]")
    _, _, s_yr = hierarchy.select_taxonomy(v_yr, v_yr[:1], v_yr[1:], None, v_yr[1], "subtree")
    assert s_yr["nodes"] == 1
    v_w1 = np.array(["1900-01-01", "2500-01-01"], dtype="datetime64[D]")
    _, _, s_w1 = hierarchy.select_taxonomy(v_w1, np.array(["1900-01-01T00:00:00"], dtype="datetime64[ns]"), np.array(["1915-06-14T00:25:26.290448384"], dtype="datetime64[ns]"), None, None, "all")
    assert s_w1["edges"] == 0
    v_w2 = np.array(["1600-01-01", "2000-01-01", "2001-01-01", "2500-01-01"], dtype="datetime64[D]")
    _, _, s_w2 = hierarchy.select_taxonomy(v_w2, np.array(["2000-01-01"], dtype="datetime64[ns]"), np.array(["2001-01-01"], dtype="datetime64[ns]"), None, np.datetime64("2000-01-01", "D"), "subtree")
    assert s_w2["edges"] == 1 and s_w2["nodes"] == 2
    v_d = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]")
    _, _, s_dup = hierarchy.select_taxonomy(v_d, v_d[:1], v_d[1:], [np.datetime64("2020-01-01", "D"), np.datetime64("2020-01-01T00:00:00", "s")], None, "seeds")
    assert s_dup["requested"] == 1 and s_dup["covered"] == 1 and s_dup["excluded_unknown_ids"] == 0
    _, _, s_obj = hierarchy.select_taxonomy(v_d, np.array([v_d[0]], dtype=object), np.array([v_d[1]], dtype=object), None, None, "all")
    assert s_obj["edges"] == 1

    # 2. PLP nested/scalar/generator Decimal & 2D object ndarray & huge-int _integer_id
    for bad_plp in [
        {"conceptId": Decimal("NaN"), "analysisId": 1},
        {"conceptId": Decimal("sNaN"), "analysisId": 1},
        {"conceptId": [1], "extra": [{"a": Decimal("NaN")}]},
        {"conceptId": (x for x in [Decimal("NaN")])},
        {"conceptId": [1], "extra": np.array([[1]], dtype=object)},
    ]:
        with pytest.raises(ValueError):
            plp.extract_plp_concepts(bad_plp)
    assert plp.extract_plp_concepts([{"conceptId": Decimal("NaN")}, {"conceptId": [42]}], allow_partial=True) == [42]
    for huge_kw in (dict(analysis_ids=10**400), dict(root_concept_id=10**400), dict(root_concept_id=Fraction(10**400, 1))):
        with pytest.raises(ValueError):
            plp.extract_plp_concepts({"conceptId": [1], "analysisId": [1]}, **huge_kw)

    # 3. Wrapped sqlite3 connection with row_factory & mixed float/int concept_id
    class _ProxyConn:
        def __init__(self, inner):
            self._inner = inner
        def cursor(self):
            return self._inner.cursor()

    raw_sq = sqlite3.connect(":memory:")
    raw_sq.execute("CREATE TABLE concept (concept_id, vocabulary_id, standard_concept, invalid_reason)")
    raw_sq.execute("CREATE TABLE concept_relationship (concept_id_1, concept_id_2, relationship_id, invalid_reason)")
    raw_sq.executemany("INSERT INTO concept VALUES (?, ?, ?, ?)", [(100, "OTHER", "S", None), (200.0, "SNOMED", "S", None), (201, "SNOMED", "S", None)])
    raw_sq.execute("INSERT INTO concept_relationship VALUES (201, 200, 'Is a', NULL)")
    raw_sq.row_factory = sqlite3.Row
    _, _, s_sq = taxonomy.sql_omop_taxonomy(_ProxyConn(raw_sq), root=200)
    raw_sq.close()
    assert s_sq["vocabulary_id"] == "SNOMED" and s_sq["edges"] == 1

    # 4. export.py effective_rank float64 upcast, load_embedding curvature OverflowError, save_checkpoint f32 loss check, load_lexical_tokens bounds
    m_euc = cm.create_embedding(4, 2, geometry="euclidean", euclidean_distance_scale=1e40)
    with torch.no_grad():
        m_euc.coordinates().copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.5], [0.5, -1.0]]))
    cexport.export_embedding(tmp_path, m_euc, [0, 1, 2, 3], ["a", "b", "c", "d"], 1, write_tsv=False)
    assert json.loads((tmp_path / "embedding.json").read_text())["effective_rank"] > 1.8
    with pytest.raises(ValueError):
        cexport.load_embedding(tmp_path / "embedding.pt", curvature=10**400)
    cexport.save_checkpoint(tmp_path / "c.pt", m_euc, Args(), 1, [1e100])
    ckpt_hi = torch.load(tmp_path / "c.pt", map_location="cpu", weights_only=True)
    assert torch.isfinite(ckpt_hi["losses"]).all() and math.isclose(float(ckpt_hi["losses"][0].item()), 1e100, rel_tol=1e-12)
    syn_p = tmp_path / "syn.tsv"
    syn_p.write_text("concept_id\ttext\n1\thello world\n")
    for kw in (dict(max_vocab=2.5), dict(min_count="2"), dict(min_count=True)):
        with pytest.raises(ValueError):
            relations.load_lexical_tokens(syn_p, [1, 2], **kw)


def test_audit6_wave12_landmarks_product_scale_and_sota(tmp_path):
    from context.args import Args
    from context import eval as ceval, export as cexport, landmarks, train as ctrain
    from context.dataset import GraphEmbeddingDataset

    edges = [(i, 2 * i + 1) for i in range(7)] + [(i, 2 * i + 2) for i in range(7)]
    csv_p = tmp_path / "tree15.csv"
    csv_p.write_text("parent,child\n" + "\n".join(f"{u},{v}" for u, v in edges) + "\n")
    g15 = ctrain.build_graph(Args(edges=str(csv_p), id_type="integer"))
    ds15 = GraphEmbeddingDataset(g15.select("ancestral"))
    basis15 = landmarks.landmark_distances(ds15, 0, 15, 1)

    # 1. flat_curved Hydra+ scale invariance (no boundary saturation) & float32 underflow guard
    for gf, cf, ef in (("hyperbolic", 1e8, 1e-10), ("lorentz", 1e16, 1e-14)):
        mdl_fc, _ = landmarks.fit_coordinates(basis15, Args(training_method="landmark", geometry=gf, embedding_dim=4, curvature=cf, landmark_edge_length=ef, param=["refine_epochs=4", "jitter=0.01"], device="cpu", seed=1), 0, dataset=ds15)
        ceval._check_points(mdl_fc.coordinates(), cf, geometry=gf)
        assert ceval.evaluate_model(mdl_fc, ds15)[1] >= 0.70
    with pytest.raises(ValueError):
        landmarks.fit_coordinates(basis15, Args(training_method="landmark", geometry="hyperbolic", curvature=1.0, embedding_dim=4, landmark_edge_length=1e-50, param=["refine_epochs=0"]), 0, dataset=ds15)

    # 2. Product landmark & direct(init_mode=landmark) positive-scalar weight invariance
    ratios, dir_losses = [], []
    for k in (1e-58, 1.0, 1e20):
        blk = f"poincare:2@1.0*{k},euclidean:2*{k}"
        mdl_lm, _ = landmarks.fit_coordinates(basis15, Args(training_method="landmark", geometry="product", geometry_param=[f"blocks={blk}"], embedding_dim=4, landmark_edge_length=1.0, param=["refine_epochs=0"], seed=1), 0, dataset=ds15)
        lin_lm = ceval.to_linear_features(mdl_lm.coordinates().double(), "product", None, cexport.metadata(mdl_lm))
        ratios.append(float(lin_lm[:, :2].norm(dim=-1).mean().item()) / float(lin_lm[:, 2:4].norm(dim=-1).mean().item()))
        a_dir = Args(edges=str(csv_p), id_type="integer", root_node_label=0, output_directory=str(tmp_path / f"d_{k}"), experiment_id="e",
                     training_method="sampled", geometry="product", geometry_param=[f"blocks={blk}"], embedding_dim=4, optimizer="adam",
                     learning_rate=0.05, epochs=2, burn_in=False, param=["init_mode=landmark"], eval_interval=1, write_tsv=False, seed=1)
        dir_losses.append(ctrain.train(a_dir)[-1]["loss"])
    assert max(ratios) / min(ratios) < 1.0001 and max(dir_losses) - min(dir_losses) < 1e-4

    # 3. Product Hydra+ flat_limit stays bounded & reset_parameters invariance
    mdl_pf, _ = landmarks.fit_coordinates(basis15, Args(training_method="landmark", geometry="product", geometry_param=["blocks=poincare:2@1e-16*1.0,euclidean:2*1.0"], embedding_dim=4, landmark_edge_length=1.0, param=["refine_epochs=2"], device="cpu", seed=1), 0, dataset=ds15)
    assert float(mdl_pf.coordinates().abs().max().item()) < 20.0
    l1 = ctrain.train(Args(edges=str(csv_p), id_type="integer", root_node_label=0, output_directory=str(tmp_path / "pe1"), experiment_id="e", training_method="sampled", geometry="product", geometry_param=["blocks=euclidean:2*1.0,euclidean:2*1.0"], embedding_dim=4, optimizer="sgd", learning_rate=0.2, epochs=3, burn_in=False, eval_interval=1, write_tsv=False, seed=1))[-1]["loss"]
    l4 = ctrain.train(Args(edges=str(csv_p), id_type="integer", root_node_label=0, output_directory=str(tmp_path / "pe4"), experiment_id="e", training_method="sampled", geometry="product", geometry_param=["blocks=euclidean:2*4.0,euclidean:2*4.0"], embedding_dim=4, optimizer="sgd", learning_rate=0.2, epochs=3, burn_in=False, eval_interval=1, write_tsv=False, seed=1))[-1]["loss"]
    assert abs(l1 - l4) < 1e-5

    # 4. Product _validate exact boundary acceptance & Metal-FTZ rejection, plus dual_context Lorentz c=1e-37
    for ok_blk in ("poincare:2@1.0*1e-60,euclidean:2*1.0", "poincare:2@1e16*1e-44,euclidean:2*1e-44", "euclidean:2*1e44,euclidean:2*1e-16"):
        ctrain._validate(Args(geometry="product", geometry_param=[f"blocks={ok_blk}"], embedding_dim=4, training_method="sampled"))
    with pytest.raises(ValueError):
        ctrain._validate(Args(geometry="product", geometry_param=["blocks=poincare:2@1e-16*0.99e44,euclidean:2*1.01e-16"], embedding_dim=4, training_method="sampled"))
    a_dc1 = Args(edges=str(csv_p), id_type="integer", root_node_label=0, output_directory=str(tmp_path / "dc1"), experiment_id="e", training_method="dual_context", geometry="lorentz", curvature=1.0, embedding_dim=4, epochs=2, learning_rate=0.03, eval_interval=0, write_tsv=False, seed=1)
    a_dc37 = Args(edges=str(csv_p), id_type="integer", root_node_label=0, output_directory=str(tmp_path / "dc37"), experiment_id="e", training_method="dual_context", geometry="lorentz", curvature=1e-37, embedding_dim=4, epochs=2, learning_rate=0.03, eval_interval=0, write_tsv=False, seed=1)
    ctrain.train(a_dc1)
    ctrain.train(a_dc37)
    assert abs(json.loads((ctrain.output_folder(a_dc1, "lorentz") / "training.json").read_text())["final_loss"] - json.loads((ctrain.output_folder(a_dc37, "lorentz") / "training.json").read_text())["final_loss"]) < 1e-3


def test_audit6_wave12_walks_param_symlinks_stopper_and_panel(tmp_path):
    from context.args import Args
    from context import model as cm, panel, recovery, stopper, train as ctrain

    # 1. EarlyStopper rejects bool/complex/str/bytes
    es = stopper.EarlyStopper(2)
    for bad_l in (True, False, torch.tensor(1 + 0j), "1.5", b"1.5"):
        with pytest.raises(ValueError):
            es.update(bad_l)

    # 2. Walks negatives >= 2^31 deadlock, ARPACK int32, and --param int overflow rejected at _validate
    for bad_a in (
        Args(training_method="node2vec", geometry="euclidean", embedding_dim=4, walk_negatives=1 << 31),
        Args(training_method="node2vec", geometry="euclidean", embedding_dim=4, param=["negatives=100000000000000000000000000000"]),
        Args(training_method="laplacian", geometry="euclidean", embedding_dim=4, spectral_iterations=1 << 31),
        Args(training_method="autoencoder", geometry="euclidean", embedding_dim=4, param=["hidden=100000000000000000000000000000", "epochs=1"]),
    ):
        with pytest.raises(ValueError):
            ctrain._validate(bad_a)

    # 3. Predictable temp-file symlink clobber, integer leading-zero root resume, stale taxonomy.pkl cleanup
    csv_p = tmp_path / "e.csv"
    csv_p.write_text("parent,child\n0,1\n0,2\n1,3\n")
    tpl_p = tmp_path / "tpl.json"
    tpl_p.write_text(json.dumps({
        "schema": "context-representation-panel/1",
        "shared": {"embedding_dim": 2, "epochs": 1, "eval_interval": 0, "write_tsv": False, "seed": 1},
        "arms": [{"name": "a1", "settings": {"training_method": "random", "geometry": "euclidean"}}],
        "permutations": [],
    }))
    victim = tmp_path / "victim.txt"
    victim.write_text("SAFE")
    out_p = tmp_path / "out_p"
    out_p.mkdir()
    (out_p / ".panel.identity.tmp").symlink_to(victim)
    (out_p / ".panel.json.tmp").symlink_to(victim)
    panel.prepare(template=tpl_p, edges=csv_p, id_type="integer", root="000", output=out_p)
    assert victim.read_text() == "SAFE"
    panel.prepare(template=tpl_p, edges=csv_p, id_type="integer", root=0, output=out_p)

    csv_1 = tmp_path / "one.csv"
    csv_1.write_text("parent,child\n0,1\n")
    tpl_v = tmp_path / "tpl_v.json"
    tpl_v.write_text(json.dumps({
        "schema": "context-representation-panel/1",
        "shared": {"embedding_dim": 2, "epochs": 1, "eval_interval": 0, "write_tsv": False, "validation_fraction": 0.2},
        "arms": [{"name": "a1", "settings": {"training_method": "random", "geometry": "euclidean"}}],
        "permutations": [],
    }))
    out_fail = tmp_path / "out_fail"
    with pytest.raises(ValueError):
        panel.prepare(template=tpl_v, edges=csv_1, id_type="integer", output=out_fail)
    assert not (out_fail / "taxonomy.pkl").exists()

    # 4. Symlink refusal in save_model & completed_records
    exp_sym = tmp_path / "exp_sym"
    exp_sym.mkdir()
    ext_dir = tmp_path / "ext_dir"
    ext_dir.mkdir()
    (exp_sym / "models").symlink_to(ext_dir)
    with pytest.raises(ValueError):
        ctrain.save_model(cm.create_embedding(4, 2, geometry="euclidean"), Args(), exp_sym, 1, 0.5, [0.5])
    assert not list(ext_dir.iterdir())
    ext_tr = tmp_path / "ext_tr.json"
    ext_tr.write_text(json.dumps({"fit_identity": "abc", "evaluation_records": [], "output_sha256": {"embedding.pt": "x", "embedding.json": "y"}}))
    d_sym = tmp_path / "d_sym"
    d_sym.mkdir()
    (d_sym / "training.json").symlink_to(ext_tr)
    with pytest.raises(ValueError):
        recovery.completed_records(d_sym, "abc")


def test_audit6_wave13_math_mps_optim_and_retrieval():
    """Wave 13 regression: _poincare_u2_clamped/logmap0 c=1e36, product c=1e38 FTZ, safe_infonce_loss (0,K), ManifoldAdam disk/width-0/oob, mobius_add 2e38, expmap MPS c=1e34, retrieval extreme weights/lorentz/flat-limit, collision_rate decimals=305."""
    import math
    import numpy as np
    from scipy.sparse import csr_matrix
    from context import eval as ceval, loss as closs, model as cmodel, optim as coptim, retrieval, sota

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        # 1. _poincare_u2_clamped & poincare_logmap0 at c=1e36 near boundary
        c = 1e36
        x_b = torch.tensor([[(1.0 - 3e-6) / math.sqrt(c), 0.0]], dtype=torch.float32, device=dev)
        u2 = cmodel._poincare_u2_clamped(x_b, c, 1.0 - 1e-7)
        assert abs(float(u2.item()) - (1.0 - 3e-6) ** 2) < 1e-6
        x_lm = torch.tensor([[(1.0 - 5e-5) / math.sqrt(c), 0.0]], dtype=torch.float32, device=dev)
        lm = cmodel.poincare_logmap0(x_lm, c)
        lm64 = cmodel.poincare_logmap0(x_lm.cpu().double(), c)
        assert torch.isfinite(lm).all() and float((lm.cpu().double() - lm64).abs().max() / lm64.abs().max()) < 1e-3

        # 2. Product curved-block c=1e38 Metal FTZ in _EdgeDistances, pairwise_distance, _geom_distance
        pm = cmodel.ProductManifoldEmbedding(
            4, 4, block_slices=[(0, 2), (2, 4)], block_geoms=["hyperbolic", "lorentz"],
            block_curvatures=[1e38, 1e38], block_weights=[1e38, 1e38],
        ).to(dev)
        with torch.no_grad():
            pm.weight[0] = torch.tensor([0.0, 0.0, 0.0, 0.0], device=dev)
            pm.weight[1] = torch.tensor([0.5e-19, 0.0, 0.5e-19, 0.0], device=dev)
        d_mod = pm(torch.tensor([[0]], device=dev), torch.tensor([[1]], device=dev))
        assert torch.isfinite(d_mod).all() and float(d_mod.item()) > 0.5
        d_mod.sum().backward()
        assert torch.isfinite(pm.weight.grad).all() and float(pm.weight.grad.abs().max().item()) > 0.0
        pm.weight.grad = None
        spec_p = (pm.block_slices, pm.block_geoms, pm.block_curvatures, pm.block_weights)
        assert float(cmodel.pairwise_distance(pm.weight[0:1], pm.weight[1:2], geometry="product", block_spec=spec_p).item()) > 0.5
        assert float(sota._geom_distance(pm.weight[0:1], pm.weight[1:2], "product", 1.0, 1.0, prod_spec=spec_p, unit_scale=False).item()) > 0.5

        # 3. safe_infonce_loss (0, K) empty tensor on CPU & MPS
        empty_s = torch.empty((0, 4), dtype=torch.float32, device=dev, requires_grad=True)
        assert math.isnan(float(closs.safe_infonce_loss(empty_s, 0.2, reduction="mean").item()))
        assert float(closs.safe_infonce_loss(empty_s, 0.2, reduction="sum").item()) == 0.0

        # 4. _PoincareProjectedAdam (N,1) disk, ManifoldAdam has_radius_column/width-0/c=1e38 oob, post_step_ c=1e20
        m_d1 = torch.nn.Module()
        m_d1.weight = torch.nn.Parameter(torch.tensor([[1.0], [2.0]], device=dev))
        m_d1.register_buffer("curvature", torch.tensor(1.0, device=dev))
        m_d1.coordinates = lambda: m_d1.weight
        opt_p1 = coptim._PoincareProjectedAdam(m_d1, lr=0.05, has_radius_column=True)
        (m_d1.weight ** 2).sum().backward()
        opt_p1.step()
        assert torch.isfinite(m_d1.weight).all()

        p_mr = torch.nn.Parameter(torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.2, 1.5]], device=dev))
        opt_mr = coptim.ManifoldAdam(p_mr, [], lr=0.05, geometry="hyperbolic", curvature=1.0, root_idx=0, has_radius_column=True)
        ((p_mr - 0.5) ** 2).sum().backward()
        opt_mr.step()
        assert torch.isfinite(p_mr).all() and float(p_mr[0, :-1].abs().max().item()) == 0.0 and float(p_mr[0, -1].item()) != 0.0

        p_w0 = torch.nn.Parameter(torch.empty((3, 0), device=dev))
        p_w0.grad = torch.empty((3, 0), device=dev)
        coptim.ManifoldAdam(p_w0, [], lr=0.05, geometry="hyperbolic", curvature=1.0).step()

        p_oob = torch.nn.Parameter(torch.tensor([[1.0, 0.0], [0.5, 0.5]], device=dev))
        p_oob.grad = torch.ones_like(p_oob)
        coptim.ManifoldAdam(p_oob, [], lr=0.05, geometry="hyperbolic", curvature=1e38).step()
        assert torch.isfinite(p_oob).all()

        x_cur = torch.tensor([[1e30, 1.0]], device=dev)
        coptim.poincare_adam_post_step_(x_cur, torch.tensor([[1e30, 0.0]], device=dev), 1e20)
        assert torch.isfinite(x_cur).all()
        z_cur = torch.tensor([[1e30, 1.0]], device=dev)
        coptim.lorentz_adam_post_step_(z_cur, torch.tensor([[1e30, 0.0]], device=dev), 1e20, max_scaled_norm=40.0)
        assert torch.isfinite(z_cur).all()

        # 5. poincare_mobius_add selected near-opposite ~2e38 backward
        xm = torch.tensor([[2e38, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        ym = torch.tensor([[-2e38, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        out_m = cmodel.poincare_mobius_add(xm, ym, c=1.0)
        out_m.sum().backward()
        assert torch.isfinite(out_m).all() and torch.isfinite(xm.grad).all() and torch.isfinite(ym.grad).all()

    # 6. poincare_expmap MPS FTZ backward parity at c=1e34
    if torch.backends.mps.is_available():
        c34 = 1e34
        xc = torch.tensor([[0.3 / math.sqrt(c34), 0.1 / math.sqrt(c34)]], dtype=torch.float32, requires_grad=True)
        vc = torch.tensor([[0.1 / math.sqrt(c34), -0.05 / math.sqrt(c34)]], dtype=torch.float32, requires_grad=True)
        cmodel.poincare_expmap(xc, vc, c34).sum().backward()
        xm_g = xc.detach().to("mps").requires_grad_(True)
        vm_g = vc.detach().to("mps").requires_grad_(True)
        cmodel.poincare_expmap(xm_g, vm_g, c34).sum().backward()
        assert float((xm_g.grad.cpu() - xc.grad).abs().max() / xc.grad.abs().max()) < 1e-4

    # 7. retrieval extreme block_weights, Lorentz ||z||=1e160, flat-limit c=1e-300, collision_rate decimals=305
    adj_r = csr_matrix(([True], ([0], [1])), shape=(3, 3))
    pts_p = np.array([[0.0, 0.0, 0.0, 0.0], [0.1, 0.0, 0.2, 0.0], [0.5, 0.0, 0.0, 0.0]], dtype=np.float64)
    r1 = retrieval.rank_neighbors(pts_p, adj_r, np.array([0]), geometry="product", block_spec=([(0, 2), (2, 4)], ["euclidean", "euclidean"], [0.0, 0.0], [1.0, 1e-100]))
    r2 = retrieval.rank_neighbors(pts_p, adj_r, np.array([0]), geometry="product", block_spec=([(0, 2), (2, 4)], ["euclidean", "euclidean"], [0.0, 0.0], [1e-200, 1e-300]))
    assert r1 == r2 and r1["mean_rank"] == 1.0
    pts_p2 = np.array([[0.0, 0.0, 0.0, 0.0], [1e-200, 0.0, 1e200, 0.0], [2e-200, 0.0, 0.0, 0.0]], dtype=np.float64)
    adj_r2 = csr_matrix(([True], ([0], [2])), shape=(3, 3))
    assert retrieval.rank_neighbors(pts_p2, adj_r2, np.array([0]), geometry="product", block_spec=([(0, 2), (2, 4)], ["euclidean", "euclidean"], [0.0, 0.0], [1e300, 1e-300]))["mean_rank"] == 1.0
    assert retrieval.rank_neighbors(np.array([[0.0, 0.0], [1e160, 0.0], [2e160, 0.0]]), adj_r, np.array([0]), curvature=1.0, geometry="lorentz")["mean_rank"] == 1.0
    for g in ("hyperbolic", "lorentz"):
        assert retrieval.rank_neighbors(np.array([[0.0, 0.0], [1e-180, 0.0], [3e-180, 0.0]]), adj_r, np.array([0]), curvature=1e-300, geometry=g)["mean_rank"] == 1.0
    assert ceval.collision_rate(torch.tensor([[1.1e-305, 0.0], [1.9e-305, 0.0]], dtype=torch.float64), decimals=305) == 0.0
    assert ceval.collision_rate(torch.tensor([[1.1e-305, 0.0], [1.2e-305, 0.0]], dtype=torch.float64), decimals=305) == 1.0


def test_audit6_wave13_temporal_plp_sql_export_and_landmarks(tmp_path):
    """Wave 13 regression: hierarchy temporal big-endian/2D/generic/y10k/object, plp cyclic/depth>32/iterable/namedtuple, sql execute-only row_factory, export scale-invariant erank & distance_scale, landmarks/classical/relations bounds."""
    from collections import namedtuple
    from decimal import Decimal
    import json
    import sqlite3
    import numpy as np
    from context import classical, export as cexport, hierarchy, landmarks, model as cmodel, plp, relations, taxonomy
    from context.dataset import GraphEdges
    from context.graph import Graph

    # 1. hierarchy.py temporal edge cases
    v_be = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype=">M8[D]")
    df_be, ret_be, _ = hierarchy.select_taxonomy(v_be, v_be[:2], v_be[1:], [v_be[2]], v_be[0], "seeds")
    assert len(ret_be) == 3 and df_be.height == 2
    v_2d = np.array(["2020-01-01", "2020-01-03", "2020-01-05"], dtype="datetime64[2D]")
    df_2d, _, _ = hierarchy.select_taxonomy(v_2d, v_2d[:2], v_2d[1:], None, v_2d[0], "subtree")
    assert str(df_2d["parent"][0]) == "2020-01-01"
    v_gen = np.array([1, 2, 3], dtype="timedelta64")
    _, ret_gen, _ = hierarchy.select_taxonomy(v_gen, v_gen[:2], v_gen[1:], [np.timedelta64(3)], np.timedelta64(1), "seeds")
    assert len(ret_gen) == 3
    v_y10k = np.array(["2020-01-01", "10000-01-01"], dtype="datetime64[D]")
    df_y10k, _, _ = hierarchy.select_taxonomy(v_y10k, v_y10k[:1], v_y10k[1:], None, v_y10k[0], "subtree")
    assert len(df_y10k["child"].to_list()) == 1
    v_obj_t = np.array([np.datetime64("2020-01-01", "ns"), np.datetime64("10000-01-01", "D")], dtype=object)
    df_ot, ret_ot, _ = hierarchy.select_taxonomy(
        v_obj_t, np.array([np.datetime64("2020-01-01", "D")]), np.array([np.datetime64("10000-01-01", "D")]),
        [np.array(np.datetime64("10000-01-01", "D"))], np.datetime64("2020-01-01", "D"), "seeds",
    )
    assert len(ret_ot) == 2 and df_ot.height == 1

    # 2. plp.py cyclic list, depth>32, custom iterable, namedtuple
    cyc = []
    cyc.append(cyc)
    with pytest.raises(ValueError):
        plp.extract_plp_concepts([cyc])
    deep = Decimal("NaN")
    for _ in range(36):
        deep = [deep]
    with pytest.raises(ValueError):
        plp.extract_plp_concepts([{"conceptId": deep}])

    class GenTable:
        def __iter__(self):
            yield {"conceptId": Decimal("NaN")}

    assert plp.extract_plp_concepts([GenTable(), {"conceptId": [101]}], allow_partial=True) == [101]
    Row = namedtuple("Row", ["conceptId"])
    assert plp.extract_plp_concepts([[Row(101), Row(102)]]) == [101, 102]

    # 3. taxonomy.py execute-only sqlite3 wrapper with row_factory
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE concept (concept_id INTEGER, vocabulary_id TEXT, invalid_reason TEXT, standard_concept TEXT)")
    con.execute("CREATE TABLE concept_relationship (concept_id_1 INTEGER, concept_id_2 INTEGER, relationship_id TEXT, invalid_reason TEXT)")
    con.execute("INSERT INTO concept VALUES (1, 'SNOMED', NULL, 'S'), (2, 'SNOMED', NULL, 'S')")
    con.execute("INSERT INTO concept_relationship VALUES (2, 1, 'Is a', NULL)")

    class ExecOnly:
        def execute(self, sql, params=()):
            return con.execute(sql, params)

    tbl_sql, ids_sql, _ = taxonomy.sql_omop_taxonomy(ExecOnly(), root=1, scope="subtree")
    con.close()
    assert list(ids_sql) == [1, 2] and tbl_sql.height == 1

    # 4. export.py scale-invariant effective_rank, distance_scale validation, symlink guards
    m_e = cmodel.create_embedding(4, 2, "euclidean", None, None, 1e20, dtype=torch.float64)
    with torch.no_grad():
        m_e.weight.copy_(torch.tensor([[0.0, 0.0], [1e300, 0.0], [0.0, 1e300], [1e300, 1e300]], dtype=torch.float64))
    exp_d = tmp_path / "exp_e"
    exp_d.mkdir()
    cexport.export_embedding(exp_d, m_e, [1, 2, 3, 4], ["a", "b", "c", "d"], 1, write_tsv=False)
    meta_e = json.loads((exp_d / "embedding.json").read_text())
    assert meta_e["effective_rank"] > 1.5
    bad_meta = dict(meta_e, distance_scale=-1.0)
    bad_meta.pop("payload_sha256", None)
    with pytest.raises(ValueError):
        cexport._validate_export(torch.tensor([1, 2, 3, 4]), m_e.coordinates(), bad_meta)

    # 5. landmarks, classical, relations seed/underflow/Hydra+ flat_curved_prod validation
    ecsv = tmp_path / "e.csv"
    ecsv.write_text("parent,child\n0,1\n0,2\n1,3\n2,4\n")
    ds = GraphEdges(Graph.from_edge_table(ecsv, id_type="integer", name="t").select("t"), directed=True)
    with pytest.raises(ValueError):
        landmarks.landmark_distances(ds, 0, 3, 1 << 64)
    basis = landmarks.landmark_distances(ds, 0, 3, 1)
    for bad_el in (1e-200, 1e-40):
        with pytest.raises(ValueError):
            landmarks.fit_coordinates(basis, Args(training_method="landmark", geometry="euclidean", embedding_dim=2, landmark_edge_length=bad_el, device="cpu"), 0, dataset=ds)
    with pytest.raises(ValueError):
        landmarks.fit_coordinates(basis, Args(training_method="landmark", geometry="hyperbolic", curvature=1e-20, embedding_dim=2, landmark_edge_length=1e-35, param=["refine_epochs=1"], device="cpu"), 0, dataset=ds)
    mdl_fc, _ = landmarks.fit_coordinates(
        basis,
        Args(training_method="landmark", geometry="product", geometry_param=["blocks=poincare:2@1e-16*1e-20,lorentz:2@1.0*1.0"],
             embedding_dim=4, landmark_edge_length=0.5, param=["refine_epochs=2"], batch_size=4, negative_samples=2, device="cpu"),
        0, dataset=ds,
    )
    assert torch.isfinite(mdl_fc.coordinates()).all()
    for fn in (
        lambda: classical.diffusion(ds, Args(training_method="fastrp", geometry="euclidean", embedding_dim=2, seed=True)),
        lambda: classical.order_coordinates(ds, Args(training_method="order", geometry="euclidean", embedding_dim=2, seed=-1)),
        lambda: classical.laplacian_coordinates(ds.adjacency(False), Args(training_method="laplacian", geometry="euclidean", embedding_dim=2, seed=1 << 64)),
        lambda: classical.ic_tc_svd_coordinates(ds, Args(training_method="ic_tc_svd", geometry="euclidean", embedding_dim=2, seed=False)),
        lambda: relations.build_sibling_table(ds, max_sibs=-1, seed=1),
        lambda: relations.build_sibling_table(ds, max_sibs=4, seed=1 << 64),
    ):
        with pytest.raises(ValueError):
            fn()


def test_audit6_wave13_filesystem_symlinks_stopper_refit_and_cli(tmp_path):
    """Wave 13 regression: lockfile symlink guards, two-phase _publish, completed_records intermediate symlink, panel taxonomy.pkl symlink, stopper 0-D str, refit bytearray/memoryview, walks/autoencoder direct guards, methods walk_length=24.0."""
    import json
    import numpy as np
    from context import autoencoder, controls, export as cexport, methods as cmethods, model as cmodel, panel, recovery, refit, stopper, train as ctrain, walks
    from context.dataset import GraphEdges
    from context.graph import Graph

    # 1. FileLock symlink non-truncation in export, train, panel, controls
    victim = tmp_path / "victim.txt"
    victim.write_text("INTACT")
    m_e = cmodel.create_embedding(3, 2, "euclidean")
    d_exp = tmp_path / "d_exp"
    d_exp.mkdir()
    (d_exp / ".embedding.lock").symlink_to(victim)
    with pytest.raises(ValueError):
        cexport.export_embedding(d_exp, m_e, [1, 2, 3], ["a", "b", "c"], 1, write_tsv=False)
    assert victim.read_text() == "INTACT"

    ecsv = tmp_path / "edges.csv"
    ecsv.write_text("parent,child\n0,1\n0,2\n1,3\n")
    g = Graph.from_edge_table(ecsv, id_type="integer", name="t")
    gp = tmp_path / "g.pkl"
    g.save(gp)
    d_tr = tmp_path / "out_tr" / "exp1"
    d_tr.mkdir(parents=True)
    (d_tr / ".context.lock").symlink_to(victim)
    with pytest.raises(ValueError):
        ctrain.train(Args(graph_file=str(gp), graph_id="t", output_directory=str(tmp_path / "out_tr"), experiment_id="exp1", training_method="random", geometry="euclidean", embedding_dim=2, device="cpu", eval_interval=0, write_tsv=False))
    assert victim.read_text() == "INTACT"

    d_pan = tmp_path / "d_pan"
    d_pan.mkdir()
    (d_pan / ".panel.lock").symlink_to(victim)
    tpl = tmp_path / "tpl.json"
    tpl.write_text(json.dumps({
        "schema": "context-representation-panel/1",
        "shared": {"embedding_dim": 2, "epochs": 1, "eval_interval": 0, "write_tsv": False, "seed": 1},
        "arms": [{"name": "a1", "settings": {"training_method": "random", "geometry": "euclidean"}}],
        "permutations": [],
    }))
    with pytest.raises(ValueError):
        panel.prepare(template=tpl, edges=ecsv, id_type="integer", output=d_pan)
    assert victim.read_text() == "INTACT"

    d_src = tmp_path / "d_src"
    d_src.mkdir()
    cexport.export_embedding(d_src, m_e, [1, 2, 3], ["a", "b", "c"], 1, write_tsv=False)
    (tmp_path / ".d_ctrl.lock").symlink_to(victim)
    with pytest.raises(ValueError):
        controls.permute_embedding(d_src / "embedding.pt", tmp_path / "d_ctrl", seed=1)
    assert victim.read_text() == "INTACT"

    # 2. Two-phase _publish: bad destination/training.json must leave destination/embedding.pt untouched
    stg = tmp_path / "stg"
    dst = tmp_path / "dst"
    stg.mkdir()
    dst.mkdir()
    (stg / "embedding.pt").write_bytes(b"NEW")
    (stg / "training.json").write_text("{}")
    (dst / "embedding.pt").write_bytes(b"OLD")
    (dst / "training.json").symlink_to(victim)
    with pytest.raises(ValueError):
        ctrain._publish(stg, dst, "m.pt")
    assert (dst / "embedding.pt").read_bytes() == b"OLD"

    # 3. completed_records intermediate symlinked subdir
    d_rec = tmp_path / "d_rec"
    d_rec.mkdir()
    ext_m = tmp_path / "ext_m"
    ext_m.mkdir()
    (ext_m / "epoch_1.pt").write_bytes(b"x")
    (d_rec / "models").symlink_to(ext_m)
    (d_rec / "embedding.pt").write_bytes(b"a")
    (d_rec / "embedding.json").write_bytes(b"b")
    (d_rec / "training.json").write_text(json.dumps({
        "fit_identity": "id1",
        "evaluation_records": [],
        "output_sha256": {
            "embedding.pt": cexport.file_sha(d_rec / "embedding.pt"),
            "embedding.json": cexport.file_sha(d_rec / "embedding.json"),
            "models/epoch_1.pt": cexport.file_sha(ext_m / "epoch_1.pt"),
        },
    }))
    with pytest.raises(ValueError):
        recovery.completed_records(d_rec, "id1")

    # 4. stopper 0-D str ndarray, refit bytearray/memoryview, methods walk_length=24.0, walks/autoencoder direct guards
    es = stopper.EarlyStopper(patience=2)
    for bad_l in (np.array("1.0"), np.array(b"1.0"), np.str_("1.0"), np.array(True)):
        with pytest.raises(ValueError):
            es.update(bad_l)
    for bad_lr in (bytearray(b"\x01"), memoryview(b"\x01")):
        with pytest.raises(ValueError):
            refit.refit(Args(geometry="euclidean"), bad_lr, None)
    with pytest.raises(ValueError):
        cmethods.resolve_method_config(Args(training_method="deepwalk", walk_length=24.0))
    ds = GraphEdges(g.select("t"), directed=True)
    with pytest.raises(ValueError):
        walks.walk_coordinates(ds, Args(training_method="deepwalk", geometry="euclidean", embedding_dim=2, checkpoint_interval=0), tmp_path)
    with pytest.raises(ValueError):
        autoencoder.autoencoder_coordinates(ds, Args(training_method="autoencoder", geometry="euclidean", embedding_dim=2, seed=True), tmp_path)


def test_audit6_wave13_product_and_high_curvature_sgd(tmp_path):
    """Wave 13 regression: curved rel_c >= 1e-3 guard, pure-Euclidean product(landmark), high-c product & single-manifold Poincare/Lorentz SGD convergence."""
    import json
    from context import export as cexport, train as ctrain
    from context.graph import Graph

    with pytest.raises(ValueError):
        ctrain._validate(Args(geometry="product", geometry_param=["blocks=poincare:2@1e-16*1,lorentz:2@1e16*1"], embedding_dim=4))

    ecsv = tmp_path / "tree.csv"
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6), (3, 7), (4, 8)]
    ecsv.write_text("parent,child\n" + "\n".join(f"{u},{v}" for u, v in edges) + "\n")
    gp = tmp_path / "tree.pkl"
    Graph.from_edge_table(ecsv, id_type="integer", name="t").save(gp)

    for tag, kw in (
        ("pure_euc_lm", dict(geometry="product", geometry_param=["blocks=euclidean:2*1e20,euclidean:2*1e20"],
                             training_method="contrastive", param=["pairs=direct", "init_mode=landmark"],
                             optimizer="adam", learning_rate=0.02, epochs=4, burn_in=False)),
        ("hi_c_mix_adam", dict(geometry="product", geometry_param=["blocks=poincare:2@1e16*1.0,euclidean:2*1.0"],
                               training_method="contrastive", param=["pairs=direct"],
                               optimizer="adam", learning_rate=0.05, epochs=5, burn_in=False)),
        ("hi_c_mix_sgd", dict(geometry="product", geometry_param=["blocks=poincare:2@1e16*1.0,euclidean:2*1.0"],
                              training_method="contrastive", param=["pairs=direct"],
                              optimizer="sgd", learning_rate=0.2, epochs=5, burn_in=False)),
        ("hyp_sgd_c16", dict(geometry="hyperbolic", curvature=1e16,
                             training_method="contrastive", param=["pairs=direct"],
                             optimizer="sgd", learning_rate=0.2, epochs=5, burn_in=False)),
        ("lor_sgd_c16", dict(geometry="lorentz", curvature=1e16,
                             training_method="contrastive", param=["pairs=direct"],
                             optimizer="sgd", learning_rate=0.2, epochs=5, burn_in=False)),
    ):
        a = Args(graph_file=str(gp), graph_id="t", output_directory=str(tmp_path), experiment_id=tag,
                 embedding_dim=4, directed=False, batch_size=8, negative_samples=3, device="cpu",
                 write_tsv=False, root_node_label=0, **kw)
        ctrain.train(a)
        out_dir = ctrain.output_folder(a, a.geometry)
        art = cexport.load_embedding(out_dir / "embedding.pt")
        assert torch.isfinite(art["embeddings"]).all()
        summary = json.loads((out_dir / "training.json").read_text())
        if tag in ("hi_c_mix_adam", "hi_c_mix_sgd"):
            assert float((art["embeddings"][:, :2] * 1e8).abs().max().item()) > 0.01
            assert summary["training_loss"][-1] < summary["training_loss"][0]
        if tag in ("hyp_sgd_c16", "lor_sgd_c16"):
            assert float((art["embeddings"] * 1e8).abs().max().item()) > 0.01
            assert summary["training_loss"][-1] < summary["training_loss"][0]


def test_audit6_wave14_retrieval_math_and_mps():
    """Wave 14 regression: batch-independent Lorentz/Poincare/Product retrieval, angular underflow, high-dim mobius_add, empty-index MPS backward."""
    import math
    import numpy as np
    from context.model import (
        create_embedding,
        lorentz_pairwise_distance,
        pairwise_distance,
        poincare_mobius_add,
    )
    from context.retrieval import edge_index, rank_neighbors
    from context.sota import _geom_distance, lorentz_cone_energy

    adj = edge_index([(0, 1), (1, 2)], 4)

    # Batch-independent Lorentz retrieval with tiny c + wide dynamic range & huge c*||z||^2 overflow guard
    pts_mixed = np.array([[0.0, 0.0], [1e-6, 0.0], [1.5e-6, 0.0], [1e2, 0.0]], dtype=np.float64)
    res_l = rank_neighbors(pts_mixed, adj, np.array([0, 1]), curvature=1e-20, geometry="lorentz")
    assert res_l["mean_rank"] == 1.0 and res_l["macro_average_precision"] == 1.0

    pts_huge = np.array([[0.0, 0.0], [1e200, 0.0], [1.5e200, 0.0], [1e300, 0.0]], dtype=np.float64)
    res_h = rank_neighbors(pts_huge, adj, np.array([0, 1]), curvature=1e20, geometry="lorentz")
    assert res_h["mean_rank"] == 1.0 and res_h["macro_average_precision"] == 1.0

    # Batch-independent Poincare retrieval at c < 1e-100 and c > 1e100
    pts_ps = np.array([[0.0, 0.0], [1.0, 0.0], [1.5, 0.0], [1e40, 0.0]], dtype=np.float64)
    res_ps = rank_neighbors(pts_ps, adj, np.array([0, 1]), curvature=1e-150, geometry="hyperbolic")
    assert res_ps["mean_rank"] == 1.0 and res_ps["macro_average_precision"] == 1.0

    pts_pb = np.array([[0.0, 0.0], [1e-80, 0.0], [1.5e-80, 0.0], [5e-76, 0.0]], dtype=np.float64)
    res_pb = rank_neighbors(pts_pb, adj, np.array([0, 1]), curvature=1e150, geometry="hyperbolic")
    assert res_pb["mean_rank"] == 1.0 and res_pb["macro_average_precision"] == 1.0

    # Product retrieval with mixed Lorentz/Poincare extreme c + global Euclidean prescale across candidate blocks
    res_pr = rank_neighbors(
        np.hstack([pts_mixed, pts_ps]), adj, np.array([0, 1]), geometry="product",
        block_spec=([(0, 2), (2, 4)], ["lorentz", "hyperbolic"], [1e-20, 1e-150], [1.0, 1.0]),
    )
    assert res_pr["mean_rank"] == 1.0 and res_pr["macro_average_precision"] == 1.0

    pts_euc = np.array([[0.0, 0.0, 0.0, 0.0], [1e130, 0.0, 1.0, 0.0], [1.5e130, 0.0, 1.5, 0.0], [1e145, 0.0, 3.0, 0.0]], dtype=np.float64)
    res_e = rank_neighbors(
        pts_euc, adj, np.array([0, 1]), geometry="product",
        block_spec=([(0, 2), (2, 4)], ["euclidean", "euclidean"], [0.0, 0.0], [1.0, 1.0]),
        candidate_block=2,
    )
    assert res_e["mean_rank"] == 1.0 and res_e["macro_average_precision"] == 1.0

    devices = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    for dev in devices:
        # Angular underflow fix in lorentz_pairwise_distance
        u = torch.tensor([[1.0, 0.0]], device=dev)
        v = torch.tensor([[1.0, 1e-22]], device=dev)
        d_lor = lorentz_pairwise_distance(u, v, 1.0)
        assert torch.isfinite(d_lor).all() and d_lor.item() > 0.0

        # High-dim d=4096 poincare_mobius_add backward finite at 1e15
        x = torch.full((2, 4096), 1e15, device=dev, requires_grad=True)
        y = torch.full((2, 4096), -1e15, device=dev, requires_grad=True)
        out = poincare_mobius_add(x, y, 1e-34)
        assert torch.isfinite(out).all()
        out.sum().backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()

        # Empty-index backward safe on MPS and CPU
        for geom in ("euclidean", "hyperbolic", "lorentz"):
            m = create_embedding(5, 4, geometry=geom, curvature=1.0).to(dev)
            d_emp = m(torch.zeros((0, 2), dtype=torch.long, device=dev))
            assert d_emp.shape == (0,)
            d_emp.sum().backward()

        # Tiny-curvature product curved blocks preserve non-zero distance & finite gradient
        for bg in ("hyperbolic", "lorentz"):
            bspec = ([(0, 2), (2, 4)], [bg, "euclidean"], [1e-30, 0.0], [1.0, 1e-30])
            pm = create_embedding(4, 4, geometry="product", block_slices=bspec[0], block_geoms=bspec[1],
                                  block_curvatures=bspec[2], block_weights=bspec[3]).to(dev)
            with torch.no_grad():
                pm.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                                              [0.0, 2.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], device=dev))
            d_pm = pm(torch.tensor([[0, 1], [1, 2]], device=dev))
            assert torch.isfinite(d_pm).all() and (d_pm > 0.5).all()
            d_pm.sum().backward()
            assert torch.isfinite(pm.weight.grad).all() and pm.weight.grad.abs().sum().item() > 0.0
            dpw = pairwise_distance(pm.weight[:2].detach(), pm.weight[2:].detach(), geometry="product", block_spec=bspec)
            dgd = _geom_distance(pm.weight[:2].detach(), pm.weight[2:].detach(), "product", None, prod_spec=bspec)
            assert torch.isfinite(dpw).all() and (dpw > 0.5).all()
            assert torch.isfinite(dgd).all() and (dgd > 0.5).all()

        # lorentz_cone_energy cancellation-free at c=1e30 and mid_u
        for u_val, v_val, c_val in (([[1e-15, 0.0]], [[2e-15, 0.0]], 1e30), ([[1e-8, 0.0]], [[2e-8, 1e-9]], 1e10)):
            ut = torch.tensor(u_val, device=dev, requires_grad=True)
            vt = torch.tensor(v_val, device=dev, requires_grad=True)
            en = lorentz_cone_energy(ut, vt, c_val, aperture=0.1)
            assert torch.isfinite(en).all()
            en.sum().backward()
            assert torch.isfinite(ut.grad).all() and torch.isfinite(vt.grad).all()


def test_audit6_wave14_optim_sota_eval_and_product(tmp_path):
    """Wave 14 regression: PoincareProjectedAdam boundary stability, CPU f16 sparse guard, hypll small-c guard, float16 product logmap0, high-decimal collision_rate, Adam extreme-c/product pre-scaling, cones/disks c=1e30."""
    import math
    import warnings
    from context import export as cexport, train as ctrain
    from context.dataset import GraphEdges
    from context.eval import collision_rate, to_linear_features
    from context.graph import Graph
    from context.model import create_embedding
    from context.optim import make_optimizer
    from context.sota import fit_sota

    # 1. _PoincareProjectedAdam does not teleport boundary points to origin
    m_pad = create_embedding(2, 2, geometry="hyperbolic", curvature=10.0)
    r_max = 1.0 / math.sqrt(10.0)
    with torch.no_grad():
        m_pad.coordinates().copy_(torch.tensor([[r_max * 1.05, 0.0], [r_max * 0.5, 0.0]]))
    opt_pad = make_optimizer(m_pad, Args(optimizer="adam", sgd_updates="dense"), 0.01)
    m_pad.coordinates().grad = torch.tensor([[0.0, 0.0], [0.01, 0.0]])
    opt_pad.step()
    assert m_pad.coordinates()[0].norm().item() > 0.9 * r_max

    # 2. CPU float16 SGD falls back to dense cleanly (no cadd_sparse crash)
    m16 = create_embedding(4, 2, geometry="euclidean", dtype=torch.float16)
    opt16 = make_optimizer(m16, Args(optimizer="sgd", sgd_updates="auto"), 0.01)
    m16(torch.tensor([[0, 1], [1, 2]])).sum().backward()
    opt16.step()
    assert torch.isfinite(m16.coordinates()).all()

    # 3. CPU small curvature c=1e-20 routes away from hypll (does not crush ball at lr=0)
    m_sc = create_embedding(3, 2, geometry="hyperbolic", curvature=1e-20)
    with torch.no_grad():
        m_sc.coordinates().copy_(torch.tensor([[1e8, 0.0], [0.0, 1e8], [1e7, 1e7]]))
    before = m_sc.coordinates().detach().clone()
    opt_sc = make_optimizer(m_sc, Args(optimizer="adam", sgd_updates="dense"), 0.0)
    m_sc.coordinates().grad = torch.zeros_like(before)
    opt_sc.step()
    assert torch.allclose(m_sc.coordinates(), before, rtol=1e-5)

    # 4. to_linear_features product float16 computes logmap0 * sqrt(w) in float32 before casting
    pts16 = torch.tensor([[0.9, 0.0, 0.9, 0.0]], dtype=torch.float16)
    lin16 = to_linear_features(
        pts16, "product",
        metadata={"block_slices": [(0, 2), (2, 4)], "block_geoms": ["hyperbolic", "euclidean"],
                  "block_curvatures": [1.0, 0.0], "block_weights": [100.0, 100.0]},
    )
    assert lin16.dtype == torch.float16 and torch.isfinite(lin16).all() and lin16[0, 0].item() > 10.0

    # 5. collision_rate exact Decimal rounding for decimals in [23, 324]
    arr = torch.tensor([[1e-25, 0.0], [2e-25, 0.0]], dtype=torch.float64)
    assert collision_rate(arr, decimals=30) == 0.0
    assert collision_rate(arr, decimals=24) == 1.0

    # 6. Direct contrastive Adam at Lorentz c=1e36 and Product bc=1e-24 (no NaN / ULP freeze) + cones/disks c=1e30
    ecsv = tmp_path / "tree.csv"
    ecsv.write_text("parent,child\n0,1\n0,2\n1,3\n1,4\n2,5\n2,6\n")
    gp = tmp_path / "tree.pkl"
    g = Graph.from_edge_table(ecsv, id_type="integer", name="t")
    g.save(gp)
    ds = GraphEdges(g.select("t"), directed=True)

    for tag, kw in (
        ("lor36_adam", dict(geometry="lorentz", curvature=1e36, optimizer="adam", learning_rate=0.02, epochs=3, burn_in=False)),
        ("prod_tiny_adam", dict(geometry="product", geometry_param=["block_geometries=poincare,euclidean", "block_dims=2,2", "block_curvatures=1e-24,0", "block_weights=1e-24,1"], optimizer="adam", learning_rate=0.02, epochs=4, burn_in=False)),
    ):
        a = Args(graph_file=str(gp), graph_id="t", output_directory=str(tmp_path), experiment_id=tag,
                 embedding_dim=4, directed=False, batch_size=4, negative_samples=2, device="cpu",
                 write_tsv=False, eval_interval=0, checkpoint_interval=10, seed=1, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ctrain.train(a)
        emb = cexport.load_embedding(ctrain.output_folder(a, a.geometry) / "embedding.pt")["embeddings"]
        assert torch.isfinite(emb).all()
        if tag == "prod_tiny_adam":
            assert emb[:, :2].abs().max().item() > 1e-4

    for meth, geom in (("cones", "poincare"), ("cones", "lorentz"), ("disks", "poincare"), ("disks", "lorentz")):
        a_s = Args(training_method=meth, geometry=geom, curvature=1e30, embedding_dim=4, epochs=2,
                   batch_size=2, negative_samples=1, learning_rate=0.01, device="cpu",
                   output_directory=str(tmp_path), experiment_id=f"{meth}_{geom}", graph_id="t", seed=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out_m, _ = fit_sota(ds, a_s, 0, tmp_path / f"{meth}_{geom}")
        assert torch.isfinite(out_m.coordinates()).all()


def test_audit6_wave14_temporal_io_and_landmarks(tmp_path):
    """Wave 14 regression: Polars timedelta64[us] int64 bounds, big-endian >m8/>i8/>u8, universal np.timedelta64 rejection, PLP non-iterable analysis_ids, landmark huge edge_length & flat_curved_prod."""
    import numpy as np
    from context import export as cexport, hierarchy, landmarks, plp, relations, retrieval, stopper, train as ctrain
    from context.dataset import GraphEdges
    from context.eval import collision_rate
    from context.graph import Graph
    from context.model import create_embedding

    # 1. Polars timedelta64[us] & multi-step timedelta64[2us] near int64 max (no wraparound to NULL)
    big_2us = np.array([np.timedelta64(5 * 10**18, "2us"), np.timedelta64(5 * 10**18 + 1, "2us")], dtype="timedelta64[2us]")
    tbl2, ids2, _ = hierarchy.select_taxonomy(big_2us, big_2us[:1], big_2us[1:], None, None, "all")
    assert len(ids2) == 2 and len(tbl2) == 1

    # 2. Big-endian >m8 and >i8 / >u8
    be_m8 = np.array([1, 2], dtype=">m8")
    tbl_m, ids_m, _ = hierarchy.select_taxonomy(be_m8, be_m8[:1], be_m8[1:], None, None, "all")
    assert len(ids_m) == 2 and len(tbl_m) == 1
    be_i8 = np.array([10, 20], dtype=">i8")
    be_u8 = np.array([10, 20], dtype=">u8")
    tbl_be, ids_be, _ = hierarchy.select_taxonomy(be_i8, be_i8[:1], be_u8[1:], None, None, "all")
    assert len(ids_be) == 2 and len(tbl_be) == 1

    # 3. np.timedelta64 rejected uniformly as numeric/int/id
    ecsv = tmp_path / "g.csv"
    ecsv.write_text("parent,child\n0,1\n1,2\n1,3\n")
    g = Graph.from_edge_table(ecsv, id_type="integer", name="t")
    ds = GraphEdges(g.select("t"), directed=True)
    for bad_td in (np.timedelta64(5, "ns"), np.timedelta64(5, "D")):
        for fn in (
            lambda x=bad_td: ctrain._validate(Args(epochs=x)),
            lambda x=bad_td: ctrain._validate(Args(learning_rate=x)),
            lambda x=bad_td: ctrain._validate(Args(curvature=x)),
            lambda x=bad_td: ctrain._validate(Args(root_node_label=x)),
            lambda x=bad_td: create_embedding(4, 2, geometry="hyperbolic", curvature=x),
            lambda x=bad_td: create_embedding(4, 2, geometry="euclidean", euclidean_distance_scale=x),
            lambda x=bad_td: create_embedding(4, 2, geometry="euclidean", root_concept_index=x),
            lambda x=bad_td: collision_rate(torch.zeros((2, 2)), decimals=x),
            lambda x=bad_td: retrieval.query_rows(retrieval.edge_index([(0, 1)], 2), x, 1),
            lambda x=bad_td: stopper.EarlyStopper().update(x),
            lambda x=bad_td: relations.build_sibling_table(ds, max_sibs=x),
            lambda x=bad_td: hierarchy.integer_id(x),
            lambda x=bad_td: plp.extract_plp_concepts([{"conceptId": [x]}]),
        ):
            with pytest.raises(ValueError):
                fn()

    # 4. PLP non-iterable analysis_ids & save_checkpoint bad epoch/losses
    with pytest.raises(ValueError):
        plp.extract_plp_concepts([{"conceptId": [1, 2], "analysisId": [1, 1]}], analysis_ids=123)
    m = create_embedding(2, 2, geometry="euclidean")
    with pytest.raises(ValueError):
        cexport.save_checkpoint(tmp_path / "ck.pt", m, Args(), -1, [1.0])
    with pytest.raises(ValueError):
        cexport.save_checkpoint(tmp_path / "ck.pt", m, Args(), 1, 123)

    # 5. Landmark Euclidean / Product-Euclidean at edge_length=1e25 & flat_curved_prod bc=1e-30, bw=1e-30
    ds_u = GraphEdges(g.select("t"), directed=False)
    basis = landmarks.landmark_distances(ds_u, 0, 4, 1)
    for geom, gparam, prm in (
        ("euclidean", [], ["edge_length=1e25", "refine_epochs=2"]),
        ("product", ["block_geometries=euclidean,euclidean", "block_dims=2,2", "block_curvatures=0,0", "block_weights=1,1"], ["edge_length=1e25", "refine_epochs=2"]),
        ("product", ["block_geometries=poincare,euclidean", "block_dims=2,2", "block_curvatures=1e-30,0", "block_weights=1e-30,1"], ["refine_epochs=3", "refine_lr=0.05"]),
    ):
        a_lm = Args(training_method="landmark", geometry=geom, geometry_param=gparam,
                    embedding_dim=4, param=prm, batch_size=4, device="cpu", seed=1)
        m_lm, _ = landmarks.fit_coordinates(basis, a_lm, 0, dataset=ds_u)
        assert m_lm.coordinates().shape == (4, 4) and torch.isfinite(m_lm.coordinates()).all()


def test_audit6_wave14_security_recovery_and_cli(tmp_path):
    """Wave 14 regression: FIFO lockfiles, symlink stage/destination, autoencoder device/walks threads, np.int64 seeds, stopper memoryview, methods Decimal/Fraction, ManifoldAdam state validation."""
    from decimal import Decimal
    from fractions import Fraction
    import os
    import numpy as np
    from context import autoencoder, controls, export as cexport, methods as cmethods, recovery, stopper, walks
    from context.dataset import GraphEdges
    from context.graph import Graph
    from context.model import create_embedding
    from context.optim import ManifoldAdam

    # 1. FIFO lockfile rejected without deadlocking
    m = create_embedding(2, 2, geometry="euclidean")
    exp_fifo = tmp_path / "exp_fifo"
    exp_fifo.mkdir()
    os.mkfifo(exp_fifo / ".embedding.lock")
    with pytest.raises(ValueError):
        cexport.export_embedding(exp_fifo, m, [1, 2], ["a", "b"], epoch=1, write_tsv=False)

    # 2. controls.permute_embedding rejects str observed_ids
    exp_ok = tmp_path / "exp_ok"
    cexport.export_embedding(exp_ok, m, [1, 2], ["a", "b"], epoch=1, write_tsv=False)
    with pytest.raises(ValueError):
        controls.permute_embedding(exp_ok / "embedding.pt", tmp_path / "perm_out", observed_ids="12")

    # 3. autoencoder/walks/completed_records reject symlink stage/destination & bad device/threads, accept np.int64 seeds
    ecsv = tmp_path / "g.csv"
    ecsv.write_text("parent,child\na,b\nb,c\n")
    g = Graph.from_edge_table(ecsv, id_type="string", name="t")
    ds = GraphEdges(g.select("t"), directed=True)
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym"
    sym_dir.symlink_to(real_dir)
    for fn in (
        lambda: autoencoder.autoencoder_coordinates(ds, Args(training_method="autoencoder", geometry="euclidean", embedding_dim=2, epochs=1, device="cpu"), sym_dir),
        lambda: autoencoder.autoencoder_coordinates(ds, Args(training_method="autoencoder", geometry="euclidean", embedding_dim=2, epochs=1, device="meta"), real_dir),
        lambda: walks.walk_coordinates(ds, Args(training_method="walks", geometry="euclidean", embedding_dim=2, epochs=1, threads=0), real_dir),
        lambda: walks.walk_coordinates(ds, Args(training_method="walks", geometry="euclidean", embedding_dim=2, epochs=1, threads=1), sym_dir),
        lambda: recovery.completed_records(sym_dir, "id1"),
    ):
        with pytest.raises(ValueError):
            fn()

    ae_ok = tmp_path / "ae_ok"
    ae_ok.mkdir()
    w_ok = tmp_path / "w_ok"
    w_ok.mkdir()
    autoencoder.autoencoder_coordinates(ds, Args(training_method="autoencoder", geometry="euclidean", embedding_dim=np.int64(2), epochs=1, seed=np.int64(1), checkpoint_interval=np.int64(1), device="cpu"), ae_ok)
    walks.walk_coordinates(ds, Args(training_method="walks", geometry="euclidean", embedding_dim=np.int64(2), epochs=1, seed=np.int64(1), checkpoint_interval=np.int64(1), threads=np.int64(1)), w_ok)

    # 4. EarlyStopper rejects memoryview; resolve_method_config rejects Decimal/Fraction for int params
    with pytest.raises(ValueError):
        stopper.EarlyStopper().update(memoryview(b"1234"))
    for bad_int in (Decimal(24), Fraction(24, 1)):
        with pytest.raises(ValueError):
            cmethods.resolve_method_config(Args(training_method="walks", walk_length=bad_int))

    # 5. _validate_loaded_optimizer rejects malformed ManifoldAdam state
    pm = create_embedding(4, 4, geometry="product", block_slices=[(0, 2), (2, 4)],
                          block_geoms=["hyperbolic", "euclidean"], block_curvatures=[1.0, 0.0], block_weights=[1.0, 1.0])
    opt_ma = ManifoldAdam(pm.weight, geometry="product",
                          prod_spec=(pm.block_slices, pm.block_geoms, pm.block_curvatures, pm.block_weights), lr=0.01)
    opt_ma.load_state_dict({"state": {0: {"step": 1, "m_0": torch.zeros((4, 3)), "v_0": torch.zeros((4, 2))}},
                            "param_groups": [{"lr": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "params": [0]}]})
    with pytest.raises(ValueError):
        recovery._validate_loaded_optimizer(opt_ma)


def test_audit6_wave15_math_retrieval_eval_and_guards():
    """Wave 15 regression: _raw_ball_distance masked d_tiny backward, poincare_mobius_add exterior backward, _poincare_dist_np tiny margins, hyperbolic fast-path underflow, exact collision_rate across all decimals, complex fast_average_precision, sibling timedelta64 guards."""
    import math
    import numpy as np
    from context.eval import collision_rate, fast_average_precision, to_linear_features
    from context.loss import candidate_loss, safe_infonce_loss
    from context.model import (
        create_embedding,
        pairwise_distance,
        poincare_expmap,
        poincare_mobius_add,
        poincare_project,
    )
    from context.optim import ManifoldAdam, RowWiseSGD
    from context.retrieval import edge_index, rank_neighbors
    from context.sota import box_intersection, box_log_probability, cone_energy, disk_subsumption_margin, lorentz_cone_energy

    devices = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    for dev in devices:
        # 1. _raw_ball_distance backward finite for valid interior point
        a = torch.tensor([[1e36, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        b = torch.tensor([[1e17, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        d = pairwise_distance(a, b, curvature=1e-35, geometry="hyperbolic")
        d.sum().backward()
        assert torch.isfinite(d).all() and torch.isfinite(b.grad).all()

        # 2. poincare_mobius_add exterior near-antipodal backward finite
        x = torch.tensor([[1e20, 0.0]], dtype=torch.float32, device=dev, requires_grad=True)
        y = torch.tensor([[-1e20, 1.5e10]], dtype=torch.float32, device=dev, requires_grad=True)
        out = poincare_mobius_add(x, y, 1.0)
        out.sum().backward()
        assert torch.isfinite(out).all() and torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()

    # 3. _poincare_dist_np preserves open-ball margins in (0, 1e-15) consistently with single c=1.0
    pts_m = np.array([
        [0.1, 0.0],
        [0.0, math.sqrt(1.0 - 8.881784197001252e-16)],   # margin 8.88e-16 < 1e-15 (truly closer)
        [math.sqrt(1.0 - 1.1102230246251565e-16), 0.0],  # margin 2.22e-16 < 1e-15 (truly farther)
    ], dtype=np.float64)
    adj_m = edge_index([[0, 1]], 3)
    assert rank_neighbors(pts_m, adj_m, [0], curvature=1.0, geometry="hyperbolic")["mean_rank"] == 1.0
    assert rank_neighbors(pts_m * (2.0 ** 200), adj_m, [0], curvature=2.0 ** -400, geometry="hyperbolic")["mean_rank"] == 1.0
    assert rank_neighbors(pts_m * (2.0 ** -200), adj_m, [0], curvature=2.0 ** 400, geometry="hyperbolic")["mean_rank"] == 1.0
    assert rank_neighbors(pts_m, adj_m, [0], geometry="product", block_spec=([(0, 2)], ["hyperbolic"], [1.0], [1.0]))["mean_rank"] == 1.0

    # 4. _block_scores hyperbolic fast path avoids left * sqrt(c) underflow
    pts_u = np.array([[0.0, 0.0], [1e-280, 0.0], [1.5e-280, 0.0], [1e-270, 0.0]], dtype=np.float64)
    adj_u = edge_index([(0, 1), (1, 2)], 4)
    for c_u in (1e-101, 1e-100, 1e-90):
        r_u = rank_neighbors(pts_u, adj_u, np.array([0, 1]), curvature=c_u, geometry="hyperbolic")
        assert r_u["mean_rank"] == 1.0 and r_u["macro_average_precision"] == 1.0

    # 5. collision_rate exactness across [2^52/10^d, 2^53/10^d), near-half ties, >22, and negative <= -23
    assert collision_rate(torch.tensor([[450404998733.32336], [450404998733.3234]], dtype=torch.float64), decimals=4) == 1.0
    assert collision_rate(torch.tensor([[454863562364420.2], [454863562364420.25]], dtype=torch.float64), decimals=1) == 1.0
    a_v, b_v, c_v = 450359962737049.125, 450359962737049.0625, 450359962737049.0
    assert collision_rate(torch.tensor([[a_v], [b_v]], dtype=torch.float64), decimals=1) == 1.0
    assert collision_rate(torch.tensor([[b_v], [c_v]], dtype=torch.float64), decimals=1) == 0.0
    assert collision_rate(torch.tensor([[4.5040499873332336e-08], [4.504049987333234e-08]], dtype=torch.float64), decimals=23) == 1.0
    assert collision_rate(torch.tensor([[5e24], [1e25]], dtype=torch.float64), decimals=-25) == 1.0
    assert collision_rate(torch.tensor([[5e24], [0.0]], dtype=torch.float64), decimals=-25) == 0.0
    assert collision_rate(torch.tensor([[1.7e308], [1.0e308]], dtype=torch.float64), decimals=-308) == 0.0
    assert collision_rate(torch.tensor([[1.7e308], [1.75e308]], dtype=torch.float64), decimals=-308) == 1.0

    # 6. fast_average_precision complex y_score & sibling np.timedelta64(1) scalar guards
    with pytest.raises(ValueError):
        fast_average_precision(torch.tensor([1, 0]), torch.tensor([1 + 1j, 2 + 0j]))
    td1 = np.timedelta64(1)
    p = torch.nn.Parameter(torch.randn(4, 4))
    m_e = create_embedding(4, 2, geometry="euclidean")
    for fn in (
        lambda: ManifoldAdam(p, lr=td1),
        lambda: ManifoldAdam(p, betas=(td1, 0.999)),
        lambda: ManifoldAdam(p, eps=td1),
        lambda: ManifoldAdam(p, euc_block_scale=td1),
        lambda: ManifoldAdam(p, clip_grad_norm=td1),
        lambda: ManifoldAdam(p, max_poincare_scaled=td1),
        lambda: ManifoldAdam(p, root_idx=td1),
        lambda: RowWiseSGD(m_e, lr=td1),
        lambda: safe_infonce_loss(torch.randn(4, 3), td1),
        lambda: candidate_loss(torch.randn(4, 3), td1),
        lambda: poincare_project(torch.zeros((2, 2)), 1.0, max_scaled=td1),
        lambda: poincare_expmap(torch.zeros((2, 2)), torch.zeros((2, 2)), 1.0, step_scale=td1),
        lambda: disk_subsumption_margin(torch.ones((2, 3)), torch.ones((2, 3)), "euclidean", distance_scale=td1),
        lambda: box_intersection(torch.zeros((2, 2)), torch.ones((2, 2)), torch.zeros((2, 2)), torch.ones((2, 2)), beta=td1),
        lambda: box_log_probability(torch.zeros((2, 2)), torch.ones((2, 2)), torch.zeros((2, 2)), torch.ones((2, 2)), temp=td1),
        lambda: cone_energy(torch.zeros((2, 2)), torch.zeros((2, 2)), 1.0, aperture=td1),
        lambda: lorentz_cone_energy(torch.zeros((2, 2)), torch.zeros((2, 2)), 1.0, aperture=td1),
        lambda: to_linear_features(torch.zeros((2, 2)), "euclidean", metadata={"distance_scale": td1}),
    ):
        with pytest.raises(ValueError):
            fn()


def test_audit6_wave15_io_unwrapping_plp_and_classical(tmp_path):
    """Wave 15 regression: temporal/bytes/memoryview unwrapping in export/graph/relations/hierarchy/taxonomy, Graph._from_taxonomy M8[ns], GraphEdges strict edge dtype, PLP pl.Object/non-iterable/memoryview, Fraction in select_taxonomy, table_taxonomy root, save_checkpoint/export_embedding guards, fit_classical embedding_dim."""
    from fractions import Fraction
    from types import SimpleNamespace
    import numpy as np
    import polars as pl
    import rustworkx as rx
    from context import classical, export as cexport, hierarchy, plp, relations
    from context.dataset import GraphEdges
    from context.graph import Graph
    from context.model import create_embedding

    m = create_embedding(2, 4, "euclidean", None, None, 1.0)
    # 1. export_embedding & save_checkpoint guards
    for bad_ids in (np.array([10, 20], dtype="m8[ns]"), np.array([10, 20], dtype="M8[ns]"),
                    b"ab", bytearray(b"ab"), memoryview(b"ab"), "ab"):
        with pytest.raises(ValueError):
            cexport.export_embedding(tmp_path / "ex_bad", m, bad_ids, ["a", "b"], 1, write_tsv=False)
    for bad_labels in (123, "ab", b"ab", memoryview(b"ab"), np.array("a")):
        with pytest.raises(ValueError):
            cexport.export_embedding(tmp_path / "ex_bad_lbl", m, [1, 2], bad_labels, 1, write_tsv=False)
    for bad_losses in (torch.tensor(1.0), np.array(1.0), torch.tensor([[1.0]])):
        with pytest.raises(ValueError):
            cexport.save_checkpoint(tmp_path / "ck_bad.pt", m, Args(), 1, bad_losses)

    # 2. Graph._unwrap_id_sequence & Graph._from_taxonomy M8[ns]
    g = Graph(pl.DataFrame({"parent": [1, 97], "child": [2, 98], "relation": ["r", "r"]}))
    assert list(g.ancestral_subgraph(np.array([2], dtype="m8[ns]")).nodes()) == []
    for bad_seq in (b"b", bytearray(b"b"), memoryview(b"b"), "b"):
        with pytest.raises(ValueError):
            g.selective_subgraph(bad_seq)
    arr_ns = np.array([1, 2, 3], dtype="M8[ns]")
    tbl_ns, ret_ns, summ_ns = hierarchy.select_taxonomy(arr_ns, arr_ns[:1], arr_ns[1:2], None, None, "all")
    g_ns = Graph._from_taxonomy(tbl_ns, ret_ns, summ_ns, "ancestral")
    assert g_ns.full_graph.num_nodes() == 3 and g_ns.full_graph.num_edges() == 1
    assert len(g_ns.ancestral_subgraph(np.array([2], dtype="M8[ns]")).nodes()) == 2

    # 3. relations._unwrap_1d_ids rejects temporal & bytes/str/memoryview
    rcsv = tmp_path / "rel.csv"
    rcsv.write_text("source,relation,target\n1,assoc,2\n97,assoc,98\n")
    for bad_cids in (np.array([1, 2], dtype="m8[ns]"), b"ab", bytearray(b"ab"), memoryview(b"ab"), "12"):
        with pytest.raises(ValueError):
            relations.load_extra_relationships(rcsv, bad_cids)

    # 4. GraphEdges strict edge dtype & unhashable nodes
    rg = rx.PyDiGraph()
    rg.add_nodes_from([10, 20, 30])
    rg.add_edge(0, 1, "r")
    ds = GraphEdges(rg)
    for bad_edges in (np.array([[False, True]]), np.array([[0.5, 1.9]]),
                      np.array([[np.timedelta64(0, "D"), np.timedelta64(1, "D")]])):
        with pytest.raises(ValueError):
            ds.with_training_edges(bad_edges)
    rg_bad = rx.PyDiGraph()
    rg_bad.add_nodes_from([[1], [2]])
    with pytest.raises(ValueError):
        GraphEdges(rg_bad)

    # 5. PLP pl.Object columns, non-iterable data, memoryview analysis_ids
    assert plp.extract_plp_concepts({"conceptId": np.array([10, 20], dtype=object)}) == [10, 20]
    assert plp.extract_plp_concepts(
        {"conceptId": np.array([10, 20], dtype=object), "analysisId": np.array([1, 2], dtype=object)},
        analysis_ids=[1],
    ) == [10]
    with pytest.raises(ValueError):
        plp.extract_plp_concepts(123)
    with pytest.raises(ValueError):
        plp.extract_plp_concepts({"conceptId": [10, 20], "analysisId": [49, 12]}, analysis_ids=memoryview(b"12"))

    # 6. hierarchy nested 0-D bool/temporal, Fraction consistency, table_taxonomy root, memoryview seeds
    def _box0d(val):
        a = np.empty((), dtype=object)
        a[()] = val
        return a

    for bad_int_id in (_box0d(np.array(True)), _box0d(torch.tensor(True)), _box0d(_box0d(np.timedelta64(5, "ns")))):
        with pytest.raises(ValueError):
            hierarchy.integer_id(bad_int_id)
    v_fr = np.array([1, Fraction(3, 2)], dtype=object)
    _, ret_fr, _ = hierarchy.select_taxonomy(v_fr, np.array([1], dtype=object), np.array([Fraction(3, 2)], dtype=object), None, Fraction(3, 2), "subtree")
    assert len(ret_fr) == 1
    ecsv = tmp_path / "e_str.csv"
    ecsv.write_text("parent,child\nTrue,x\n")
    with pytest.raises(ValueError):
        hierarchy.table_taxonomy(ecsv, id_type="string", root=True, scope="subtree")
    with pytest.raises(ValueError):
        hierarchy.select_taxonomy(np.array([1, 2]), [1], [2], memoryview(b"\x01\x02"), None, "seeds")

    # 7. fit_classical validates embedding_dim directly
    for bad_dim in (0, -1, True, np.timedelta64(4, "D")):
        ns = SimpleNamespace(
            training_method="fastrp", geometry="euclidean", device="cpu", embedding_dim=bad_dim,
            seed=1, curvature=0.05, euclidean_root="fixed", euclidean_distance_scale=1.0,
            batch_size=32, negative_samples=5, directed=False, method_params=None,
        )
        with pytest.raises(ValueError):
            classical.fit_classical(ds, ns, 0, None)


def test_audit6_wave15_walks_methods_recovery_stopper_refit(tmp_path):
    """Wave 15 regression: WalkCorpus np.int32 seed overflow deadlock, walk.model.* sidecar FIFO/symlink guard, missing graph_id ValueError, methods Decimal/Fraction/nested-0d, save_progress symlink/str, stopper nested-0d, refit_selected partial namespace."""
    from decimal import Decimal
    from fractions import Fraction
    import os
    from types import SimpleNamespace
    import numpy as np
    import rustworkx as rx
    from context import methods as cmethods, recovery, refit, stopper, train as ctrain, walks
    from context.dataset import GraphEdges
    from context.graph import Graph
    from context.model import create_embedding

    # 1. WalkCorpus np.int32(2**31-1) & np.uint32(2**32-1) fresh-epoch seed overflow fixed
    rg = rx.PyDiGraph()
    ns = [rg.add_node(f"n{i}") for i in range(5)]
    for i in range(4):
        rg.add_edge(ns[i], ns[i + 1], None)
    ds = GraphEdges(rg, directed=False)
    for seed_v in (np.int32((1 << 31) - 1), np.uint32((1 << 32) - 1)):
        st = tmp_path / f"w_{type(seed_v).__name__}"
        st.mkdir()
        a_w = Args(training_method="deepwalk", geometry="euclidean", embedding_dim=4,
                   walk_epochs=2, walks_per_node=2, walk_length=4, walk_window=2,
                   walk_fresh_epochs=True, seed=seed_v, threads=1)
        coords, _ = walks.walk_coordinates(ds, a_w, st)
        assert coords.shape == (5, 4) and np.isfinite(coords).all()

    # 2. walk.model.* sidecar FIFO & symlink rejected before Word2Vec.load
    for kind in ("fifo", "symlink"):
        st = tmp_path / f"w_sidecar_{kind}"
        st.mkdir()
        (st / "walk.model").write_bytes(b"placeholder")
        sc = st / "walk.model.wv.vectors.npy"
        if kind == "fifo":
            os.mkfifo(sc)
        else:
            ext = tmp_path / "ext_vec.npy"
            ext.write_bytes(b"x")
            sc.symlink_to(ext)
        with pytest.raises(ValueError):
            walks.walk_coordinates(ds, Args(training_method="deepwalk", geometry="euclidean", embedding_dim=4, walk_epochs=1, threads=1), st)

    # 3. train() missing graph_id raises ValueError (not KeyError)
    ecsv = tmp_path / "g.csv"
    ecsv.write_text("parent,child\na,b\nb,c\n")
    gp = tmp_path / "g.pkl"
    Graph.from_edge_table(ecsv, id_type="string", name="t").save(gp)
    with pytest.raises(ValueError, match="graph_id"):
        ctrain.train(Args(graph_file=str(gp), output_directory=str(tmp_path / "out"), experiment_id="e1", graph_id="missing", epochs=1))

    # 4. methods.py Decimal('sNaN'), Decimal('0.5')/Fraction(1,2) for float defaults, and nested 0-D tensor
    def _box0d(val):
        a = np.empty((), dtype=object)
        a[()] = val
        return a

    for bad_dec in (Decimal("sNaN"), Decimal("0.5"), Fraction(1, 2), _box0d(torch.tensor([0.5, 0.6]))):
        with pytest.raises(ValueError):
            cmethods.resolve_method_config(Args(training_method="ancestor", ancestor_decay=bad_dec))

    # 5. recovery.save_progress rejects symlink stage and accepts str stage
    real_st = tmp_path / "real_st"
    real_st.mkdir()
    (real_st / "identity").write_text("id1")
    sym_st = tmp_path / "sym_st"
    sym_st.symlink_to(real_st)
    m_e = create_embedding(3, 2, geometry="euclidean")
    opt_e = torch.optim.SGD([m_e.coordinates()], lr=0.1)
    sched_e = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_e)
    gen_e = torch.Generator().manual_seed(1)
    rng_e = np.random.default_rng(1)
    with pytest.raises(ValueError):
        recovery.save_progress(sym_st, m_e, opt_e, gen_e, rng_e, sched_e, stopper.EarlyStopper(2), {"epoch": 1})
    recovery.save_progress(str(real_st), m_e, opt_e, gen_e, rng_e, sched_e, stopper.EarlyStopper(2), {"epoch": 1})
    assert (real_st / "progress.pt").is_file()

    # 6. EarlyStopper rejects doubly-nested 0-D object array holding bool/str/torch.bool
    es = stopper.EarlyStopper(2)
    for bad_loss in (_box0d(_box0d(True)), _box0d(_box0d("1.5")), _box0d(_box0d(torch.tensor(True)))):
        with pytest.raises(ValueError):
            es.update(bad_loss)

    # 7. refit_selected handles partial SimpleNamespace without AttributeError
    with pytest.raises(ValueError, match="Selection summary"):
        refit.refit_selected(tmp_path / "nonexistent_sel", SimpleNamespace(output_directory=str(tmp_path / "rf_out"), experiment_id="rf1"))



















