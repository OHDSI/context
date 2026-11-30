import json
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
import torch

from context.export import load_embedding
from context.graph import Graph
from context.panel import prepare
from context.args import Args
from examples import example_parameter_search


@pytest.fixture
def tables(tmp_path):
    edges, nodes = tmp_path / "edges.tsv", tmp_path / "nodes.csv"
    edges.write_text("parent\tchild\n001\tF\n001\tB\nF\tleaf\nB\tleaf\nF\tleaf\n1\tx\n")
    nodes.write_text('id,label\n001,"Arts, general"\n1,Science\nF,Film\nB,Books\nleaf,Film books\nx,Optics\nZ,Isolated\n')
    return edges, nodes


def test_text_taxonomy_paths_preserve_all_parents_ids_and_isolates(tables, tmp_path):
    edges, nodes = tables
    graph = Graph.from_edge_table(edges, nodes)
    assert set(graph.full_graph.nodes()) == {"001", "1", "F", "B", "leaf", "x", "Z"}
    assert (graph.extraction["edges"], graph.extraction["roots"], graph.extraction["isolated_nodes"]) == (5, 3, 1)
    seed_file = tmp_path / "chosen.csv"
    seed_file.write_text("id\nleaf\nx\n")
    across = Graph.from_edge_table(edges, nodes, seeds=seed_file)
    assert set(across.full_graph.nodes()) == {"001", "1", "F", "B", "leaf", "x"}
    rooted = Graph.from_edge_table(edges, nodes, seeds=seed_file, root="001")
    assert set(rooted.full_graph.nodes()) == {"001", "F", "B", "leaf"}
    assert rooted.extraction["multiple_parent_nodes"] == 1 and rooted.extraction["excluded_outside_root"] == 1
    path = tmp_path / "saved.pkl"
    rooted.save(path)
    assert Graph.load(path).display_labels["001"] == "Arts, general"
    edges.write_text("parent\tchild\nF\tB\nB\tF\n")
    with pytest.raises(ValueError, match="Cycle"):
        Graph.from_edge_table(edges)


def test_integer_table_preserves_zero_and_negative_ids(tmp_path):
    edges = tmp_path / "edges.csv"
    edges.write_text("parent,child\n0,-5\n-5,9\n")
    seeds = tmp_path / "seeds.csv"
    seeds.write_text("id\n-5\n")
    graph = Graph.from_edge_table(edges, id_type="integer", seeds=seeds)
    assert set(graph.full_graph.nodes()) == {0, -5}
    assert graph.extraction["covered"] == 1


def test_node_only_taxonomy_and_invalid_edge_inputs(tmp_path):
    edges, nodes = tmp_path / "edges.csv", tmp_path / "nodes.csv"
    edges.write_text("parent,child\n")
    nodes.write_text("id\nstandalone\n")
    graph = Graph.from_edge_table(edges, nodes)
    assert list(graph.full_graph.nodes()) == ["standalone"] and graph.extraction["isolated_nodes"] == 1
    edges.write_text("parent,child\nA,\n")
    with pytest.raises(ValueError, match="nonempty"):
        Graph.from_edge_table(edges)
    edges.write_text("source,target\nA,B\n")
    with pytest.raises(ValueError, match="parent, child"):
        Graph.from_edge_table(edges)


def test_shared_cli_handles_string_root_and_custom_checkpoint(tables, tmp_path):
    edges, nodes = tables
    command = [sys.executable, "-m", "context", "--edges", str(edges), "--nodes", str(nodes), "--root", "001",
               "--geometry", "both", "--output_directory", str(tmp_path), "--experiment_id", "paired",
               "--model_file", "model.pth", "--epochs", "2", "--burn_in", "false", "--eval_interval", "1",
               "--threads", "1", "--embedding_dim", "3", "--negative_samples", "2", "--learning_rate", ".1"]
    subprocess.run(command, check=True)
    for folder in (tmp_path / "paired", tmp_path / "paired/euclidean"):
        payload = load_embedding(folder / "embedding.pt")
        ids = payload["concept_ids"]
        assert ids[payload["root_index"]] == "001" and not torch.any(payload["embeddings"][payload["root_index"]])
        fit = json.loads((folder / "training.json").read_text())
        assert all((folder / name).is_file() for name in fit["output_sha256"])
        assert list((folder / "models").glob("*.pth")) and list((folder / "eval_models").glob("*.pth"))
        rows = pl.read_csv(folder / "labels.tsv", has_header=False, separator="\t").to_series().to_list()
        assert rows[ids.index("001")] == "Arts, general"
    subprocess.run(command + ["--resume", "true"], check=True)


def test_parameter_grid_reuses_graph_built_from_edges(tables, tmp_path, monkeypatch):
    edges, nodes = tables
    args = Args(edges=str(edges), nodes=str(nodes), root_node_label="001", geometry="euclidean", threads=1,
                output_directory=str(tmp_path), experiment_id="grid", epochs=1, burn_in=False, eval_interval=1)
    monkeypatch.setattr(example_parameter_search.simple_parsing, "parse", lambda _: args)
    monkeypatch.setattr(example_parameter_search, "product", lambda *axes: [(False, 2, 3, 0)])
    example_parameter_search.main()
    output = tmp_path / "grid_000/euclidean/embedding.pt"
    assert load_embedding(output)["concept_ids"].count("001") == 1
    monkeypatch.setattr(example_parameter_search, "train", lambda *_: pytest.fail("Completed grid arm was refitted"))
    example_parameter_search.main()


def test_default_panel_handles_a_forest_without_a_universal_root(tmp_path):
    pytest.importorskip("gensim")
    edges = tmp_path / "tree.csv"
    edges.write_text("parent,child\nA,B\nA,C\nX,Y\n")
    out = tmp_path / "panel"
    result = prepare(output=out, edges=edges)
    assert len(result["representations"]) == 14 and len(result["controls"]) == 4
    sources = {}
    for row in result["representations"] + result["controls"]:
        path = out / row["path"]
        payload = load_embedding(path)
        assert set(payload["concept_ids"]) == {"A", "B", "C", "X", "Y"}
        assert payload["graph_root_index"] is None and payload["root_index"] is None
        pair = (row["arm"], row["geometry"])
        if "matching" in row:
            permutation = np.load(path.with_name("permutation.npy"))
            assert torch.equal(sources[pair][permutation], payload["embeddings"])
        else:
            sources[pair] = payload["embeddings"]
    assert prepare(None, None, out, edges=edges) == result
    edges.write_text(edges.read_text() + "X,Z\n")
    with pytest.raises(ValueError, match="Graph inputs changed"):
        prepare(None, None, out, edges=edges)


def test_custom_omop_vocabulary_relationship_direction_and_names(tmp_path):
    (tmp_path / "CONCEPT.csv").write_text("concept_id\tconcept_name\tvocabulary_id\tstandard_concept\tinvalid_reason\n"
                                         "10\tTopics\tTopicsV\tS\t\n20\tArt\tTopicsV\tC\t\n30\tFilm\tTopicsV\tS\t\n90\tOther\tOtherV\tS\t\n")
    (tmp_path / "CONCEPT_RELATIONSHIP.csv").write_text("concept_id_1\tconcept_id_2\trelationship_id\tinvalid_reason\n"
                                                      "10\t20\tGroups\t\n20\t30\tGroups\t\n10\t90\tGroups\t\n10\t30\tOther\t\n")
    spec = tmp_path / "template.json"
    spec.write_text(json.dumps({"schema": "context-representation-panel/1", "shared": {"eval_interval": 0},
                                "arms": [{"name": "id", "settings": {"training_method": "random", "geometry": "euclidean"}}],
                                "permutations": [{"arm": "id", "matching": "none", "seed": 4}]}))
    with pytest.raises(ValueError, match="vocabulary_id"):
        prepare(spec, None, tmp_path / "ambiguous", vocabulary=tmp_path)
    out = tmp_path / "typed"
    record = prepare(spec, None, out, vocabulary=tmp_path, vocabulary_id="TopicsV", relationship_id="Groups",
                     relationship_direction="parent_to_child", root=10)
    graph = Graph.load(out / "taxonomy.pkl").full_graph
    assert {(graph[a], graph[b]) for a, b in graph.edge_list()} == {(10, 20), (20, 30)}
    assert record["taxonomy"]["vocabulary_id"] == "TopicsV"
    for row in record["representations"] + record["controls"]:
        path = out / row["path"]
        ids = load_embedding(path)["concept_ids"].tolist()
        labels = path.with_name("labels.tsv").read_text().splitlines()
        assert dict(zip(ids, labels)) == {10: "Topics", 20: "Art", 30: "Film"}
