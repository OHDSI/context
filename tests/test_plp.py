import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import duckdb
import polars as pl
import pytest

from context.graph import Graph
from context.plp import extract_plp_concepts, write_plp_concepts


FIXTURES = Path(__file__).parent / "fixtures" / "andromeda"


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_upstream_saved_plp_folder_archive_and_renamed_database(tmp_path, engine):
    archive = FIXTURES / f"{engine}.zip"
    folder = tmp_path / "saved PLP"
    folder.mkdir()
    shutil.copyfile(archive, folder / "covariates")
    with ZipFile(archive) as saved:
        database_member, = (m for m in saved.namelist() if m.endswith("." + engine))
        extracted = tmp_path / "renamed without extension"
        extracted.write_bytes(saved.read(database_member))
    for source in (folder, archive, extracted):
        assert extract_plp_concepts(source) == [12, 77, 900]
        assert extract_plp_concepts(source, [101, 102], 444) == [12, 77, 444]
        assert extract_plp_concepts(source, [101], 77) == [77]
        with pytest.raises(ValueError, match="no mapped"):
            extract_plp_concepts(source, [], 444)
    assert extract_plp_concepts(archive, range(103, 1000)) == [900]


def test_cli_reads_mixed_andromeda_generations_without_r(tmp_path):
    folder = tmp_path / "saved"
    folder.mkdir()
    shutil.copyfile(FIXTURES / "sqlite.zip", folder / "covariates")
    output = tmp_path / "results" / "seeds.csv"
    env = {**os.environ, "PATH": str(tmp_path / "no-executables"), "R_HOME": str(tmp_path / "absent-R")}
    command = [sys.executable, "-m", "context.plp", folder, FIXTURES / "duckdb.zip",
               "--output", output, "--analysis-ids", "101", "102", "--root-concept-id", "444"]
    subprocess.run(command, env=env, check=True, capture_output=True)
    assert output.read_bytes() == b"conceptId\n12\n77\n444\n"
    edges = tmp_path / "edges.csv"
    edges.write_text("parent,child\n1,12\n1,77\n1,444\n1,900\n")
    graph = Graph.from_edge_table(edges, seeds=output, id_type="integer", scope="seeds")
    assert set(graph.full_graph.nodes()) == {1, 12, 77, 444}
    previous = output.read_bytes()
    failed = subprocess.run(command + ["--analysis-ids", "987"], env=env, capture_output=True, text=True)
    assert failed.returncode and "no mapped" in failed.stderr and output.read_bytes() == previous
    with pytest.raises(ValueError, match="differ"):
        write_plp_concepts(folder, folder / "covariates")


def test_native_plp_tables_and_existing_graph_api(tmp_path):
    frame = pl.DataFrame({"conceptId": ["77", "77", "12", "0", None], "analysisId": [1, 2, 2, 1, 1]})
    nested = {"covariateData": {"covariateRef": frame.with_columns(pl.col("conceptId").cast(pl.Categorical)).lazy()}}
    assert extract_plp_concepts(nested, 1) == [77]
    assert extract_plp_concepts(frame.with_columns(pl.col("analysisId").cast(pl.String)), 2) == [12, 77]
    assert write_plp_concepts(frame, tmp_path / "chosen.csv", [1], 444) == [77, 444]
    sources = (i for i in [frame, FIXTURES / "duckdb.zip"])
    assert Graph.get_concept_set(sources, tmp_path, analysis_ids=[2, 103]) == [12, 77, 900]
    assert (tmp_path / "concept_ids.csv").read_text() == "conceptId\n12\n77\n900\n"
    graph = Graph(pl.DataFrame({"parent": [1, 1], "child": [12, 77], "value": [1, 1]}))
    assert set(graph.ancestral_subgraph_from_plp_data(nested, analysis_ids=[1]).nodes()) == {1, 77}


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_connection_filter_validation_exact_ids_and_caller_ownership(engine):
    connection = sqlite3.connect(":memory:") if engine == "sqlite" else duckdb.connect()
    try:
        connection.execute("CREATE TEMP TABLE covariateRef(conceptId VARCHAR, analysisId INTEGER)")
        rows = [("9007199254740993", 1), ("20.00", 1), (None, 1), ("0", 1), ("7.5", 2), ("NaN", 3), ("51", 700)]
        connection.executemany("INSERT INTO covariateRef VALUES (?, ?)", rows)
        assert extract_plp_concepts(connection, [1]) == [20, 9007199254740993]
        assert extract_plp_concepts(connection, range(100, 800)) == [51]
        for analysis in (2, 3):
            with pytest.raises(ValueError, match="conceptId"):
                extract_plp_concepts(connection, [analysis])
        assert connection.execute("SELECT COUNT(*) FROM covariateRef").fetchone()[0] == 7
    finally:
        connection.close()


def test_explicit_recent_duckdb_storage(tmp_path):
    database = tmp_path / "modern.duckdb"
    connection = duckdb.connect(str(database), config={"storage_compatibility_version": "v1.5.0"})
    try:
        connection.execute("CREATE TABLE covariateRef AS SELECT 22 AS conceptId")
    finally:
        connection.close()
    assert extract_plp_concepts(database) == [22]
    with pytest.raises(ValueError, match="analysisId"):
        extract_plp_concepts(database, [101])


@pytest.mark.parametrize("root", [0, -1, 2.5, True, float("inf"), float("nan")])
def test_invalid_root_does_not_create_output(tmp_path, root):
    with pytest.raises(ValueError, match="root concept ID"):
        write_plp_concepts(FIXTURES / "sqlite.zip", tmp_path / "ids.csv", root_concept_id=root)
    assert not (tmp_path / "ids.csv").exists()


def test_invalid_dictionary_is_atomic_and_ambiguous_archive_is_rejected(tmp_path):
    valid = {"conceptId": [8, None, 0]}
    invalid = {"conceptId": [99, -1]}
    with pytest.raises(ValueError, match="conceptId"):
        extract_plp_concepts([valid, invalid])
    with pytest.warns(RuntimeWarning, match="Skipping"):
        assert extract_plp_concepts([valid, invalid], allow_partial=True) == [8]
    with pytest.raises(ValueError, match="no mapped"):
        extract_plp_concepts({"conceptId": [None, 0]}, root_concept_id=8)
    with pytest.raises(ValueError, match="requires conceptId"):
        extract_plp_concepts({"covariateId": [8]})
    with pytest.raises(ValueError, match="analysisId"):
        extract_plp_concepts(valid, [2])
    ambiguous = tmp_path / "covariates"
    with ZipFile(ambiguous, "w") as archive:
        archive.writestr("first.sqlite", b"placeholder")
        archive.writestr("second.duckdb", b"placeholder")
    with pytest.raises(ValueError, match="exactly one"):
        extract_plp_concepts(tmp_path)
