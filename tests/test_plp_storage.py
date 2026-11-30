import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import duckdb
import polars as pl
import pytest

from context.plp import extract_plp_concepts, write_plp_concepts


def connect(engine, path=":memory:"):
    return sqlite3.connect(str(path)) if engine == "sqlite" else duckdb.connect(str(path))


@pytest.mark.parametrize("storage", ["sqlite", "duckdb", "duckdb-enum", "polars"])
def test_text_analysis_filters_keep_exact_labels(storage):
    rows = [(10, "102"), (11, "0102"), (12, "unclassified"), (13, None), (14, "102.0")]
    if storage == "polars":
        table = pl.DataFrame(rows, orient="row", schema=["conceptId", "analysisId"])
        assert extract_plp_concepts(table, 102) == [10]
        return
    with closing(connect(storage)) as database:
        column_type = "VARCHAR"
        if storage == "duckdb-enum":
            database.execute("CREATE TYPE label AS ENUM ('102', '0102', 'unclassified', '102.0')")
            column_type = "label"
        database.execute(f"CREATE TABLE covariateRef(conceptId INTEGER, analysisId {column_type})")
        database.executemany("INSERT INTO covariateRef VALUES (?, ?)", rows)
        assert extract_plp_concepts(database, 102) == [10]
        assert extract_plp_concepts(database, [102, 999]) == [10]


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_csv_cannot_replace_open_main_or_attached_database(tmp_path, engine):
    main = tmp_path / f"main.{engine}"
    other = tmp_path / f"other.{engine}"
    with closing(connect(engine, main)) as database:
        database.execute("CREATE TABLE covariateRef(conceptId INTEGER)")
        database.execute("INSERT INTO covariateRef VALUES (21)")
        database.commit()
        attached_path = str(other).replace("'", "''")
        database.execute(f"ATTACH DATABASE '{attached_path}' AS extra")
        database.execute("CREATE TABLE extra.dictionaryEntry(id INTEGER)")
        database.commit()
        for original in (main, other):
            before = original.read_bytes()
            with pytest.raises(ValueError, match="Output must differ"):
                write_plp_concepts(database, original, allow_partial=True)
            assert original.read_bytes() == before
        assert write_plp_concepts(database, tmp_path / "seeds.csv") == [21]
        assert database.execute("SELECT conceptId FROM covariateRef").fetchall() == [(21,)]


def test_saved_plp_companions_and_input_alias_are_preserved(tmp_path):
    fixture = Path(__file__).parent / "fixtures/andromeda/sqlite.zip"
    archive = tmp_path / "covariates"
    shutil.copyfile(fixture, archive)
    companion = tmp_path / "outcomes.rds"
    companion.write_bytes(b"original PLP component")
    alias = tmp_path / "alias.csv"
    alias.hardlink_to(archive)
    for source in (tmp_path, archive):
        for target in (companion, alias):
            with pytest.raises(ValueError, match="Output must differ"):
                write_plp_concepts(source, target)
    assert companion.read_bytes() == b"original PLP component"
    assert alias.samefile(archive) and archive.read_bytes() == fixture.read_bytes()
    output = tmp_path / "seeds.csv"
    output.write_text("previous CSV")
    assert write_plp_concepts(tmp_path, output) == [12, 77, 900]
    assert output.read_bytes() == b"conceptId\n12\n77\n900\n"


def test_custom_sqlite_row_factory_and_uncommitted_dictionary(tmp_path):
    def named_row(cursor, row):
        return {field[0]: value for field, value in zip(cursor.description, row)}

    with closing(sqlite3.connect(tmp_path / "dictionary.sqlite")) as database:
        database.row_factory = named_row
        database.text_factory = bytes
        database.execute("CREATE TEMP TABLE covariateRef(conceptId INTEGER, analysisId INTEGER)")
        database.execute("INSERT INTO covariateRef VALUES (32, 7)")
        assert database.in_transaction
        destination = tmp_path / "seeds.csv"
        destination.write_text("previous CSV")
        assert write_plp_concepts(database, destination, analysis_ids=[7]) == [32]
        assert database.row_factory is named_row and database.in_transaction
        assert database.execute("SELECT conceptId FROM covariateRef").fetchone() == {"conceptId": 32}
        database.rollback()
        assert database.execute("SELECT * FROM covariateRef").fetchall() == []


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_multi_batch_partial_read_never_publishes_an_incomplete_source(tmp_path, engine):
    with closing(connect(engine)) as database:
        database.execute("CREATE TABLE covariateRef(conceptId BIGINT, analysisId INTEGER)")
        if engine == "sqlite":
            database.executemany("INSERT INTO covariateRef VALUES (?, 1)", ((i,) for i in range(1, 4201)))
        else:
            database.execute("INSERT INTO covariateRef SELECT i, 1 FROM range(1, 4201) t(i)")
        database.execute("INSERT INTO covariateRef VALUES (-42, 700)")
        valid = {"conceptId": [9000], "analysisId": [1]}
        output = tmp_path / "seeds.csv"
        output.write_bytes(b"existing CSV")
        assert extract_plp_concepts(database, 1) == list(range(1, 4201))
        with pytest.raises(ValueError, match="conceptId"):
            write_plp_concepts([valid, database], output, analysis_ids=range(1, 710))
        assert output.read_bytes() == b"existing CSV"
        with pytest.warns(RuntimeWarning, match="Skipping"):
            assert write_plp_concepts([valid, database], output, range(1, 710), allow_partial=True) == [9000]
        assert output.read_bytes() == b"conceptId\n9000\n"


@pytest.mark.parametrize("engine", ["sqlite", "duckdb"])
def test_numeric_analysis_filters_and_closed_partial_source(tmp_path, engine):
    with closing(connect(engine)) as database:
        database.execute("CREATE TABLE covariateRef(conceptId BIGINT, analysisId SMALLINT)")
        database.execute("INSERT INTO covariateRef VALUES (9007199254740993, 12)")
        with pytest.raises(ValueError, match="no mapped"):
            extract_plp_concepts(database, 2**63 - 1)
        assert extract_plp_concepts(database, [12, 2**63 - 1]) == [9007199254740993]
    valid = {"conceptId": [42]}
    output = tmp_path / "seeds.csv"
    output.write_bytes(b"existing CSV")
    with pytest.raises(ValueError, match="PLP"):
        write_plp_concepts([valid, database], output)
    assert output.read_bytes() == b"existing CSV"
    with pytest.warns(RuntimeWarning, match="Skipping"):
        assert write_plp_concepts([valid, database], output, allow_partial=True) == [42]
    other_database = tmp_path / f"original.{engine}"
    with closing(connect(engine, other_database)) as other:
        other.execute("CREATE TABLE preserved(value INTEGER)")
        other.commit()
    original = other_database.read_bytes()
    with pytest.raises(ValueError, match="inspect"):
        write_plp_concepts([valid, database], other_database, allow_partial=True)
    assert other_database.read_bytes() == original


def test_interrupted_csv_publication_keeps_previous_output(tmp_path, monkeypatch):
    output = tmp_path / "seeds.csv"
    output.write_bytes(b"existing CSV")

    def unavailable(self, target):
        raise PermissionError("Destination is busy")

    monkeypatch.setattr(Path, "replace", unavailable)
    with pytest.raises(PermissionError, match="busy"):
        write_plp_concepts({"conceptId": [10, 22]}, output)
    assert output.read_bytes() == b"existing CSV" and list(tmp_path.iterdir()) == [output]
