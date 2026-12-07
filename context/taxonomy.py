from decimal import Decimal
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np
import polars as pl

from context.hierarchy import integer_id, select_taxonomy

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _scan(path):
    return pl.scan_csv(Path(path), separator="\t", quote_char=None, infer_schema_length=0)


def _collect_streaming(frame):
    try:
        return frame.collect(engine="streaming")
    except (TypeError, ValueError):
        return frame.collect(streaming=True)


def omop_taxonomy(concept_file, relationship_file, concept_ids, root, scope, vocabulary_id=None,
                  relationship_id="Is a", relationship_direction="child_to_parent", concept_policy="active"):
    if concept_policy not in ("standard", "active"):
        raise ValueError("concept_policy must be standard or active")
    if relationship_direction not in ("child_to_parent", "parent_to_child"):
        raise ValueError("Choose the direction of the OMOP relationship")
    active = pl.col("invalid_reason").fill_null("") == ""
    concepts = _scan(concept_file).filter(active)
    if root is not None:
        root = integer_id(root)
    if not vocabulary_id:
        candidates = concepts if root is None else concepts.filter(
            pl.col("concept_id").str.strip_chars().cast(pl.Int64, strict=False) == root
        )
        try:
            vocabularies = candidates.select("vocabulary_id").drop_nulls().unique().collect()["vocabulary_id"].to_list()
        except pl.exceptions.PolarsError as error:
            raise ValueError(f"Could not read OMOP concepts from {concept_file}: {error}") from error
        if len(vocabularies) != 1:
            raise ValueError("Specify vocabulary_id to select one OMOP taxonomy")
        vocabulary_id = vocabularies[0]
    eligible = pl.col("vocabulary_id") == vocabulary_id
    if concept_policy == "standard":
        eligible &= pl.col("standard_concept") == "S"
    try:
        valid = _collect_streaming(
            concepts.filter(eligible)
            .select(pl.col("concept_id").str.strip_chars().cast(pl.Int64))
            .drop_nulls()
            .unique()
            .sort("concept_id")
        )["concept_id"].to_numpy()
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"Could not read OMOP concepts from {concept_file}: {error}") from error
    parent, child = ("concept_id_2", "concept_id_1") if relationship_direction == "child_to_parent" else ("concept_id_1", "concept_id_2")
    try:
        pairs = _collect_streaming(
            _scan(relationship_file).filter((pl.col("relationship_id") == relationship_id) & active)
            .select(
                pl.col(parent).str.strip_chars().cast(pl.Int64).alias("parent"),
                pl.col(child).str.strip_chars().cast(pl.Int64).alias("child"),
            )
            .drop_nulls()
        )
    except pl.exceptions.PolarsError as error:
        raise ValueError(f"Could not read OMOP relationships from {relationship_file}: {error}") from error
    seeds = None if concept_ids is None else np.fromiter(map(integer_id, concept_ids), dtype=np.int64)
    table, ids, summary = select_taxonomy(valid, pairs["parent"].to_numpy(), pairs["child"].to_numpy(), seeds, root, scope)
    summary["excluded_by_concept_policy"] = summary.pop("excluded_unknown_ids")
    summary.update(vocabulary_id=vocabulary_id, relationship_id=relationship_id, relationship_direction=relationship_direction,
                   concept_policy=concept_policy, edge_source=f"CONCEPT_RELATIONSHIP, active {relationship_id} with {concept_policy} {vocabulary_id} endpoints")
    if concept_policy == "standard":
        summary["excluded_nonstandard_or_other_vocabulary"] = summary["excluded_by_concept_policy"]
    return table, ids, summary


def snomed_taxonomy(concept_file, relationship_file, concept_ids, root, include_all=False, snomed_concepts="standard"):
    scope = "all" if include_all or (root is None and concept_ids is None) else ("subtree" if concept_ids is None else "seeds")
    table, ids, summary = omop_taxonomy(concept_file, relationship_file, concept_ids, root, scope, "SNOMED", concept_policy=snomed_concepts)
    summary["snomed_concepts"] = snomed_concepts
    return table, ids, summary


def rooted_snomed_edges(concept_file, relationship_file, concept_ids, root=None, *, snomed_concepts="standard"):
    """Return parent-to-child edges, retained concept IDs and coverage for the rooted taxonomy."""
    table, nodes, summary = snomed_taxonomy(concept_file, relationship_file, concept_ids, root, snomed_concepts=snomed_concepts)
    return table.rows(), nodes.tolist(), summary


def _qualified_table(schema, table):
    if not isinstance(table, str) or not _SQL_IDENT_RE.fullmatch(table):
        raise ValueError(f"Invalid SQL table identifier: {table!r}")
    if schema is None:
        return table
    if not isinstance(schema, str) or not _SQL_IDENT_RE.fullmatch(schema):
        raise ValueError(f"Invalid SQL schema identifier: {schema!r}")
    return f"{schema}.{table}"


def _sql_paramstyle(connection):
    """Detect DB-API 2.0 paramstyle (`qmark`, `format`, `pyformat`, `numeric`, `named`, or `sqlalchemy`)."""
    mod = type(connection).__module__
    if mod.startswith("sqlalchemy"):
        return "sqlalchemy"
    parts = mod.split(".")
    style = None
    for depth in range(len(parts), 0, -1):
        module = sys.modules.get(".".join(parts[:depth]))
        style = getattr(module, "paramstyle", None)
        if style is not None:
            break
    if style in ("format", "pyformat", "numeric", "named", "qmark"):
        return style
    return "qmark"


def _sql_execute(connection, sql_qmark, params=()):
    """Execute ANSI SQL with `?` placeholders across any DB-API 2.0 or SQLAlchemy connection."""
    style = _sql_paramstyle(connection)
    if style == "sqlalchemy":
        from sqlalchemy import text
        parts = sql_qmark.split("?")
        rebuilt = parts[0] + "".join(f":p{i}{part}" for i, part in enumerate(parts[1:]))
        bind = {f"p{i}": val for i, val in enumerate(params)}
        result = connection.execute(text(rebuilt), bind)
        return result, False
    if style == "format":
        sql = sql_qmark.replace("?", "%s")
    elif style == "pyformat":
        parts = sql_qmark.split("?")
        sql = parts[0] + "".join(f"%(p{i})s{part}" for i, part in enumerate(parts[1:]))
        params = {f"p{i}": val for i, val in enumerate(params)}
    elif style == "numeric":
        parts = sql_qmark.split("?")
        sql = parts[0] + "".join(f":{i + 1}{part}" for i, part in enumerate(parts[1:]))
    elif style == "named":
        parts = sql_qmark.split("?")
        sql = parts[0] + "".join(f":p{i}{part}" for i, part in enumerate(parts[1:]))
        params = {f"p{i}": val for i, val in enumerate(params)}
    else:
        sql = sql_qmark
    if hasattr(connection, "cursor"):
        cur = connection.cursor()
        try:
            cur.execute(sql, params)
        except BaseException:
            cur.close()
            raise
        return cur, True
    return connection.execute(sql, params), False


def _fetch_column_int64(cursor):
    chunks = []
    while True:
        rows = cursor.fetchmany(65536)
        if not rows:
            break
        chunks.append(np.fromiter((integer_id(r[0]) for r in rows), dtype=np.int64, count=len(rows)))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)


def _fetch_pairs_int64(cursor):
    p_chunks, c_chunks = [], []
    while True:
        rows = cursor.fetchmany(65536)
        if not rows:
            break
        p_chunks.append(np.fromiter((integer_id(r[0]) for r in rows), dtype=np.int64, count=len(rows)))
        c_chunks.append(np.fromiter((integer_id(r[1]) for r in rows), dtype=np.int64, count=len(rows)))
    if not p_chunks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(p_chunks), np.concatenate(c_chunks)


def sql_omop_taxonomy(
    connection,
    concept_ids=None,
    root=None,
    scope="subtree",
    vocabulary_id=None,
    relationship_id="Is a",
    relationship_direction="child_to_parent",
    concept_policy="active",
    schema=None,
    concept_table="concept",
    relationship_table="concept_relationship",
):
    """Extract an OMOP taxonomy from any DB-API 2.0 or SQLAlchemy connection (PostgreSQL, SQLite, DuckDB, etc.).

    Queries only the `concept` and `concept_relationship` vocabulary tables; never opens patient tables.
    """
    if concept_policy not in ("standard", "active"):
        raise ValueError("concept_policy must be standard or active")
    if relationship_direction not in ("child_to_parent", "parent_to_child"):
        raise ValueError("Choose the direction of the OMOP relationship")
    c_tbl = _qualified_table(schema, concept_table)
    r_tbl = _qualified_table(schema, relationship_table)
    if root is not None:
        root = integer_id(root)
    if vocabulary_id is not None:
        if not isinstance(vocabulary_id, str) or not vocabulary_id.strip():
            raise ValueError("vocabulary_id must be a non-empty string")

    if not vocabulary_id:
        if root is None:
            sql = f"SELECT DISTINCT vocabulary_id FROM {c_tbl} WHERE COALESCE(invalid_reason, '') = ''"
            cur, should_close = _sql_execute(connection, sql, ())
            try:
                vocabularies = [r[0] for r in cur.fetchall() if r[0] is not None and str(r[0]).strip() != ""]
            finally:
                if should_close:
                    cur.close()
        else:
            vocab_set = set()
            # Probe one active non-null concept_id to determine whether native numeric `concept_id = ?` is
            # type-safe (avoids `VARCHAR = INTEGER` errors that abort PostgreSQL transactions).
            cur_probe, close_probe = _sql_execute(
                connection,
                f"SELECT concept_id FROM {c_tbl} WHERE COALESCE(invalid_reason, '') = '' AND concept_id IS NOT NULL LIMIT 1",
                (),
            )
            try:
                sample_rows = cur_probe.fetchall()
            finally:
                if close_probe:
                    cur_probe.close()
            sample = sample_rows[0][0] if sample_rows else None
            if sample is not None:
                is_numeric_col = (
                    isinstance(sample, (int, float, Decimal, np.integer, np.floating))
                    and not isinstance(sample, (bool, np.bool_))
                )
                # On sqlite3 (dynamic per-row typing), `concept_id = ?` never aborts transactions and
                # catches REAL rows even when row 1 is TEXT.
                if is_numeric_col or isinstance(connection, sqlite3.Connection):
                    try:
                        cur, should_close = _sql_execute(
                            connection,
                            f"SELECT DISTINCT vocabulary_id FROM {c_tbl} WHERE COALESCE(invalid_reason, '') = '' AND concept_id = ?",
                            (root,),
                        )
                        try:
                            for r in cur.fetchall():
                                if r[0] is not None and str(r[0]).strip() != "":
                                    vocab_set.add(r[0])
                        finally:
                            if should_close:
                                cur.close()
                    except Exception:
                        pass
                # Always also run portable ANSI SQL canonicalized text match so VARCHAR/TEXT columns
                # (leading zeros, +/- signs, whitespace/tabs/vt/ff, '-005'/'-0'/'+0') and mixed SQLite columns
                # never silently miss ambiguous vocabularies.
                norm_expr = (
                    "TRIM(REPLACE(REPLACE(REPLACE(REPLACE(REPLACE("
                    "CAST(concept_id AS VARCHAR), ?, ' '), ?, ' '), ?, ' '), ?, ' '), ?, ' '))"
                )
                ws_params = ("\t", "\n", "\r", "\v", "\f")
                if root == 0:
                    sql_txt = (
                        f"WITH _ctx_c AS (SELECT vocabulary_id, {norm_expr} AS s FROM {c_tbl} "
                        f"WHERE COALESCE(invalid_reason, '') = '' AND concept_id IS NOT NULL), "
                        f"_ctx_u AS (SELECT vocabulary_id, "
                        f"CASE WHEN SUBSTR(s, 1, 1) IN ('+', '-') THEN SUBSTR(s, 2) ELSE s END AS u FROM _ctx_c) "
                        f"SELECT DISTINCT vocabulary_id FROM _ctx_u WHERE u != '' AND LTRIM(u, '0') = ''"
                    )
                    txt_params = ws_params
                elif root > 0:
                    sql_txt = (
                        f"WITH _ctx_c AS (SELECT vocabulary_id, {norm_expr} AS s FROM {c_tbl} "
                        f"WHERE COALESCE(invalid_reason, '') = '' AND concept_id IS NOT NULL), "
                        f"_ctx_u AS (SELECT vocabulary_id, "
                        f"CASE WHEN SUBSTR(s, 1, 1) = '+' THEN SUBSTR(s, 2) ELSE s END AS u FROM _ctx_c) "
                        f"SELECT DISTINCT vocabulary_id FROM _ctx_u WHERE LTRIM(u, '0') = ?"
                    )
                    txt_params = ws_params + (str(root),)
                else:
                    sql_txt = (
                        f"WITH _ctx_c AS (SELECT vocabulary_id, {norm_expr} AS s FROM {c_tbl} "
                        f"WHERE COALESCE(invalid_reason, '') = '' AND concept_id IS NOT NULL) "
                        f"SELECT DISTINCT vocabulary_id FROM _ctx_c "
                        f"WHERE SUBSTR(s, 1, 1) = '-' AND LTRIM(SUBSTR(s, 2), '0') = ?"
                    )
                    txt_params = ws_params + (str(-root),)
                cur, should_close = _sql_execute(connection, sql_txt, txt_params)
                try:
                    for r in cur.fetchall():
                        if r[0] is not None and str(r[0]).strip() != "":
                            vocab_set.add(r[0])
                finally:
                    if should_close:
                        cur.close()
            vocabularies = list(vocab_set)
        if len(vocabularies) != 1:
            raise ValueError("Specify vocabulary_id to select one OMOP taxonomy")
        vocabulary_id = vocabularies[0]

    std_clause = " AND standard_concept = 'S'" if concept_policy == "standard" else ""
    cur, should_close = _sql_execute(
        connection,
        f"SELECT DISTINCT concept_id FROM {c_tbl} "
        f"WHERE vocabulary_id = ? AND COALESCE(invalid_reason, '') = '' AND concept_id IS NOT NULL{std_clause} ORDER BY concept_id",
        (vocabulary_id,),
    )
    try:
        valid = np.unique(_fetch_column_int64(cur))
    finally:
        if should_close:
            cur.close()

    p_col, c_col = ("concept_id_2", "concept_id_1") if relationship_direction == "child_to_parent" else ("concept_id_1", "concept_id_2")
    cur, should_close = _sql_execute(
        connection,
        f"SELECT {p_col}, {c_col} FROM {r_tbl} "
        f"WHERE relationship_id = ? AND COALESCE(invalid_reason, '') = '' AND {p_col} IS NOT NULL AND {c_col} IS NOT NULL",
        (relationship_id,),
    )
    try:
        parents, children = _fetch_pairs_int64(cur)
    finally:
        if should_close:
            cur.close()

    seeds = None if concept_ids is None else np.fromiter(map(integer_id, concept_ids), dtype=np.int64)
    table, ids, summary = select_taxonomy(valid, parents, children, seeds, root, scope)
    summary["excluded_by_concept_policy"] = summary.pop("excluded_unknown_ids")
    summary.update(
        vocabulary_id=vocabulary_id,
        relationship_id=relationship_id,
        relationship_direction=relationship_direction,
        concept_policy=concept_policy,
        edge_source=f"SQL {r_tbl}, active {relationship_id} ({concept_policy} {vocabulary_id})",
    )
    if concept_policy == "standard":
        summary["excluded_nonstandard_or_other_vocabulary"] = summary["excluded_by_concept_policy"]
    return table, ids, summary
