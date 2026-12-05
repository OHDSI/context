from pathlib import Path
import re

import numpy as np
import polars as pl

from context.hierarchy import integer_id, select_taxonomy

_SCHEMA_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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
        candidates = concepts if root is None else concepts.filter(pl.col("concept_id") == str(root))
        vocabularies = candidates.select("vocabulary_id").unique().collect()["vocabulary_id"].to_list()
        if len(vocabularies) != 1:
            raise ValueError("Specify vocabulary_id to select one OMOP taxonomy")
        vocabulary_id = vocabularies[0]
    eligible = pl.col("vocabulary_id") == vocabulary_id
    if concept_policy == "standard":
        eligible &= pl.col("standard_concept") == "S"
    valid = _collect_streaming(
        concepts.filter(eligible).select(pl.col("concept_id").cast(pl.Int64)).unique().sort("concept_id")
    )["concept_id"].to_numpy()
    parent, child = ("concept_id_2", "concept_id_1") if relationship_direction == "child_to_parent" else ("concept_id_1", "concept_id_2")
    pairs = _collect_streaming(
        _scan(relationship_file).filter((pl.col("relationship_id") == relationship_id) & active)
        .select(pl.col(parent).cast(pl.Int64).alias("parent"), pl.col(child).cast(pl.Int64).alias("child"))
        .drop_nulls()
    )
    seeds = None if concept_ids is None else np.fromiter(map(integer_id, concept_ids), dtype=np.int64)
    if seeds is not None:
        seeds = seeds[seeds > 0]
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


def duckdb_omop_taxonomy(
    duckdb_path,
    concept_ids=None,
    root=None,
    scope="subtree",
    vocabulary_id="SNOMED",
    relationship_id="Is a",
    relationship_direction="child_to_parent",
    concept_policy="active",
    schema="cdm",
):
    """Extract an OMOP taxonomy directly from read-only DuckDB vocabulary tables (zero patient tables)."""
    import duckdb

    if not vocabulary_id:
        raise ValueError("Specify vocabulary_id to select one OMOP taxonomy")
    if concept_policy not in ("standard", "active"):
        raise ValueError("concept_policy must be standard or active")
    if relationship_direction not in ("child_to_parent", "parent_to_child"):
        raise ValueError("Choose the direction of the OMOP relationship")
    if not isinstance(schema, str) or not _SCHEMA_RE.fullmatch(schema):
        raise ValueError(f"Invalid SQL schema identifier: {schema!r}")
    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        std_clause = " AND standard_concept = 'S'" if concept_policy == "standard" else ""
        valid = np.asarray(
            con.execute(
                f"SELECT DISTINCT concept_id::BIGINT AS concept_id FROM {schema}.concept "
                f"WHERE vocabulary_id = ? AND coalesce(invalid_reason, '') = ''{std_clause} ORDER BY 1",
                [vocabulary_id],
            ).fetchnumpy()["concept_id"],
            dtype=np.int64,
        )
        p_col, c_col = ("concept_id_2", "concept_id_1") if relationship_direction == "child_to_parent" else ("concept_id_1", "concept_id_2")
        rel = con.execute(
            f"SELECT {p_col}::BIGINT AS parent, {c_col}::BIGINT AS child FROM {schema}.concept_relationship "
            f"WHERE relationship_id = ? AND coalesce(invalid_reason, '') = '' AND {p_col} IS NOT NULL AND {c_col} IS NOT NULL",
            [relationship_id],
        ).fetchnumpy()
    finally:
        con.close()
    parents = np.asarray(rel["parent"], dtype=np.int64)
    children = np.asarray(rel["child"], dtype=np.int64)
    if root is not None:
        root = integer_id(root)
    seeds = None if concept_ids is None else np.fromiter(map(integer_id, concept_ids), dtype=np.int64)
    if seeds is not None:
        seeds = seeds[seeds > 0]
    table, ids, summary = select_taxonomy(valid, parents, children, seeds, root, scope)
    summary.update(
        vocabulary_id=vocabulary_id,
        relationship_id=relationship_id,
        relationship_direction=relationship_direction,
        concept_policy=concept_policy,
        edge_source=f"DuckDB {schema}.concept_relationship, active {relationship_id} ({concept_policy} {vocabulary_id})",
    )
    return table, ids, summary
