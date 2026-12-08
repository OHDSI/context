"""Extract mapped concept IDs from a saved PLP dictionary or a Python table."""

import argparse
import csv
import lzma
import math
import shutil
import sqlite3
import tempfile
import warnings
import zlib
from collections.abc import Mapping
from contextlib import closing, contextmanager
from decimal import Decimal, InvalidOperation
from itertools import batched
from numbers import Real
from os import PathLike, fsdecode
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile, is_zipfile

import duckdb
import numpy as np
import polars as pl


def _integer_id(value, field):
    for _ in range(8):
        if getattr(value, "ndim", 0) != 0:
            raise ValueError(f"Invalid {field}")
        dtype_name = str(getattr(value, "dtype", "")).lower()
        if "bool" in dtype_name or "complex" in dtype_name or "datetime" in dtype_name or "timedelta" in dtype_name:
            raise ValueError(f"Expected a nonnegative integer for {field}")
        if isinstance(value, np.ndarray):
            value = value[()] if value.dtype.kind in ("M", "m") else value.item()
        elif hasattr(value, "item") and dtype_name.startswith("torch."):
            value = value.item()
        else:
            break
    if isinstance(value, np.ndarray) or getattr(value, "ndim", 0) != 0 or str(getattr(value, "dtype", "")).lower().startswith("torch."):
        raise ValueError(f"Invalid {field}")
    if isinstance(value, (np.datetime64, np.timedelta64)):
        raise ValueError(f"Expected a nonnegative integer for {field}")
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"Invalid {field}") from None
    if isinstance(value, str):
        try:
            value = Decimal(value)
        except InvalidOperation:
            raise ValueError(f"Invalid {field}") from None
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, np.datetime64, np.timedelta64)) or not isinstance(value, (Real, Decimal)):
        raise ValueError(f"Expected a nonnegative integer for {field}")
    if isinstance(value, Decimal):
        if not value.is_finite() or value < 0 or value > Decimal((1 << 63) - 1):
            raise ValueError(f"Expected a nonnegative integer for {field}")
    elif not isinstance(value, (int, np.integer)):
        try:
            if not math.isfinite(value):
                raise ValueError(f"Expected a nonnegative integer for {field}")
        except OverflowError:
            raise ValueError(f"Expected a nonnegative integer for {field}") from None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Expected a nonnegative integer for {field}") from None
    if number != value or not (0 <= number <= (1 << 63) - 1):
        raise ValueError(f"Expected a nonnegative integer for {field}")
    return number


def _mapped_ids(values):
    concepts = set()
    for value in values:
        if value is None or (isinstance(value, (float, np.floating)) and math.isnan(float(value))):
            continue
        concept = _integer_id(value, "conceptId")
        if concept:
            concepts.add(concept)
    return concepts


@contextmanager
def _cursor(connection):
    if isinstance(connection, sqlite3.Connection):
        with closing(connection.cursor()) as cursor:
            cursor.row_factory = None
            yield cursor
    else:
        yield connection


def _query_concepts(connection, analysis_ids):
    query = "SELECT DISTINCT conceptId FROM covariateRef WHERE conceptId IS NOT NULL"
    concepts = set()
    with _cursor(connection) as cursor:
        is_sqlite = isinstance(connection, sqlite3.Connection)
        duck_float_filter = False
        duck_decimal_filter = False
        duck_try_cast_bigint = False
        if analysis_ids is not None and isinstance(connection, duckdb.DuckDBPyConnection):
            analysis_type = cursor.execute("SELECT analysisId FROM covariateRef LIMIT 0").description[0][1]
            if analysis_type.id == "boolean":
                return set()
            if analysis_type.id in {"enum", "varchar"}:
                analysis_ids = tuple(map(str, analysis_ids))
            elif analysis_type.id == "float":
                analysis_ids = tuple(i for i in analysis_ids if abs(i) <= (1 << 63) - 1 and int(np.float32(i)) == i)
                if not analysis_ids:
                    return set()
                duck_float_filter = True
            elif analysis_type.id == "double":
                analysis_ids = tuple(i for i in analysis_ids if abs(i) <= (1 << 63) - 1 and int(float(i)) == i)
                if not analysis_ids:
                    return set()
                duck_float_filter = True
            elif analysis_type.id == "decimal":
                analysis_ids = tuple(i for i in analysis_ids if abs(i) <= (1 << 63) - 1)
                if not analysis_ids:
                    return set()
                duck_decimal_filter = True
            elif analysis_type.id == "uhugeint":
                analysis_ids = tuple(i for i in analysis_ids if 0 <= i <= (1 << 63) - 1)
                if not analysis_ids:
                    return set()
                duck_try_cast_bigint = True
        batch_size = 250 if is_sqlite else 500
        groups = [None] if analysis_ids is None else (tuple(batched(analysis_ids, batch_size)) or [()])
        for group in groups:
            sql = query
            params = ()
            if group is not None:
                if is_sqlite and group:
                    params = tuple(group) + tuple(map(str, group))
                else:
                    params = group
                placeholders = ",".join("?" for _ in params) or "NULL"
                if duck_float_filter:
                    sql += f" AND isfinite(analysisId) AND analysisId = floor(analysisId) AND TRY_CAST(analysisId AS BIGINT) IN ({placeholders})"
                elif duck_decimal_filter:
                    sql += f" AND analysisId = floor(analysisId) AND TRY_CAST(analysisId AS BIGINT) IN ({placeholders})"
                elif duck_try_cast_bigint:
                    sql += f" AND TRY_CAST(analysisId AS BIGINT) IN ({placeholders})"
                else:
                    sql += f" AND analysisId IN ({placeholders})"
            cursor.execute(sql, params)
            while rows := cursor.fetchmany(4096):
                concepts.update(_mapped_ids(row[0] for row in rows))
    return concepts


def _engine(path):
    if not path.is_file():
        raise ValueError(f"Expected a regular file for PLP source, got {path}")
    with path.open("rb") as source:
        signature = source.read(16)
    if signature.startswith(b"SQLite format 3\0"):
        return "sqlite"
    if signature[8:12] == b"DUCK":
        return "duckdb"
    return None


def _read_database(path, engine, analysis_ids):
    if engine == "sqlite":
        connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    elif engine == "duckdb":
        connection = duckdb.connect(str(path), read_only=True)
    else:
        raise ValueError("Expected an Andromeda SQLite or DuckDB database")
    with closing(connection):
        return _query_concepts(connection, analysis_ids)


def _covariates_path(source):
    path = Path(source)
    return path / "covariates" if path.is_dir() else path


def _file_concepts(source, analysis_ids):
    path = _covariates_path(source)
    engine = _engine(path)
    if engine:
        return _read_database(path, engine, analysis_ids)
    if not is_zipfile(path):
        raise ValueError("Supply a saved PLP folder, Andromeda covariates archive or extracted database")
    with ZipFile(path) as archive:
        databases = [entry for entry in archive.infolist() if not entry.is_dir()
                     and Path(entry.filename).suffix.lower() in {".sqlite", ".duckdb"}]
        if len(databases) != 1:
            raise ValueError("Expected exactly one SQLite or DuckDB database in the Andromeda archive")
        with tempfile.TemporaryDirectory() as temporary:
            database = Path(temporary) / "covariates"
            try:
                with archive.open(databases[0]) as member, database.open("wb") as target:
                    shutil.copyfileobj(member, target, length=1024 * 1024)
            except (zlib.error, lzma.LZMAError, RuntimeError, NotImplementedError, BadZipFile, EOFError) as error:
                raise ValueError(f"Corrupt or unsupported Andromeda archive {path}: {error}") from error
            return _read_database(database, _engine(database), analysis_ids)


def _table_concepts(table, analysis_ids):
    if isinstance(table, Mapping):
        lower_keys = {str(k).casefold(): k for k in table}
        if "covariatedata" in lower_keys:
            cov_data = table[lower_keys["covariatedata"]]
            if isinstance(cov_data, Mapping):
                ref_keys = {str(k).casefold(): k for k in cov_data}
                if "covariateref" in ref_keys:
                    table = cov_data[ref_keys["covariateref"]]
                else:
                    raise ValueError("covariateData requires covariateRef")
            else:
                table = cov_data["covariateRef"]
    _pl_panic = getattr(pl.exceptions, "PanicException", ())
    if not isinstance(table, pl.LazyFrame):
        def _check_pyarrow_decimal256(obj):
            schema_a = getattr(obj, "schema", None)
            if schema_a is not None and "decimal256" in str(schema_a).lower():
                raise ValueError("PyArrow decimal256 columns are not supported in PLP tables")
            tp_a = getattr(obj, "type", None)
            if tp_a is not None and "decimal256" in str(tp_a).lower():
                raise ValueError("PyArrow decimal256 values are not supported in PLP tables")

        def _sanitize_plp_val(val, depth: int = 0, seen=None):
            if seen is None:
                seen = set()
            if depth > 32:
                raise ValueError("PLP table nesting depth exceeds maximum supported depth (32)")
            if isinstance(val, Decimal):
                if val.is_nan() or val.is_infinite() or abs(val) >= Decimal("1e38"):
                    raise ValueError(f"Non-finite or out-of-range Decimal value in PLP table: {val!r}")
                return val
            if isinstance(val, (str, bytes, bytearray, int, float, bool, np.generic)) or val is None:
                return val
            if isinstance(val, (pl.DataFrame, pl.Series, pl.LazyFrame)):
                return val
            if type(val).__module__.startswith("pyarrow"):
                _check_pyarrow_decimal256(val)
                return val
            if type(val).__module__.startswith("pandas") or hasattr(val, "__dataframe__"):
                return val
            if isinstance(val, np.ndarray):
                if val.dtype == object:
                    if val.ndim > 1:
                        raise ValueError("Multi-dimensional object arrays are not supported in PLP tables")
                    vid = id(val)
                    if vid in seen:
                        raise ValueError("Cyclic container in PLP table")
                    seen.add(vid)
                    try:
                        for item in val.flat:
                            _sanitize_plp_val(item, depth + 1, seen)
                    finally:
                        seen.discard(vid)
                return val
            if isinstance(val, Mapping):
                vid = id(val)
                if vid in seen:
                    raise ValueError("Cyclic container in PLP table")
                seen.add(vid)
                try:
                    out_m = {}
                    changed = False
                    for k, v in val.items():
                        nv = _sanitize_plp_val(v, depth + 1, seen)
                        if nv is not v:
                            changed = True
                        out_m[k] = nv
                    return out_m if changed else val
                finally:
                    seen.discard(vid)
            if isinstance(val, (list, tuple)):
                vid = id(val)
                if vid in seen:
                    raise ValueError("Cyclic container in PLP table")
                seen.add(vid)
                try:
                    out_l = [_sanitize_plp_val(item, depth + 1, seen) for item in val]
                    if any(a is not b for a, b in zip(out_l, val)):
                        if isinstance(val, tuple) and hasattr(val, "_fields"):
                            return type(val)(*out_l)
                        return type(val)(out_l)
                    return val
                finally:
                    seen.discard(vid)
            if hasattr(val, "__iter__"):
                vid = id(val)
                if vid in seen:
                    raise ValueError("Cyclic container in PLP table")
                seen.add(vid)
                try:
                    return [_sanitize_plp_val(item, depth + 1, seen) for item in val]
                finally:
                    seen.discard(vid)
            return val

        if not isinstance(table, (pl.DataFrame, pl.Series)):
            table = _sanitize_plp_val(table)
        try:
            table = pl.DataFrame(table).lazy()
        except (RuntimeError, OverflowError, TypeError, _pl_panic) as error:
            raise ValueError(f"Could not convert PLP table to DataFrame: {error}") from error
    schema = table.collect_schema()
    col_map = {name.casefold(): name for name in schema}
    if "conceptid" not in col_map:
        raise ValueError("covariateRef requires conceptId")
    concept_col = col_map["conceptid"]
    if analysis_ids is not None:
        if "analysisid" not in col_map:
            raise ValueError("analysisId is required for filtering")
        analysis_col = col_map["analysisid"]
        analysis = pl.col(analysis_col)
        col_dtype = schema[analysis_col]
        if col_dtype == pl.Object:
            aid_set = set(analysis_ids)
            try:
                df_obj = table.select(pl.col(concept_col), pl.col(analysis_col)).collect()
            except _pl_panic as error:
                raise ValueError(f"Could not evaluate PLP table: {error}") from error
            matched = []
            for cid_v, aid_v in zip(df_obj[concept_col].to_list(), df_obj[analysis_col].to_list()):
                if aid_v is None or (isinstance(aid_v, (float, np.floating)) and math.isnan(float(aid_v))) or (isinstance(aid_v, Decimal) and aid_v.is_nan()):
                    continue
                if _integer_id(aid_v, "analysisId") in aid_set:
                    if cid_v is not None:
                        matched.append(cid_v)
            return _mapped_ids(matched)
        elif not col_dtype.is_numeric():
            analysis = analysis.cast(pl.String)
            analysis_ids = [str(i) for i in analysis_ids]
            table = table.filter(analysis.is_in(analysis_ids))
        elif col_dtype.is_float() and (
            any(abs(i) > (1 << 53) for i in analysis_ids)
            or (col_dtype == pl.Float32 and any(abs(i) > (1 << 24) for i in analysis_ids))
        ):
            # Avoid Float32 (>2^24) / Float64 (>2^53) precision collision
            if col_dtype == pl.Float32:
                exact_f = [i for i in analysis_ids if int(np.float32(i)) == i]
            else:
                exact_f = [i for i in analysis_ids if int(float(i)) == i]
            if not exact_f:
                return set()
            table = table.filter((analysis.is_finite()) & (analysis == analysis.floor()) & (analysis.cast(pl.Int64, strict=False).is_in(exact_f)))
        elif col_dtype == pl.UInt64:
            u64_ids = [i for i in analysis_ids if i >= 0]
            if not u64_ids:
                return set()
            table = table.filter(analysis.is_in(pl.Series(u64_ids, dtype=pl.UInt64)))
        else:
            table = table.filter(analysis.is_in(analysis_ids))
    expr = pl.col(concept_col).drop_nulls()
    if not isinstance(schema[concept_col], (pl.Decimal, pl.Object)):
        expr = expr.unique()
    try:
        series = table.select(expr).collect().to_series()
    except _pl_panic as error:
        raise ValueError(f"Could not evaluate PLP table: {error}") from error
    return _mapped_ids(series)


def _sources(data):
    if isinstance(data, (str, PathLike, Mapping, pl.DataFrame, pl.LazyFrame,
                         sqlite3.Connection, duckdb.DuckDBPyConnection)) or hasattr(data, "__dataframe__"):
        return [data]
    if isinstance(data, (bytes, bytearray, memoryview)) or not hasattr(data, "__iter__"):
        raise ValueError(f"Expected a PLP source or iterable of sources, got {type(data).__name__}")
    try:
        return list(data)
    except TypeError as error:
        raise ValueError(f"Expected a PLP source or iterable of sources, got {type(data).__name__}") from error


def extract_plp_concepts(data, analysis_ids=None, root_concept_id=None, *, allow_partial=False):
    """Return sorted mapped concepts from one or more covariate dictionaries."""
    if analysis_ids is not None:
        aid_dtype = str(getattr(analysis_ids, "dtype", ""))
        if (
            isinstance(analysis_ids, (bool, np.bool_, complex, np.complexfloating, np.datetime64, np.timedelta64, memoryview))
            or "bool" in aid_dtype or "complex" in aid_dtype or "datetime" in aid_dtype or "timedelta" in aid_dtype
        ):
            raise ValueError(f"Expected an integer analysisId, got {analysis_ids!r}")
        if getattr(analysis_ids, "ndim", None) == 0:
            analysis_ids = [analysis_ids.item()]
        elif isinstance(analysis_ids, (Real, Decimal, str, bytes, bytearray)):
            analysis_ids = [analysis_ids]
        elif not hasattr(analysis_ids, "__iter__"):
            raise ValueError(f"Expected an integer or iterable of analysisIds, got {analysis_ids!r}")
        analysis_ids = tuple(sorted({_integer_id(i, "analysisId") for i in analysis_ids}))
    if root_concept_id is not None:
        root_concept_id = _integer_id(root_concept_id, "root concept ID")
        if not root_concept_id:
            raise ValueError("Expected a positive root concept ID")
    concepts = set()
    for source in _sources(data):
        location = "Python dictionary"
        try:
            if isinstance(source, (str, PathLike)):
                location = str(source)
                concepts.update(_file_concepts(source, analysis_ids))
            elif isinstance(source, (sqlite3.Connection, duckdb.DuckDBPyConnection)):
                concepts.update(_query_concepts(source, analysis_ids))
            else:
                concepts.update(_table_concepts(source, analysis_ids))
        except (OSError, ValueError, TypeError, KeyError, BadZipFile, sqlite3.Error, duckdb.Error,
                pl.exceptions.PolarsError) as error:
            if not allow_partial:
                raise ValueError(f"Could not read PLP covariateRef from {location}: {error}") from error
            warnings.warn(f"Skipping PLP dictionary {location}: {error}", RuntimeWarning, stacklevel=2)
    if not concepts:
        raise ValueError("PLP inputs contain no mapped concept IDs for the requested analyses")
    if root_concept_id is not None:
        concepts.add(root_concept_id)
    return sorted(concepts)


def _safe_resolve(path: Path) -> Path | None:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return None


def _input_files(source, existing_output):
    if isinstance(source, (str, PathLike)):
        archive = _covariates_path(source)
        yield archive
        candidates = []
        seen = set()
        cur = archive
        for _ in range(64):
            if cur not in seen:
                seen.add(cur)
                candidates.append(cur)
            try:
                is_link = cur.is_symlink()
            except OSError:
                break
            if not is_link:
                break
            try:
                target = os.readlink(cur)
            except OSError:
                break
            cur = Path(target) if os.path.isabs(target) else (cur.parent / target)
        resolved = _safe_resolve(archive)
        if resolved is not None and resolved not in seen:
            candidates.append(resolved)
        for cand in candidates:
            if cand.name.casefold() == "covariates":
                for component in ("cohorts", "outcomes", "timeRef", "metaData", "simulationSettings", "simulationTruth"):
                    yield cand.parent / (component + ".rds")
    elif existing_output and isinstance(source, (sqlite3.Connection, duckdb.DuckDBPyConnection)):
        with _cursor(source) as cursor:
            databases = cursor.execute("PRAGMA database_list").fetchall()
        yield from (Path(fsdecode(path)) for _, _, path in databases if path)


def _check_output(sources, destination, allow_partial):
    target = _safe_resolve(destination)
    if target is None:
        raise ValueError(f"Could not resolve output path {destination}")
    existing_output = target.is_file()
    for source in sources:
        try:
            for path in _input_files(source, existing_output):
                path_res = _safe_resolve(path)
                same = path_res is not None and path_res == target
                if not same and existing_output:
                    try:
                        same = path.exists() and path.samefile(target)
                    except (OSError, RuntimeError):
                        same = False
                if same:
                    raise ValueError("Output must differ from the PLP input and its backing files")
        except (sqlite3.ProgrammingError, duckdb.ConnectionException) as error:
            if not allow_partial or (existing_output and _engine(target)):
                raise ValueError("Could not inspect the PLP input connection") from error


def write_plp_concepts(data, file, analysis_ids=None, root_concept_id=None, *, allow_partial=False):
    """Write the one-column conceptId CSV and return the same sorted IDs."""
    sources = _sources(data)
    destination = Path(file)
    _check_output(sources, destination, allow_partial)
    concepts = extract_plp_concepts(sources, analysis_ids, root_concept_id, allow_partial=allow_partial)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False)
    pending = Path(temporary.name)
    try:
        with temporary:
            writer = csv.writer(temporary, lineterminator="\n")
            writer.writerow(["conceptId"])
            writer.writerows((concept,) for concept in concepts)
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)
    return concepts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", help="Saved PLP folder, Andromeda archive or database")
    parser.add_argument("--output", required=True, type=Path, help="Destination conceptId CSV")
    parser.add_argument("--analysis-ids", nargs="+", type=int, help="Keep these FeatureExtraction analysis IDs")
    parser.add_argument("--root-concept-id", type=int, help="Include this root after extracting mapped concepts")
    parser.add_argument("--allow-partial", action="store_true", help="Warn and skip unreadable dictionaries")
    args = parser.parse_args()
    try:
        ids = write_plp_concepts(args.sources, args.output, args.analysis_ids, args.root_concept_id,
                                 allow_partial=args.allow_partial)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {len(ids)} mapped concepts to {args.output}")


if __name__ == "__main__":
    main()
