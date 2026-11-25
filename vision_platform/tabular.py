"""Typed columns for tabular input (VAPT checkpoint: column data-type validation).

Every CSV the platform READS has a declared column schema here: name, data type, whether it is required, and limits
(allowed values, numeric range, text pattern, maximum length). A row whose value does not have the expected type is
REJECTED with the row number, the column and the reason - it is never used half-converted. Blank optional cells
become None.

    rows, errors = read_typed_csv(path, CYCLE_RESULT_SCHEMA)
    rows   -> list of dicts with converted values (int, float, datetime, str ...)
    errors -> list of "row 7, column 'Duration (s)': expected number, got 'abc'"

Request fields of the web API are validated the same way by web/util.py req() (kind, choices, lo, hi).
"""
import csv
import re
from dataclasses import dataclass
from datetime import date, datetime

MAX_TEXT = 4000                                         # longest accepted cell (a longer one is an input error)


@dataclass(frozen=True)
class Column:
    name: str
    kind: str = "str"            # str | int | float | bool | date | datetime | id | path
    required: bool = False
    choices: tuple = None
    lo: float = None
    hi: float = None
    pattern: str = None
    max_len: int = MAX_TEXT


_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
_BOOL = {"1": True, "true": True, "yes": True, "y": True, "0": False, "false": False, "no": False, "n": False}
_TYPE_NAME = {"int": "whole number", "float": "number", "bool": "yes/no", "date": "date YYYY-MM-DD",
              "datetime": "date-time YYYY-MM-DD HH:MM:SS", "id": "identifier (letters, digits, _ . -)",
              "path": "relative path", "str": "text"}


class ColumnError(ValueError):
    pass


def convert(col, raw):
    """Value of one cell as col.kind; raises ColumnError with the reason."""
    v = "" if raw is None else str(raw).strip()
    if v == "":
        if col.required:
            raise ColumnError("value is required")
        return None
    if len(v) > col.max_len:
        raise ColumnError(f"longer than {col.max_len} characters")
    try:
        if col.kind == "int":
            if not re.fullmatch(r"[+-]?\d+", v):
                raise ValueError
            out = int(v)
        elif col.kind == "float":
            out = float(v)
            if out != out or out in (float("inf"), float("-inf")):
                raise ValueError
        elif col.kind == "bool":
            out = _BOOL[v.lower()]
        elif col.kind == "date":
            out = date.fromisoformat(v)
        elif col.kind == "datetime":
            out = datetime.strptime(v, "%Y-%m-%d %H:%M:%S")
        elif col.kind == "id":
            if not _ID.match(v):
                raise ValueError
            out = v
        elif col.kind == "path":
            p = v.replace("\\", "/")
            if p.startswith("/") or re.match(r"^[A-Za-z]:", p) or ".." in p.split("/"):
                raise ValueError
            out = p
        elif col.kind == "str":
            out = v
        else:
            raise ColumnError(f"unknown column type {col.kind!r}")
    except (ValueError, KeyError):
        raise ColumnError(f"expected {_TYPE_NAME.get(col.kind, col.kind)}, got {v[:40]!r}") from None
    if col.choices is not None and out not in col.choices:
        raise ColumnError(f"must be one of {', '.join(map(str, col.choices))}, got {v[:40]!r}")
    if col.lo is not None and out < col.lo or col.hi is not None and out > col.hi:
        raise ColumnError(f"must be between {col.lo} and {col.hi}, got {v[:40]!r}")
    if col.pattern and not re.fullmatch(col.pattern, str(out)):
        raise ColumnError(f"does not have the expected format, got {v[:40]!r}")
    return out


def validate_row(row, schema, line=None):
    """(typed row, errors) - columns not in the schema are kept as text."""
    out, errors = {}, []
    by_name = {c.name: c for c in schema}
    for k, v in row.items():
        if k is None:                                    # more cells than header columns
            errors.append(f"row {line}: more values than columns")
            continue
        key = k.strip()
        col = by_name.get(key)
        if col is None:
            out[key] = None if v is None else str(v).strip()
            continue
        try:
            out[key] = convert(col, v)
        except ColumnError as e:
            errors.append(f"row {line}, column '{key}': {e}")
    for c in schema:
        if c.required and c.name not in out and not any(f"column '{c.name}'" in e for e in errors):
            errors.append(f"row {line}, column '{c.name}': value is required")
    return out, errors


def check_header(header, schema):
    """Errors of a header row: required columns that are absent."""
    present = {(h or "").strip() for h in header or []}
    return [f"required column '{c.name}' is missing" for c in schema if c.required and c.name not in present]


def read_typed_csv(path, schema, encoding="utf-8-sig"):
    """(rows, errors): rows that passed every check, with typed values; one error string per rejected cell."""
    with open(path, encoding=encoding, newline="") as fh:
        reader = csv.DictReader(fh)
        errors = check_header(reader.fieldnames, schema)
        if errors:
            return [], errors
        rows = []
        for line, row in enumerate(reader, start=2):
            typed, errs = validate_row(row, schema, line)
            if errs:
                errors += errs
            else:
                rows.append(typed)
    return rows, errors


# ---------------------------------------------------------------------------------------------- schemas in use
# Dataset import manifest (services/datasets.py import_yolo_folder): external input
DATASET_MANIFEST_SCHEMA = (Column("image_path", "path", required=True, max_len=500),
                           Column("product", "str", max_len=120), Column("split", "str", choices=("train", "val",
                                                                                                   "valid", "validation",
                                                                                                   "test")),
                           Column("group", "str", max_len=200), Column("held", "bool"))

# Daily cycle results (services/cycle_log.py COLUMNS): read back for history, totals and exports
CYCLE_RESULT_SCHEMA = (Column("Cycle ID", "str", required=True, max_len=120),
                       Column("Started", "datetime"), Column("Completed", "datetime"),
                       Column("Duration (s)", "float", lo=0, hi=86400),
                       Column("Recipe Revision", "int", lo=0, hi=100000),
                       Column("Result", "str", required=True, choices=("OK", "NG")),
                       Column("Engine Result", "str", pattern=r"[A-Z][A-Z_]{1,29}"),   # PASS, FAIL, UNCERTAIN ...
                       Column("Identity Corrected", "str", choices=("yes", "no")),
                       Column("Inference (ms)", "float", lo=0, hi=600000),
                       Column("Model MD5", "str", max_len=64))
