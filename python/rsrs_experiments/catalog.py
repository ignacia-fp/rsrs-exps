"""Searchable SQLite catalogue for reproducible RSRS experiment outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Mapping


def default_catalog_path(output: Path) -> Path:
    """Place one catalogue at the nearest enclosing results directory."""

    output = output.resolve()
    for parent in (output, *output.parents):
        if parent.name == "results":
            return parent / "experiment_index.sqlite"
    return output.parent / "experiment_index.sqlite"


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30.0)
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            fingerprint TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            output TEXT NOT NULL,
            created_utc TEXT,
            updated_utc TEXT,
            operator_type TEXT,
            sampling_operator_type TEXT,
            grid TEXT,
            kappa REAL,
            dimension INTEGER,
            sample_count INTEGER,
            tol_id REAL,
            tol_ext_near REAL,
            factorization_type TEXT,
            symmetry TEXT,
            completed_stages TEXT NOT NULL,
            definition_json TEXT NOT NULL,
            report_json TEXT NOT NULL
        )
        """
    )
    return connection


def update_catalog(
    path: Path, definition: Mapping[str, Any], report: Mapping[str, Any]
) -> None:
    """Atomically insert or update one experiment's latest stage."""

    operator = dict(report.get("operator", definition.get("operator", {})))
    sampling_operator = dict(
        report.get("sampling_operator", definition.get("sampling_operator", operator))
    )
    parameters = dict(operator.get("parameters", {}))
    rsrs = dict(definition.get("rsrs", report.get("configuration", {})))
    fingerprint = str(report["case_fingerprint"])
    values = {
        "fingerprint": fingerprint,
        "name": str(definition.get("name", fingerprint[:12])),
        "status": str(report.get("status", "running")),
        "output": str(definition["output"]),
        "created_utc": report.get("created_utc"),
        "updated_utc": report.get("updated_utc", report.get("created_utc")),
        "operator_type": operator.get("operator_type"),
        "sampling_operator_type": sampling_operator.get("operator_type"),
        "grid": parameters.get("grid"),
        "kappa": parameters.get("kappa"),
        "dimension": report.get("dimension"),
        "sample_count": report.get("sample_count"),
        "tol_id": rsrs.get("tol_id"),
        "tol_ext_near": rsrs.get("tol_ext_near"),
        "factorization_type": rsrs.get("fact_type"),
        "symmetry": rsrs.get("symmetry"),
        "completed_stages": json.dumps(report.get("completed_stages", [])),
        "definition_json": json.dumps(definition, sort_keys=True),
        "report_json": json.dumps(report, sort_keys=True),
    }
    columns = tuple(values)
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(
        f"{column}=excluded.{column}" for column in columns if column != "fingerprint"
    )
    with _connect(Path(path)) as connection:
        connection.execute(
            f"INSERT INTO experiments ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(fingerprint) DO UPDATE SET {updates}",
            tuple(values[column] for column in columns),
        )


def search_catalog(
    path: Path,
    *,
    operator: str | None = None,
    name: str | None = None,
    status: str | None = None,
    tol_id: float | None = None,
    tol_ext_near: float | None = None,
    kappa: float | None = None,
    contains: str | None = None,
    parameter_filters: Mapping[str, Any] | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    parameters: list[Any] = []
    for column, value in (("operator_type", operator), ("name", name), ("status", status)):
        if value is not None:
            clauses.append(f"{column} LIKE ?")
            parameters.append(f"%{value}%")
    for column, value in (("tol_id", tol_id), ("tol_ext_near", tol_ext_near), ("kappa", kappa)):
        if value is not None:
            clauses.append(f"ABS({column} - ?) <= MAX(ABS(?) * 1.0e-10, 1.0e-300)")
            parameters.extend((value, value))
    if contains is not None:
        clauses.append("definition_json LIKE ?")
        parameters.append(f"%{contains}%")
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        "SELECT fingerprint, name, status, operator_type, kappa, tol_id, "
        "tol_ext_near, factorization_type, symmetry, updated_utc, output, "
        "definition_json, report_json "
        f"FROM experiments {where} ORDER BY updated_utc DESC"
    )
    connection = _connect(Path(path))
    connection.row_factory = sqlite3.Row
    try:
        rows = [dict(row) for row in connection.execute(query, parameters)]
    finally:
        connection.close()
    filters = dict(parameter_filters or {})

    def nested(value: Mapping[str, Any], dotted: str) -> Any:
        current: Any = value
        for part in dotted.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return None
            current = current[part]
        return current

    answer = []
    for row in rows:
        definition = json.loads(row.pop("definition_json"))
        report = json.loads(row.pop("report_json"))
        def matches(actual: Any, expected: Any) -> bool:
            if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
                return math.isclose(float(actual), float(expected), rel_tol=1.0e-12, abs_tol=1.0e-300)
            return actual == expected

        if any(
            not matches(nested(definition, key), expected)
            for key, expected in filters.items()
        ):
            continue
        row["definition"] = definition
        row["report"] = report
        output = Path(row["output"])
        artifacts = {
            "case_definition": str(output / "case_definition.json"),
            "combined_report": str(output / "rsrs_report.json"),
            "factorization_report": str(output / "factorization_report.json"),
            "rank_report": str(output / "rank_report.json"),
            "solves_report": str(output / "solves_report.json"),
            "errors_report": str(output / "errors_report.json"),
        }
        solutions_file = dict(report.get("gmres", {})).get("solutions_file")
        if solutions_file:
            artifacts["solutions"] = str(output / solutions_file)
        row["artifacts"] = artifacts
        answer.append(row)
        if len(answer) >= max(int(limit), 1):
            break
    return answer


def search_catalog_request(request: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Search using a fill-in JSON request rather than command-line flags.

    Empty and null fields are deliberately ignored so users can keep every
    documented option in one reusable request file.
    """

    raw = dict(request)
    query = dict(raw.get("query", raw.get("filters", {})))
    common = {
        "operator": query.get("formulation", query.get("operator")),
        "name": query.get("name"),
        "status": query.get("status"),
        "tol_id": query.get("tol_id"),
        "tol_ext_near": query.get("tol_ext_near"),
        "kappa": query.get("kappa"),
        "contains": query.get("contains"),
        "limit": query.get("limit", raw.get("limit", 50)),
    }
    parameters = {
        key: value
        for key, value in dict(query.get("parameters", {})).items()
        if value is not None
    }
    return search_catalog(
        Path(raw.get("catalog", "results/experiment_index.sqlite")).expanduser(),
        parameter_filters=parameters,
        **{key: value for key, value in common.items() if value is not None},
    )
