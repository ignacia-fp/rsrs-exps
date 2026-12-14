import json

from rsrs_experiments.catalog import search_catalog, update_catalog


def test_catalog_filters_nested_parameters_and_returns_artifacts(tmp_path):
    path = tmp_path / "experiment_index.sqlite"
    definition = {
        "name": "f16_quasi",
        "output": str(tmp_path / "result"),
        "operator": {
            "operator_type": "bempp_cl_helmholtz_combined",
            "parameters": {"kappa": 1.73913, "expansion_order": 8},
        },
        "sampling_operator": {
            "operator_type": "bempp_cl_helmholtz_combined",
            "parameters": {"kappa": 1.73913, "expansion_order": 4},
        },
        "rsrs": {
            "tol_id": 1.0e-2,
            "tol_ext_near": 1.0e-16,
            "fact_type": "Joint",
            "symmetry": "NoSymm",
        },
    }
    report = {
        "case_fingerprint": "abc123",
        "created_utc": "2026-11-09T00:00:00+00:00",
        "updated_utc": "2026-11-09T01:00:00+00:00",
        "status": "complete",
        "completed_stages": ["factorization", "gmres", "errors"],
        "operator": definition["operator"],
        "sampling_operator": definition["sampling_operator"],
        "gmres": {
            "solutions_file": "solutions.h5",
            "solution_datasets": {"preconditioned": "/solutions/preconditioned"},
        },
    }
    update_catalog(path, definition, report)
    matches = search_catalog(
        path,
        operator="helmholtz_combined",
        parameter_filters={
            "operator.parameters.expansion_order": 8,
            "sampling_operator.parameters.expansion_order": 4,
        },
    )
    assert len(matches) == 1
    assert matches[0]["output"] == definition["output"]
    assert matches[0]["report"]["gmres"]["solutions_file"] == "solutions.h5"
    assert matches[0]["artifacts"]["solutions"].endswith("/result/solutions.h5")
    assert json.loads(json.dumps(matches[0]["definition"])) == definition
