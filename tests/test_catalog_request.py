import json
from pathlib import Path

from rsrs_experiments.catalog import search_catalog_request, update_catalog


def test_fill_in_catalog_request_ignores_null_fields(tmp_path: Path):
    catalog = tmp_path / "experiments.sqlite"
    output = tmp_path / "result"
    definition = {
        "name": "f16",
        "output": str(output),
        "operator": {
            "operator_type": "bempp_cl_helmholtz_combined",
            "parameters": {"kappa": 1.73913, "expansion_order": 8},
        },
        "sampling_operator": {
            "operator_type": "bempp_cl_helmholtz_combined",
            "parameters": {"kappa": 1.73913, "expansion_order": 4},
        },
        "rsrs": {"tol_id": 1.0e-2, "tol_ext_near": 1.0e-16},
    }
    report = {
        "case_fingerprint": "abc",
        "status": "complete",
        "operator": definition["operator"],
        "sampling_operator": definition["sampling_operator"],
        "completed_stages": ["factorization"],
    }
    update_catalog(catalog, definition, report)
    request = json.loads(
        json.dumps(
            {
                "catalog": str(catalog),
                "query": {
                    "formulation": "bempp_cl_helmholtz_combined",
                    "kappa": None,
                    "parameters": {
                        "operator.parameters.expansion_order": 8,
                        "sampling_operator.parameters.expansion_order": 4,
                        "rsrs.leaf_size": None,
                    },
                },
            }
        )
    )
    rows = search_catalog_request(request)
    assert len(rows) == 1
    assert rows[0]["name"] == "f16"
