"""Matrix-free estimates of the original discrete target spectral condition number."""
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import gmres


def condition_configuration(value=None):
    """Validate optional statistics settings without doing numerical work."""
    settings = dict(value or {})
    enabled = settings.pop("enabled", None)
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("target_condition.enabled must be a boolean")
    mode = settings.pop("mode", "target" if enabled else "rsrs")
    if mode not in ("rsrs", "target"):
        raise ValueError("target_condition.mode must be 'rsrs' or 'target'")
    if enabled is not None and enabled != (mode == "target"):
        raise ValueError("target_condition.mode and enabled disagree")
    result = {
        "mode": mode,
        "enabled": mode == "target",
        "max_iterations": settings.pop("max_iterations", 40),
        "inner_tolerance": settings.pop("inner_tolerance", 1e-10),
        "outer_tolerance": settings.pop("outer_tolerance", 1e-3),
        "inner_cycles": settings.pop("inner_cycles", 100),
    }
    if settings:
        raise ValueError(f"unknown target-condition options: {sorted(settings)}")
    if not isinstance(result["enabled"], bool):
        raise ValueError("target_condition.enabled must be a boolean")
    for key in ("max_iterations", "inner_cycles"):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"target_condition.{key} must be a positive integer")
    for key in ("inner_tolerance", "outer_tolerance"):
        result[key] = float(result[key])
        if not np.isfinite(result[key]) or not 0 < result[key] < 1:
            raise ValueError(f"target_condition.{key} must lie strictly between zero and one")
    return result


def estimate_condition(operator, preconditioner, directory, *, max_iterations=40,
                       inner_tolerance=1e-10, outer_tolerance=1e-3, inner_cycles=100):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n = operator.shape[0]
    if operator.shape != (n, n) or preconditioner.shape != (n, n):
        raise ValueError("condition estimation requires square matching operators")
    complex_values = np.issubdtype(operator.dtype, np.complexfloating)
    rng = np.random.default_rng(91277)
    report_path = directory / "condition_report.json"
    state_path = directory / "iteration_state.npz"
    report = {"status": "running", "dimension": n, "inner_tolerance": inner_tolerance,
              "outer_tolerance": outer_tolerance, "iterations": [], "solves": [],
              "definition": "Euclidean condition number of the configured discrete target; not the factor condition number",
              "method": "power iteration on A^H A and A^-H A^-1 with residual-checked GMRES"}
    start = 0
    if state_path.exists() and report_path.exists():
        report = json.loads(report_path.read_text())
        if (report["dimension"] != n or report["inner_tolerance"] != inner_tolerance
                or report["outer_tolerance"] != outer_tolerance):
            raise ValueError("condition checkpoint settings do not match")
        with np.load(state_path) as state:
            v, w = state["v"], state["w"]
            start = int(state["next_iteration"])
    else:
        v = rng.standard_normal(n)
        w = rng.standard_normal(n)
        if complex_values:
            v = v + 1j*rng.standard_normal(n)
            w = w + 1j*rng.standard_normal(n)
        v /= np.linalg.norm(v)
        w /= np.linalg.norm(w)
    started = time.monotonic()
    check_rng = np.random.default_rng(9821)
    x, y = check_rng.standard_normal((2, n))
    if complex_values:
        x = x + 1j*check_rng.standard_normal(n)
        y = y + 1j*check_rng.standard_normal(n)
    lhs, rhs = np.vdot(y, operator @ x), np.vdot(operator.H @ y, x)
    defect = float(abs(lhs-rhs)/max(abs(lhs), abs(rhs), np.finfo(float).tiny))
    report["target_adjoint_relative_defect"] = defect
    if not np.isfinite(defect) or defect > 1e-6:
        raise ValueError("target adjoint failed consistency check")

    def save():
        tmp = report_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(report_path)

    def inverse(rhs, adjoint=False):
        target = operator.H if adjoint else operator
        pc = preconditioner.H if adjoint else preconditioner
        count = 0
        solve_started = time.monotonic()
        def callback(residual):
            nonlocal count
            count += 1
            if count == 1 or count % 20 == 0:
                print(f"[condition][gmres] adjoint={adjoint} iteration={count} preconditioned_residual={residual:.5e} elapsed={time.monotonic()-solve_started:.1f}s", flush=True)
        solution, info = gmres(target, rhs, M=pc, rtol=inner_tolerance, atol=0,
                               restart=40, maxiter=inner_cycles, callback=callback, callback_type="pr_norm")
        residual = float(np.linalg.norm(target @ solution - rhs) / np.linalg.norm(rhs))
        record = {"adjoint": adjoint, "iterations": count, "info": int(info),
                  "true_relative_residual": residual, "seconds": time.monotonic()-solve_started}
        report["solves"].append(record)
        save()
        print(f"[condition][solve] {json.dumps(record)}", flush=True)
        if info != 0 or not np.isfinite(residual) or residual > 2*inner_tolerance:
            raise RuntimeError("inverse solve failed required true-residual check")
        return solution

    try:
        for iteration in range(start, max_iterations):
            av = operator @ v
            z = operator.H @ av
            lambda_max = float(np.vdot(av, av).real)
            max_residual = float(np.linalg.norm(z-lambda_max*v) / np.linalg.norm(z))
            iw = inverse(w)
            iz = inverse(iw, adjoint=True)
            lambda_inverse = float(np.vdot(iw, iw).real)
            inverse_residual = float(np.linalg.norm(iz-lambda_inverse*w) / np.linalg.norm(iz))
            sigma_max = np.sqrt(lambda_max)
            inverse_norm = np.sqrt(lambda_inverse)
            row = {"iteration": iteration+1, "sigma_max_estimate": sigma_max,
                   "inverse_norm_estimate": inverse_norm, "sigma_min_estimate": 1/inverse_norm,
                   "condition_2_estimate": sigma_max*inverse_norm,
                   "max_normal_relative_residual": max_residual,
                   "inverse_normal_relative_residual": inverse_residual,
                   "session_elapsed_seconds": time.monotonic()-started}
            report["iterations"].append(row)
            report.update(row)
            v, w = z/np.linalg.norm(z), iz/np.linalg.norm(iz)
            tmp = state_path.with_suffix(".tmp.npz")
            np.savez(tmp, v=v, w=w, next_iteration=iteration+1)
            tmp.replace(state_path)
            save()
            print(f"[condition][outer] {json.dumps(row)}", flush=True)
            if max(max_residual, inverse_residual) < outer_tolerance:
                report["status"] = "converged_estimate"
                break
        else:
            report["status"] = "iteration_limit_unconverged"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        save()
        raise
    save()
    return report


def estimate_saved_case(output, *, destination=None, apply_threads=None, target_threads=None,
                        max_iterations=40, inner_tolerance=1e-10,
                        outer_tolerance=1e-3, inner_cycles=100):
    """Run a separate diagnostic from saved factors, preserving the case reports."""
    from bempp_rsrs import load_factor_snapshot
    from scipy.sparse.linalg import LinearOperator
    from so_kernels import create_operator
    from threadpoolctl import threadpool_limits
    from .runner import _SingleBlasRsrsFactors, _apply, _adjoint_apply, _file_digest

    settings = condition_configuration(dict(mode="target", max_iterations=max_iterations,
                                           inner_tolerance=inner_tolerance,
                                           outer_tolerance=outer_tolerance, inner_cycles=inner_cycles))
    output = Path(output).expanduser().resolve()
    saved = json.loads((output / "rsrs_report.json").read_text())
    destination = Path(destination).expanduser().resolve() if destination else output / "target_condition"
    destination.mkdir(parents=True, exist_ok=True)
    identity = {"operator": saved["operator"], "case_fingerprint": saved["case_fingerprint"]}
    identity_path = destination / "operator.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("condition checkpoint operator differs")
    identity_path.write_text(json.dumps(identity, indent=2)+"\n")
    snapshot = Path(saved["execution"]["factor_snapshot"])
    metadata = json.loads(snapshot.with_suffix(".meta.json").read_text())
    if (metadata.get("case_fingerprint") != saved["case_fingerprint"]
            or metadata.get("dimension") != saved["dimension"]
            or np.dtype(metadata.get("dtype", saved["dtype"])) != np.dtype(saved["dtype"])
            or metadata.get("sha256") != _file_digest(snapshot)):
        raise ValueError("factor snapshot identity or checksum mismatch")
    if apply_threads is None:
        apply_threads = saved["configuration"].get("threads", {}).get("rayon_threads", 1)
    if target_threads is None:
        target_threads = saved["execution"].get("target_openmp_threads") or 1
    if apply_threads < 1 or target_threads < 1:
        raise ValueError("thread counts must be positive")
    print(f"[condition] loading saved factors; apply_threads={apply_threads} target_threads={target_threads}", flush=True)
    factors = load_factor_snapshot(snapshot, dtype=saved["dtype"], dimension=saved["dimension"],
                                   apply_threads=apply_threads)
    wrapped = _SingleBlasRsrsFactors(factors, dimension=saved["dimension"], dtype=saved["dtype"])
    options = {key: value for key, value in settings.items() if key not in ("enabled", "mode")}
    with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=target_threads, user_api="openmp"):
        native = create_operator(saved["operator"])
        n = saved["dimension"]
        target = LinearOperator((n,n), dtype=np.dtype(saved["dtype"]),
                                matvec=lambda x: _apply(native,x), rmatvec=lambda x: _adjoint_apply(native,x))
        return estimate_condition(target, wrapped.aslinearoperator(inverse=True), destination, **options)
