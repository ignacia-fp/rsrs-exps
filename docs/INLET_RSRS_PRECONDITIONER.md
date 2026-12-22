# Parallel RSRS preconditioning pilot for the inlet inverse norm

The production study and all of its jobs remain unchanged. This pilot uses
the smallest production band and first anchor: **k=27.6920, P4/P3,
36,068 triangles, 288,544 P4 DOFs**, on the existing band-30 uniform mesh.
Start RSRS at **ID tolerance 1e-2**. It is an independent experiment, not a
replacement for the active anchors or a smaller-space surrogate.

The production code was read locally and copied directly from Irene into
the private pilot reference directory. In particular, this concerns
`scan.py::P4Family.operator`, `P4Family.strong`, `P4Family.solve`,
`refine.py`, `inverse_ritz.py`, `qo_computation.py`, `mesh_family.py` and
`unrestarted_gmres.py`. The private snapshot includes the required
`engine_inlet.geo` and `helpers` source files. No production source is edited.

## Paths, revisions and jobs

Validated upgraded installation:

```
/ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/rsrs-refresh-20261222
```

It passed 86 faer-enabled core tests, four HDF5 tests, both point backends'
complex batch/scalar and adjoint checks, and an end-to-end BIEGrid runner
validation. RSRS is `fbb6ab3284cbf9d28d62cb7f869a026d5dd43227`, on
`perf/tetraleaf-inspired`, preserving the modular RSRS implementation.
RLST is `8a916036`. The suite runtime is `f817bfb`; its published
`native-rsrs-python-runner` workflow update is `17e7fa6`.
Bempp-cl is the experimental Tetraleaf branch plus small-cloud correction
`7429152`. The validated Tetraleaf native bridge is copied privately from
the production platform; both native backends remain selectable.

The pilot adds so-kernels `74281db`, which exposes a versioned
`python_operator` factory for reconstructing composite operators in spawned
sampling workers. It is a private source overlay; it does not change the
upgraded installation or any active job. Adapter, reference source, geometry
and native-library identities are recorded/checked for cache compatibility.

Remote pilot:

```
/ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/inlet-rsrs-k27692-tol1e2
```

Mutable workspaces and sampling temporary files are under:

```
/ccc/scratch/cont003/gen18004/fierroma/inlet-rsrs-k27692-tol1e2
```

The validation workspace and production workspace have different paths.
Raw sketches, factors, reports and final norm checkpoints remain in the
private work directory for reuse.

- Small P4 validation: **6548752**, 16 cores, two-hour limit; 440 triangles,
  3,520 P4 DOFs, k=9.9, the existing validated inlet mesh. It compares
  preconditioned and unpreconditioned manufactured forward/physical-adjoint
  solves and checks true residuals. At the last direct check it had begun
  sampling, initially requesting 354 rows in six-vector batches.
- Full pilot: **6548761**, 64 cores, 24-hour limit, dependent on validation
  termination and guarded by the `validation-complete` success marker.
  It cannot proceed merely because a failed validation terminated.
- The earlier validation attempt only lacked the copied geometry asset;
  its failed log is preserved. The superseded full-pilot dependency exited
  at its guard. Do not revive those failed dependencies.

Local sources: `target/native/inlet-rsrs-preconditioner`.
The implementation is also being recorded under
`rsrs-exps/scripts/inlet_rsrs` with its synthetic adjoint test.

## The operator and the preconditioners

The production operator is the full regularised Neumann weak operator B(k)
on P4, assembled through P3. It is **not the F16 CFIE**. With P4 mass M,
the driver uses A=M^-1 B and its physical-M adjoint A†=M^-1 Bᴴ. The
existing norm is ||A^-1|| in the M inner product.

The RSRS factorisation P approximates **B**, which retains the original P4
coefficient ordering and geometric locality. The left preconditioners are:

```
forward strong solve:          C   = P^-1 M
physical-adjoint strong solve: C†p = P^-H M
```

The second expression is not the Euclidean conjugate transpose of the
first: Cᴴ=M P^-H. Reversing that order changes the preconditioned system.
`inlet_rsrs_operator.strong_preconditioners` implements both and their
correct Euclidean `rmatvec`/`rmatmat` actions. An independent complex,
non-normal matrix with non-diagonal positive-definite mass verifies these
identities and their adjoints to floating-point accuracy.

Sampling uses B and its algebraic transpose:

```
B.T @ X = conjugate(B.H @ conjugate(X))
```

The suite retains its standard complex-Gaussian test recipe, Y/Z convention,
immutable sketch cache and compact mutable per-level workspace. P4 tree
coordinates come from the actual oriented quartic local-to-global nodal map,
with shared-node consistency checks; they are not duplicated face centres.

## Starting configuration

- Keep production Tetraleaf, double precision, tolerance **1e-8**, quadrature
  **12/10**, six-vector capacity and the exact full P4/P3 operator.
- General complex RSRS, tolerance **1e-2**, inherited minimum parent-rank
  policy, leaf size **50**, maximum depth **16**. Do not inherit the F16
  depth-seven cap.
- Automatic per-level sampling; no fixed sample target or maximum. The
  native planner requests rows, the suite appends six-vector batches and
  validates each completed extension. Oversampling uses the current legacy
  **8%** rule and diagonal padding **16**. Report actual rows and ranks.
- Use **LU least-squares extraction** as the conservative numerical
  reference, with the historical 1e-16 settings. This is not a claim that
  Cholesky is unsuitable; calibrate regularised Cholesky separately rather
  than copying the F16 regularisation into a different operator blindly.
- Dense policy **mixed1**, single-thread BLAS/OpenMP, TBB for Numba,
  64 native workers for full sampling/factorisation. Avoid nested OpenMP.
- Hybrid HDF5 sample handoff, compact workspace, **48 GiB** LRU/workspace
  budget, **512 MiB** batch scratch limit, tiling and worker scratch reuse.
  This prioritises fitting the node; runtime I/O is explicitly reported.
- Segmented per-level checkpoints, retention one, serial factor commits.
  Restore saved factors with **16 application workers** for the solve/norm
  process. This is an explicit starting budget, not a calibrated optimum.

The first full forward RHS exactly reproduces the anchor setup: the physical
Neumann dipole at (1.88,0,0), x direction, plus 0.2 times the seed-781 random
mode, with the same physical normalisations. The adjoint RHS is the
normalised converged forward solution, following the anchor progression.
Forward/physical-adjoint pilot GMRES uses rtol=1e-7 with a 1,000-iteration
pilot limit and checks the true physical residual. It saves a P4 right mode.

The norm stage reuses the production `refine.py` full inverse-Ritz algorithm
with only its inner solver replaced. Inner rtol remains **1e-9**; the
production true-residual, independent-direction and Ritz-residual checks
remain. At most ten inverse-normal applications are attempted in the first
pilot. An iteration-limit result must not be labelled a converged norm.

## Reading results and continuing

Activate the pilot environment in a new allocation, not inside an existing
production job:

```bash
source /ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/inlet-rsrs-k27692-tol1e2/environment.sh
```

Main files are `validate.log`, `pilot.log`, `case.json`,
`factorisation/rsrs_report.json`, `factorisation/checkpoint`,
`factor-probe-report.json`, `solve-report.json`, `modes.npz`,
`norm-result.csv` and `norm-result.checkpoint`. Sampling and factorisation
use the standard suite runner. `resume:true` and the saved factors/raw
sketches permit recovery; keep the case and source identities consistent.

The local live snapshot is
`target/native/inlet-rsrs-preconditioner/irene-live.log`.
The F16/sweep snapshot is
`target/native/f16wt-tolerance-bundle/irene-live.log`.

Report sampling/setup, factorisation including/excluding measured I/O,
checkpoint/load costs, preconditioner application cost, inner iterations,
true physical residuals, norm convergence and peak RSS. The user's original
27.6920 baseline had completed 350 iterations at about 10.4 s/iteration;
it had not yet converged, so this alone cannot establish an exact solve-time
speedup or break-even RHS count.

Do not replace the physical norm estimator with the norm of RSRS factors or
of a preconditioned matrix. The factors accelerate the inner true-operator
solves only. Do not overwrite production modes, caches, CSVs or checkpoints.
This pilot does not start larger frequencies or cases.
