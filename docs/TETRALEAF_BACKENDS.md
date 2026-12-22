# Native FMM backend experiments

The native Python runner and modular RSRS accept KiFMM and the experimental
Tetraleaf bridge from the optimised Bempp-cl fork. See so-kernels'
`docs/TETRALEAF.md` for the independent native build. Installing the Python
extra alone does not compile the bridge. Existing cluster runs and caches do
not need an upgrade.

In declarative configurations, `fmm_backend: "tetraleaf"` (or option 1)
sets the native backend for compatible point/Bempp operators. The choice is
copied into both resolved operator specifications. Per-operator
`parameters.fmm_backend` overrides it, allowing different sampling and target
backends. `planner_backend` is a separate RSRS tree-planner option; it is not
the FMM selector. Omitting the new selector preserves current defaults.

For direct `run-case` JSON, set `fmm_backend` **inside each operator's
parameters**, as in the examples. Tetraleaf tolerance/degree are independent
of KiFMM order/ncrit. Choose the target operator and sampling accuracy
separately and validate both against independent direct/dense actions.

Use complex Gaussian tests for complex operators. The suite stores Y=A U and
Z=A.T V with their deterministic test-generation recipe. This is equivalent
to adjoint sketches after conjugating both the Z test and result. Native
adjoint methods must not replace the suite's algebraic transpose interface.
Automatic sketch-family selection now follows the declared RSRS symmetry:
general RSRS always requests both families even for collocated point kernels.
An old Y-only cache cannot serve a general factorisation; use a separate cache
or explicitly select the appropriate symmetric algorithm. Existing caches
are never rewritten to change their algebraic convention.

For bundles, use one immutable raw sketch cache per **identical sampling
operator**; append new raw sketches as levels request them. Give every RSRS
case its own mutable compact workspace and checkpoints. Cache fingerprints
already include backend, accuracy and native thread/batch options embedded
in the operator spec, and do not depend on requested row count. Tests are
regenerated rather than permanently stored. Do not reuse old KiFMM sketches
under a Tetraleaf cache identity.

The examples use per-level budgets, inherited minimum rank, six-vector
sampling, double precision, one sampling process with twelve native workers,
and six factorisation workers with one-thread BLAS. Change these independently
for the allocated hardware. Older native worker-workspace caches could
deadlock under nested Rayon scheduling, so portable examples disable
`reuse_worker_workspaces`. RSRS `fbb6ab3` includes a nonblocking scratch-cache
fallback and has passed the corresponding real/complex native tests;
calibrated installations may enable reuse. This does not disable compaction
or tiling. See `IRENE_CACHED_REFRESH.md` for the isolated cluster workflow.

```
rsrs-experiment check-backends --fmm-backend tetraleaf --output provenance.json
rsrs-experiment run-case configs/sampling/tetraleaf_helmholtz_sphere.json
```

`scripts/benchmark_native_backends.py` compares widths 1/2/3/6 on fixed point
or closed-sphere CFIE probes, checks direct/dense forward, transpose and
adjoint actions, and records native provenance, setup, first-use/warmed
times and process RSS. Run candidates sequentially in fresh processes.
Both backends must pass the same accuracy gate; equal order/tolerance labels
do not imply equal achieved accuracy. RSRS error estimates should also be
checked against dense norms on a small end-to-end experiment before promotion.


Experimental checkpoint storage is selected independently using
`execution.factor_snapshot_format: "segments"`. This requires a native build
advertising the segments format. Completed factor payloads are immutable
binary segments, with checksums and a small atomically published manifest.
The existing JSON format remains the default and readable. Changing the
format or memory budget does not change mathematical resume compatibility.
This option does not alter immutable raw sketches or workspace compaction.
Performance and interruption recovery must be validated before promotion.


`execution.apply_commit_policy` chooses `serial` (default), `auto`, or
`planned` for factor applications. `auto` uses cached destination ownership
for larger commits and the serial path for small ones. `planned` forces the
experimental path and is intended for calibration. Both alternatives require
a native build advertising `application_commit_policies()`. The 10k real and
complex tests preserve all output bits; automatic commits improve some wider
RHS panels but retain additional indexing memory. Select a policy using actual
forward/inverse timing and RSS measurements on the target host. This execution
option is excluded from mathematical checkpoint identity.
