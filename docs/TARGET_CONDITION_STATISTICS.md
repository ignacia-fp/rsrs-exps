# Original-target condition statistics

An optional statistics stage estimates the Euclidean spectral condition number
of the configured target operator, using checked inverse solves. It is disabled
by default because it can take many full GMRES solves.

Choose `"mode": "rsrs"` (default) for the inexpensive proxy
`norm(A) * norm(RSRS_inverse)`, or `"mode": "target"` to additionally estimate
the original target condition through converged inverse solves. Both remain
estimates. The RSRS proxy may be misleading when the inverse approximation is
poor. The separate factor diagnostic is `norm(RSRS) * norm(RSRS_inverse)`;
it describes the represented approximate matrix, not individual LU blocks.

```json
{
  "diagnostics": {
    "target_condition": {
      "mode": "target",
      "max_iterations": 40,
      "inner_tolerance": 1e-10,
      "outer_tolerance": 1e-3,
      "inner_cycles": 100
    }
  }
}
```

The earlier `"enabled": true/false` spelling remains supported as an alias
for target/RSRS mode; conflicting settings are rejected. Existing factor
diagnostics remain available in target mode as well.

For a separate diagnostic, leave the ordinary case in its default RSRS mode
and run:

```sh
rsrs-experiment estimate-condition /path/to/completed/case \
  --max-iterations 40 --inner-tolerance 1e-10 --outer-tolerance 1e-3
```

The equivalent module command is `python -m rsrs_experiments estimate-condition`.
This reads the saved factors, verifies snapshot identity/checksum, assembles
only the target, and writes its independent `target_condition/` report and
checkpoints. It preserves the ordinary case configuration and reports. No
sampling, factorisation or ordinary GMRES statistics are repeated. Optional
`--destination`, `--apply-threads` and `--target-threads` flags control the
separate workspace and execution. An unconverged outer iteration limit gives
exit status 2 and keeps progress for a later continuation.

Power iterations estimate the largest eigenvalues of A^H A and A^-H A^-1.
Every inverse application uses restarted GMRES (restart 40), accelerated by
the RSRS inverse or its adjoint. The original target, not its preconditioned
product, defines every inverse solve and true-residual check. A converged
estimate requires both outer normal-operator relative residuals below the
configured outer tolerance, and every inner true relative residual at most
twice the inner tolerance. This remains an iterative estimate, not an exact
or certified condition number. A small solve residual is not a bound on
solution error without conditioning information.

Completed outer iterations are saved under `target_condition/`. Intermediate
unconverged estimates are explicitly labelled. Both real and complex targets
are supported; complex adjoints use conjugate transposes. An adjoint
consistency check precedes iteration.

The combined report records `target_condition`, and a converged result adds
`errors.condition_target_estimate_2`. Time is recorded separately as
`timings_seconds.target_condition`; it is excluded from factorisation,
GMRES solve timings and break-even setup cost. Ordinary error/GMRES reports
are persisted before this optional stage starts.

Set `resume: true` to add this diagnostic to a completed case without repeating
sampling, factorisation, GMRES or the ordinary errors. This option is excluded
from the scientific case fingerprint. Target configuration remains checked
against its condition checkpoint, and normal factor-snapshot checks apply.
Resume uses the saved outer vector pair; an interrupted inner solve repeats.
Changing inner/outer tolerances requires a separate condition workspace;
increasing the outer iteration limit can continue an unconverged estimate.

The standalone `scripts/estimate_target_condition.py CASE_DIRECTORY` uses the
same numerical routine. Factorisation-only timing sweeps skip this stage.
