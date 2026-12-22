# Isolated cached cluster validation

The December 2026 refresh uses the standard `run_case`/`run-case` runner.
Scripts under `scripts/*irene_refresh*` orchestrate configurations, compute
allocations and reports; they do not implement another factorisation.
Existing runs, operator configurations and immutable cache producers stay
on their original installation.

The matching Rome build/validation/activation and scheduler templates are
in `scripts/irene/refresh`. Their default paths deliberately select the
separate dated prefix. The source payload contains RSRS `fbb6ab3`,
so-kernels `66bcec9`, the suite's `f817bfb` runtime modules and Bempp-cl
`7429152` (including the small-cloud correction). Generate Cargo vendor
sources from the locked RSRS checkout and unpack them on scratch; put the
pure-Python suite/so-kernels/Bempp wheels under `wheels`. The base platform
provides Python, MPI, BLAS, HDF5 and the independently validated native
KiFMM/Tetraleaf libraries. The build script compiles the RSRS extension on
Rome, runs Rust/HDF5 tests, copies native libraries privately, and performs
the final operator/runner validation before publishing its completion marker.

The installation is a separate prefix. Cargo vendor trees and build targets
live on the project's scratch filesystem. Reusable sources, installation
manifests and scientific outputs live on work. Activate the new prefix only
for new jobs. A completed installation marker is required by every benchmark
job, since the scheduler's `-a` dependency waits for termination, not success.

`prepare_irene_refresh.py sweep ROOT PREVIOUS` preserves all 36 original
factorisation cases as anchors: three workspace layouts, four dense backend
policies and three repetitions. Eight additional full-cache cases screen
compact/full-width layouts against those backends. The two eligible winners
receive two more repetitions each, giving 48 factorisations. Only strategies
with three numerically valid measurements can win the final selection.
The old cache prefix and old deterministic action reference remain unchanged.
Full-cache candidates have a separate reference; using more samples changes
the numerical approximation and must not be presented as a same-policy speedup.

The completed F16wt producer's cache is copied to a frozen scratch directory,
after all three original tolerance runs finish. Tests remain regenerated from
their recorded complex random recipe; only raw sketches are cached. Every
new tolerance uses all final cached rows without additional sampling. Each
case owns a separate mutable compact workspace. The handoff uses RAM when a
conservative estimate plus a 64-GiB reserve fits 180 GiB, and otherwise uses
a hybrid HDF5 workspace on scratch. A hybrid choice still has runtime I/O;
the report records it rather than assuming it disappeared.

The full-cache LU sweep selects an initial scheduling candidate. A second,
small screen measures six Cholesky configurations on the F16wt 1e-2 problem
with the original regularisation, repeats the two eligible winners, and
selects by median time within the memory budget. This avoids assuming the
best LU backend is also the best regularised Cholesky backend. Final-only
segmented snapshots preserve recovery without writing factors after every
level. Parameters governing rank, regularisation and physical operators
remain unchanged by these execution choices.

`calibrate_irene_refresh_apply.py` restores one factor collection in fresh
processes, comparing 4/16/64 outer workers, serial/automatic commits and
1/6/30 RHS panels for forward/inverse N/T/H actions. First and warmed times
are separate; factor loading is excluded. Current freshly computed factors
retain their factorisation pool, so the full-run commit choice is selected
at its actual 64-worker budget. Smaller restored pools are reported as
alternatives, not silently applied by an ignored configuration field.

Each factorisation retains its full standard reports: global and per-level
wall times, numerical worker sums, sample-cache reads, mutable-workspace
read/write/compaction, checkpoint export, factor/sample allocation estimates
and measured process RSS. Worker sums are not wall times. Process peak RSS
also includes input handoff and later action validation; it is reported
alongside native factorisation peak RSS. Checkpoint JSON/segment exports and
restoration checks happen outside benchmark factorisation timers.

Finally, `calibrate_irene_refresh_fmm.py` subdivides the validated F16wt linear
surface to retain at least 40 points per wavelength at twice the frequency.
It checks closure and orientation, then compares KiFMM and Tetraleaf with
independent direct quadrature rows, complex transpose/adjoint checks,
batch widths 1/3/6, setup/warmed times and RSS. Each width gets a fresh
process and operator. Sampled gates are 1e-8 for sampling and 1e-10 for the
target; they are not certified operator-norm or discretisation-error bounds.
No double-frequency RSRS sampling is started and no default is changed by
this calibration.

`irene_refresh_cleanup.py` is audit-only unless `--apply` is supplied. It
selects only explicitly named reproducible `vendor` and `build` trees,
verifies copied file counts/sizes and runtime hashes, preserves old paths
with links, and removes only the verified duplicate. Installed libraries,
sources, caches, results and checkpoints are outside its selection. The
batch wrapper archives the old vendor sources as one work-filesystem entry
before relocation and records quota counts before and after. Scratch is
temporary storage; installed runtime libraries remain on work. The cleanup
waits for the original F16wt producer to finish.
