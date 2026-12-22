# RSRS experiments

This repository is the Python-facing experiment layer for RSRS. It prepares
and validates samples, renders reproducible experiment bundles, runs
factorisations, computes errors and solves, and produces plots and reports.

The refactoring separates four responsibilities:

- `so-kernels` (a sibling repository) provides Python operators backed by
  Bempp-cl, Bempp-rs, and KiFMM.
- `bempp-rsrs` (the sibling `../rsrs` repository) owns the Rust
  factorisation and factor application.
- `python/rsrs_experiments` owns sampling, validation, orchestration, GMRES,
  reporting, and plotting.
- `bempp_rsrs` exposes sample-fed factorisation, factor application, ranks,
  timings, effort, and memory statistics from the sibling Rust repository.

This repository is Python-only. Rust factorisation code and its PyO3 binding
live in `../rsrs`; new experiments use the versioned JSON/Python configuration
layer rather than adding one-off drivers.

## Development setup

The reproducible Linux environment is described by `Dockerfile` and
`compose.yaml`:

```bash
docker compose build
docker compose run --rm dev
```

For a native environment, use:

```bash
bash scripts/install.sh
source .venv/bin/activate
source .rsrs-env.sh
```

The installer supports Linux, macOS, and module-based clusters. On clusters,
load the required compiler/Python/BLAS/HDF5 modules first and omit
`--install-system-packages`; set `AUTO_FETCH_REPOS=0` for offline operation.

On systems with multiple BLAS implementations, select the LP64 BLAS used to
build RSRS before setup. The generated environment file preserves the same
runtime search path:

```bash
RSRS_BLAS_LIB_DIR=/path/to/lp64-openblas/lib bash scripts/setup_local.sh
```

For development, install the sibling repositories (`../rsrs` and
`../so-kernels`) in editable mode before installing this package. The
optional `external/` tree is retained only for reproducible legacy fixtures;
new cases do not import it.

On a cluster, `scripts/setup_local.sh` can bootstrap a fresh checkout. By
default it initializes the external submodules and clones RSRS from the
`perf/level-budget-workspaces` branch of modular RSRS (pinned at `3239d51`) into the ignored `.deps/src/` directory when the RSRS sibling checkout is not present, and fetches the optimized so-kernels revision `45c9e75` into `.deps/src/` by default. The default installation also fetches the optimized Bempp-cl (`9ac86a1`) and KiFMM (`3c0328a`) repositories separately from the original submodules. KiFMM is built with SLEEF, OpenBLAS and host SIMD instructions.

```bash
bash scripts/setup_local.sh --python python3.10
source .venv/bin/activate
source .rsrs-env.sh
```

Set `AUTO_FETCH_REPOS=0` for an offline installation, or set `RSRS_ROOT` and
`SO_KERNELS_ROOT` to existing checkouts. `LOCAL_BEMPP_DIR` and `LOCAL_KIFMM_DIR`
select existing optimized backend checkouts. The generated `.rsrs-env.sh`
exports `BEMPP_KIFMM_LIBRARY` for the same compiled library. `KIFMM_FEATURES`
and `KIFMM_RUSTFLAGS` override the native build settings. The RSRS package
dependency is pinned to the tested modular refactoring commit.

The legacy submodule revisions remain available for historical comparisons.
To use them explicitly, set `LOCAL_BEMPP_DIR=$PWD/external/bempp-cl`,
`LOCAL_KIFMM_DIR=$PWD/external/kifmm-for-rsrs` and `KIFMM_BUILD_MODE=legacy`
before running setup. The optimized so-kernels integration uses the native
Bempp-cl adapter, so normal sampling does not require `kifmm_py` installed.

## Create experiments

Copy `configs/experiment_bundle_template.json`, fill in its `DEFAULTS`,
`TESTS`, `BUNDLES`, and `GENERATE` sections, then run:

```bash
rsrs-experiment build configs/my_experiments.json
```

This creates a dated `.sh` or `.sbatch` file. An individual test and a bundle
use the same configuration format. Print the numbered option catalog with:

```bash
rsrs-experiment options
```

See [Experiment bundles](docs/EXPERIMENT_BUNDLES.md) for configuration and
GMRES modes, including reuse of one unpreconditioned solve across a bundle.

## Sampling

Sampling is target-based and resumable. Existing compatible rows are reused;
only missing rows are generated:

```bash
rsrs-experiment sample \
  --operator biegrid_complex_nonsymmetric \
  --parameters '{"cells_per_axis": 16}' \
  --samples 4000 \
  --workers 8 \
  --batch-size 10 \
  --blas-threads 4 \
  --openmp-threads 1 \
  --validate sampled \
  --output results/sample_cache/my_case
```

Sampling profiles record operator assembly, worker startup/warm-up, steady-state
matvec time, validation, consolidation, throughput, and per-worker settings.
The product `workers * blas_threads` should normally fit the allocated CPU
count; process isolation remains enabled so ExaFMM workers never share runtime
files.

Validation may be disabled, sampled quickly, or applied to every row. Python
never asks RSRS to sample implicitly: insufficient rows produce a structured
error so the user can choose whether to extend the cache and rerun.
In JSON cases, `sampling.save_samples=false` keeps the generated samples only
for the duration of that experiment; `true` retains the resumable cache.
For memory-constrained runs, `sampling.storage="hdf5"` writes the sketches to
the native RSRS cache format; the Rust working cache then releases inactive
DOF columns level by level. Ephemeral runs select this format automatically.

See [Python experiment pipeline](docs/PYTHON_EXPERIMENT_PIPELINE.md) and
[Python-first RSRS architecture](docs/PYTHON_RSRS_ARCHITECTURE.md) for the
sample layout and ownership boundaries.

## Native hand-off and bundles

Sketch-only caches generated by the current sampler record a deterministic
test-row recipe. The runner automatically passes those sketches and seeds to
native RSRS, which regenerates test rows in Rust without a second dense copy.
Full and legacy caches continue to use the original four-array hand-off.
Select `"execution": {"sample_handoff": "arrays"}` to force the latter, or
`"sketches"` to require seed regeneration, or `"hdf5"` to force the compact
out-of-core working-cache path. Build the RSRS Python extension with HDF5 support
on the cluster using `BUILD_RSRS_HDF5=1 bash scripts/setup_local.sh`.

The `rsrs.oversampling` setting accepts an additive row count such as `8`
or the historical percentage as `{"legacy_percentage": 8}`. For a base
budget `s`, the latter adds `8 * floor(s / 100)` rows, including zero when
`s < 100`. For tolerance selection, `s` is the active target size plus its
active near-field size including the target. Fixed-rank planning uses its
rank-limited base and retains the historical rounding of additive padding to
a multiple of five. The native JSON key is `sampling.oversampling`.

Complex sampling defaults to independent unit-variance circular Gaussian Y
and Z probes. For a general matrix the sampler applies the algebraic transpose
to the Z probes. Sample validation also checks the bilinear transpose identity.
The raw HDF5 cache uses bounded DOF chunks and separate real and imaginary
datasets. Mutable checkpoints tile sample rows by the configured workspace
column block width. Native numerical panels use column-major RLST storage.

With HDF5 and `sampling.sample_use="level_budget"`, each case activates
cached sketch rows as its level budget grows. Additional rows replay the
completed ID and LU updates in batch order. The mutable workspace discards
eliminated DOF columns after each level. The immutable sketches can be reused
across cases with different tolerances. The live console reports the selected
raw row count, working prefix, and elapsed time for row activation.

Native level checkpoints can be enabled with
`execution.checkpoint_directory`. They are published atomically after each
completed level and contain the active-column map and timing/sample counters.
After a successful factorization, the runner also writes
`factor_snapshot.json` in that directory. A later run reuses that complete
factor snapshot by default (`execution.checkpoint_resume: true`), recreating
the requested Rayon apply pool. Set it to `false` to force refactorization.
The factor snapshot is portable JSON and materializes pivot storage, so it is
larger than an in-memory LU representation. For HDF5 hand-offs, the runner
also reopens the matching compacted workspace generation and restores the
completed cycles before continuing at the recorded next level. Array/sketch
hand-offs still use complete-factor snapshots only because they do not retain
a persistent transformed workspace.
When memory profiling is enabled by checkpointing, timing output also includes
`checkpoint_memory` points and writes `checkpoint_memory.png`/`.pdf`, showing
resident and peak RSS at each completed level.

To run several parameter cases in one Python process and reuse identical
physical operators, put them in an array (or `{ "cases": [...] }`) and run:

```bash
rsrs-experiment run-bundle cases.json
```

With saved samples, rerun the same bundle and output directory after an
interruption. The runner persists each pending sampling request before it starts
work, reuses matching completed batches, validates the assembled rows, and
publishes the HDF5 cache before clearing the request. For runs with separate
sampling and target operators, the runner builds the target after factorization
for GMRES and error diagnostics. To keep one live console log across restarts,
append the command output with `>>console.log 2>&1`.


## Tests

With the development dependencies installed:

```bash
python -m pytest tests -q
```

The current implementation checklist is maintained in
[Refactor requirements](docs/REFACTOR_REQUIREMENTS.md).

### Supported plotting scripts

The supported post-processing entry points are:

- `plot_f16_rcs_combined_polar.py` and `replot_rcs_from_csv.py` for RCS;
- `plot_f16_total_field_planes.py` and `render_f16_fields_paraview.py` for
  field maps and VTU output;
- `assemble_f16_paraview_fields.py` and `combine_f16_polar_rcs.py` for
  assembling publication panels.

GMRES residual plots are available through `rsrs-experiment plot-errors`.

### Sample-budget planner

Cases use the Bempp-compatible octree planner by default. Fixed-rank cases may
request the optional Tetraleaf topology planner by adding
`"planner_backend": "tetraleaf"` to the RSRS options and building the native
binding with `--features tetraleaf`. This is a preflight only: the native
factorization still receives the same nested RSRS configuration and supplied
sample arrays. Tolerance-ranked cases remain data-dependent and are checked by
the factorization itself.

### Optional native HDF5 support

The setup script detects macOS and Linux HDF5 installations when
`BUILD_RSRS_HDF5=1` is requested. The Rust HDF5 binding currently requires an
HDF5 1.x installation (for example the cluster's `hdf5/1.14.6` module):

```bash
BUILD_RSRS_HDF5=1 ./scripts/setup_deps.sh
```

On Linux, load the HDF5 module first if necessary. On macOS, the script uses
Homebrew's `hdf5` prefix. HDF5 2.x is rejected with a clear diagnostic rather
than failing later inside Cargo.

The disk-backed working cache currently stores double-precision formats only:
real `float64` and complex `complex128`. The Python API rejects `float32` and
`complex64` HDF5 requests explicitly; use the in-memory sample path for those
scalar types until conversion-backed storage is implemented.

### Resuming a case

Set the top-level JSON field `"resume": true` on a case or on individual bundle
entries and use the usual `run-case` or `run-bundle` command. You can enable
this after an interruption. It does not change the scientific case fingerprint.
For a new resumable case the default checkpoint directory is `output/checkpoint`.
HDF5 working caches support checkpoints at completed factorisation levels.

A completed native factor snapshot and its metadata let the runner assemble
the diagnostic operator without opening the raw sketch cache. Keep the case
definition, reports, checkpoint, and `solutions.h5` together. The runner
publishes solve reports before estimating errors. It also saves completed
right-hand sides by solver variant, diagnostic groups, and individual spectral
estimates in `stages/`. An interrupted GMRES solve or spectral estimate starts
again from the beginning of that solve or estimate. Set
`RSRS_DIAGNOSTIC_BATCH_SIZE=1` for one target-operator column at a time on
memory-constrained machines. The number and seeds of the probes stay the same.

On resume you can change the mutable workspace directory, HDF5 LRU size,
column-block width, tile budget and adaptive cache settings. The frozen case
and its fingerprint stay together. The runner records the requested settings
in `resume_settings.json`. A level restart requires both its compact workspace
and its matching factors. An in-memory handoff can restart from committed raw
sketches. A completed factorisation can skip the sample workspace entirely.
Keep separate output directories when measuring alternative configurations from
scratch. The `scripts/benchmark_biegrid_workspaces.py` driver does this for
arrays, sketches, two fixed HDF5 cache sizes and an adaptive HDF5 cache.

## Experimental native FMM backends

[KiFMM/Tetraleaf experiment configuration](docs/TETRALEAF_BACKENDS.md) describes separate sampling/target backends, thread budgets, immutable raw caches, mutable per-level workspaces and the matched native validation tools. Tetraleaf is opt-in; it is independent of the similarly named RSRS planner option.
