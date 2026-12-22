# Numbered RSRS experiment bundles

Experiment definitions now live in small Python dictionaries. They are kept
separate from sampling, factorisation, and result analysis, so preparing a job
does not execute or modify an experiment.

For normal use, copy the fully documented JSON template
[`configs/experiment_bundle_template.json`](../configs/experiment_bundle_template.json).
You do not need to remember command flags: edit the JSON and run
`rsrs-experiment build your_file.json`.

Start from [`configs/experiment_bundle_example.py`](../configs/experiment_bundle_example.py).
Its four top-level dictionaries are:

- `DEFAULTS`: options shared by every test in the file;
- `TESTS`: named individual tests;
- `BUNDLES`: ordered lists of test names;
- `SLURM`: resource directives used only for `.sbatch` output.

`SHARE_UNPRECONDITIONED=True` controls baseline GMRES reuse across a bundle.

## Individual tests and bundles in the same JSON

`TESTS` is the library of reusable experiments. `BUNDLES` contains ordered
lists of names from `TESTS`. A generation request can select either kind:

```json
"GENERATE": {
  "selection": "intermediate",
  "name": "intermediate_only",
  "kind": "sh"
}
```

or:

```json
"GENERATE": {
  "selection": "f16_all",
  "name": "complete_f16_bundle",
  "kind": "sbatch"
}
```

To generate several scripts at once, make `GENERATE` a list:

```json
"GENERATE": [
  {"selection": "quasi", "name": "quasi_check", "kind": "sh"},
  {"selection": "f16_all", "name": "f16_all", "kind": "sbatch"}
]
```

All three forms reuse the same `DEFAULTS`, `TESTS`, and `BUNDLES`; no test
parameters need to be copied.

## Numbered options

Print the complete, documented catalog with:

```bash
rsrs-experiment options
```

The documented numbers are resolved into the Python-native case schema before
execution. For example, `operator=3` selects the complex nonsymmetric BIEGrid,
`symmetry=0` selects `NoSymm`, and `nonsymmetric_id_combination=1` selects
`Concat`. Run `rsrs-experiment options` for the complete current catalog.

Ordinary numerical values—tolerances, mesh width, kappa, thread counts, and
tree depth—remain explicit. With `leaf_size=None`, adaptive ID uses 50 points
per leaf. Fixed rank `k` uses `4*k`, `6*k`, or `8*k` for `geometry_class` equal
to `square`, `surface`, or `volume`, respectively. An explicit positive
`leaf_size` overrides this policy.

Sampling can use the complete cache or the native conservative budget for each
RSRS level. Set `sampling.sample_use` to `"level_budget"` (or
`sampling.policy` to `"planner_budget"`) to load only the largest planned
prefix and pass the per-level budgets to Rust. The selected budgets and the
resulting numerical errors are recorded in `rsrs_report.json` and
`errors_report.json`. The helper `scripts/compare_rsrs_error_reports.py`
prints a metric-by-metric comparison between two error reports.

## GMRES modes

Set `diagnostics.gmres.mode` to one of:

- `0`: no GMRES;
- `1`: unpreconditioned GMRES only;
- `2`: RSRS-preconditioned GMRES only;
- `3`: both.

Mode `1` is a genuine baseline-only path: Python constructs the physical
operator, runs GMRES, stores the complete residual histories in
`rsrs_report.json`, and exits without loading sample arrays, building an
octree, or constructing RSRS factors.

By default, if a bundle contains the same physical operator and right-hand
sides with different RSRS parameters, the first mode-`3` command remains
“both” and later equivalent commands are rendered as mode `2`. Thus the
unpreconditioned system is solved once. Set `SHARE_UNPRECONDITIONED=False` to
disable this behaviour.

## Error probe batches

Set `diagnostics.error_batch_size` to the maximum number of RHS columns per
diagnostic application. The defaults, `error_probes: 30` and `error_batch_size: 6`,
process the Frobenius probes in five groups of six. Relative norms combine
the squared contributions of every column. The seed, probe count and Krylov
block size identify the same numerical experiment across batch widths.
The default batch width is six. The process-wide `RSRS_DIAGNOSTIC_BATCH_SIZE`
can impose a smaller limit.
You can change the diagnostic batch size when resuming a case.

The two seeded input probe matrices stay in memory. Operator and factor
outputs are released after each batch. The small exact-dense check still
stores full matrices for its SVD.

## Matrix-free spectral error report

`diagnostics.spectral` controls iterative 2-norm estimates for operators that
cannot be materialised densely:

```json
"spectral": {
  "enabled": true,
  "method": "lanczos",
  "iterations": 10,
  "block_size": 2,
  "tolerance": 0.001,
  "seed": 2701,
  "log_every": 1
}
```

`method` may be `"power"`, `"arnoldi"`, or `"lanczos"`. `iterations` is
the maximum iteration budget and `tolerance` is the relative convergence
tolerance; the default tolerance is `0.001`. `block_size` is used only by the
power method. Arnoldi and Lanczos log their normal-operator application count
every `log_every` applications and explicitly record whether ARPACK converged.
Lanczos is the default because the normal operator `A* A` is Hermitian.

The report includes `norm_a_2`, `norm_factor_error_2` (also recorded under the
historical name `norm_apply_2`), `factor_relative_2`, `inverse_residual_2`
(historically `err_solve_2`), `norm_rsrs_2`, `norm_rsrs_inverse_2`, and
two distinct conditioning estimates:

- `condition_target_via_rsrs_estimate_2 = ||A||_2 ||F^{-1}||_2` estimates the
  target operator's condition number using the RSRS approximate inverse;
- `condition_rsrs_estimate_2 = ||F||_2 ||F^{-1}||_2` estimates the condition
  number of the operator represented by the RSRS factors themselves.

The probe report also retains inexpensive Frobenius-norm estimates. Each
iterative 2-norm estimate records its iteration count, convergence flag, and
wall time under `error_estimation`.

The historical runtime checks are also preserved under their original names:
`app_err_left`, `app_err_right`, `app_inv_err_left`, `app_inv_err_right`,
`adjoint_consistency_error`, `adjoint_consistency_error_inv`,
`self_adjoint_apply_error`, `solve_error_rhs`, `norm_apply_fro`,
`err_solve_fro`, `norm_a_fro`, `tot_num_samples`, and `residual_size`.
Their probe counts and deterministic seed are configured with
`diagnostics.historical_errors`.

The estimator applies block power iteration to the corresponding normal
operator. `block_size` processes search directions together with
matrix-matrix products, allowing the FMM backend to exploit internal
parallelism without duplicating the target operator or native RSRS factors in
separate processes.

`diagnostics.gmres.rhs_count` may be greater than one. Every right-hand side
gets an independent GMRES history and true final residual. When RSRS factors
are available, the report additionally stores the direct approximate-inverse
residual for every right-hand side under `gmres.direct_rsrs_inverse` and the
historical `gmres.rel_err_approx_inv` list.

## Sample targets and optional validation

## Separate sampling and target operators

`operator` and `operator_parameters` describe the target operator used for
error estimates, GMRES, and the system being preconditioned. By default,
sampling uses that same operator. To build the RSRS factors from a cheaper
approximation, provide `sampling_operator_parameters` (and optionally
`sampling_operator` when the backend itself differs):

```json
"operator": 5,
"operator_parameters": {
  "grid": "mesh.msh",
  "kappa": 2.0,
  "expansion_order": 8,
  "ncrit": 400
},
"sampling_operator": null,
"sampling_operator_parameters": {
  "expansion_order": 4
}
```

When `sampling_operator` is null, these parameters override the corresponding
target parameters and all other values—including the grid and kappa—are
inherited. The cache records the resolved sampling operator. The final report records both. The
runner rejects mismatched dimensions or differently ordered geometry before
factorization diagnostics are computed.

Set `sampling.save_samples` to `true` to retain a reusable cache. Set it to
`false` to generate an isolated temporary cache for this factorisation only;
the samples are removed after errors and solves finish. Ephemeral sampling
does not require a `sample_cache` path.

`sampling.storage` may be `"npy"`, `"hdf5"`, or `"auto"` (the default).
`auto` selects HDF5 for ephemeral runs and the existing NumPy cache for
reusable bundles. HDF5 caches contain sketches and deterministic test recipes;
native RSRS creates a separate compact working copy and releases inactive DOF
columns at level boundaries. Set `execution.sample_handoff` to `"hdf5"` to
require this path when loading a cache.

By default, new reusable caches store only the sketches `y_sketch` and
`z_sketch`. Test matrices are regenerated exactly at load time from the
recorded distribution, seed, family identifier, global row index, dimension,
and dtype. This makes the test matrices independent of worker count and batch
layout while reducing nonsymmetric cache storage by approximately one half.
Set `sampling.store_test_matrices` to `true` when a fully materialised
four-family cache is specifically required. Existing NumPy caches that
already contain test matrices and historical multipart HDF5 caches continue
to load unchanged.

`sampling.test_distribution` may be `auto`, `gaussian`,
`circular_complex_gaussian`, `sparse_jl`, `complex_sparse_jl`, or `srht`.
`auto` chooses Gaussian tests for real operators and unit-variance circular
complex Gaussian tests for complex operators. Sparse JL recipes additionally
use `sampling.sparse_inverse_density` (default `8`). Generator version 2 places
exactly one nonzero in every complete eight-row window for each coordinate;
real tests use a random sign and complex tests use a random phase from
`{1, i, -1, -i}`. Distribution, density, and generator version are included in
cache identity, resumption checks, manifests, and validation. Existing
`gaussian_seed_sequence` caches retain their historical NumPy regeneration
path; new caches use the counter-based recipe shared by Rust and Python.

## Operator and RSRS configuration

Bempp-cl FMM and quadrature settings are ordinary operator parameters.  The
target and sampling operators may therefore use different settings, for
example `expansion_order`, `ncrit`, `fmm_depth`, `near_field_representation`,
`regular_quadrature`, and `singular_quadrature`.

The RSRS adapter accepts the native configuration sections as well as the
historical flat names.  The supported native sections are `tree`, `sampling`,
`threads`, `io`, `checkpoint`, `factor_storage`, `rank`,
`parent_rank_policy`, `id_algorithm`, `srrqr_coefficient_bound`, `symmetry`,
`batching_strategy`, `null_space`, `near_extraction`,
`diagonal_extraction`, `near_pivot`, and `diagonal_pivot`.

Tiling is configured with these `rsrs` keys in the public case format:

```json
"rsrs": {
  "snapshot_tile_columns": 512,
  "maximum_batch_workspace_gib": 8,
  "maximum_batch_workspace_fraction": null,
  "tile_scheduling_policy": "parallelism_first",
  "reuse_worker_workspaces": true,
  "near_pivot_method": "LuHybrid",
  "near_pivot_shift": 0.0,
  "diagonal_pivot_method": "LuHybrid",
  "diagonal_pivot_shift": 0.0,
  "io": {"asynchronous": false, "prefetch_blocks": 2},
  "checkpoint": "full_level",
  "factor_storage": {"mode": "in_memory"}
}
```

`parallelism_first` is the default; `memory_first` keeps fewer tiles resident.
An explicit byte/GiB cap takes precedence over a memory fraction.

The numbered option catalogs also expose the native algorithm choices without
requiring users to remember serde spellings: batching is `historical_active_near_fields`,
`target_near_fields`, `conservative_disjoint_near_fields`, or `serial`; rank
selection is `tolerance`, `fixed`, `frobenius_tolerance`,
`tolerance_with_minimum_rank`, or `tolerance_with_maximum_rank`; least-squares
extraction is LU, SVD, or Cholesky; and pivoting is LuHybrid, Lu, or
DirectInverse.  `srrqr_coefficient_bound`, `sample_rows`, and
`fail_if_insufficient` are available for the corresponding native controls.

For a large cache, `sampling.load_count` limits factorisation to the first N
validated rows without modifying the cache. This is useful when one cache was
generated for several ID tolerances: each case can load only its expected
requirement and RSRS will stop with the exact larger total if that prefix is
insufficient. Leave it null to load every available row.

The sampling command treats `--samples` as a target, not as an instruction to
regenerate everything:

```bash
rsrs-experiment sample \
  --operator biegrid_complex_nonsymmetric \
  --parameters '{"cells_per_axis": 16}' \
  --samples 4000 \
  --workers 8 \
  --batch-size 10 \
  --validate sampled \
  --output results/sample_cache/my_case
```

- If the compatible cache has fewer than 4,000 rows, only the missing batches
  are generated.
- If it already has 4,000 or more rows, no sampling is performed.
- A smaller later target never truncates the existing cache.
- `--validate none` performs no validation, `--validate sampled` performs the
  quick first/middle/last-batch check, and `--validate all` checks every row.
- Validation happens before factorisation when this command precedes the run.

Sample identity is determined by the full operator specification, RNG seed,
and symmetry convention. The target count is deliberately not part of the
identity, which makes safe extension possible.

## Tests and sweeps

A test may be a plain option dictionary:

```python
TESTS = {
    "intermediate": {
        "operator": 5,
        "operator_parameters": {
            "grid": "extra_meshes/f16_mesh_width_2.00e-2_495380.msh",
            "kappa": 2.6666667,
            "expansion_order": 8,
        },
        "sample_cache": "results/sample_cache/intermediate",
        "rsrs": {"tol_id": 1e-2, "tol_ext_near": 1e-16},
    },
}
```

Or it may contain `options` and `sweep`. A sweep forms the Cartesian product
of its lists and writes one command per combination:

```python
"quasi": {
    "options": {"rsrs": {"tol_id": 1e-2}},
    "sweep": {
        "rsrs.tol_id": [1e-2, 1e-4],
        "rsrs.tol_ext_near": [1e-8, 1e-16],
    },
}
```

## Generate scripts

Generate a directly runnable shell script:

```bash
rsrs-experiment render \
  --config configs/my_f16_tests.py \
  --selection f16_all \
  --name f16_comparison \
  --kind sh
```

Generate a Slurm submission script from the same definition:

```bash
rsrs-experiment render \
  --config configs/my_f16_tests.py \
  --selection f16_all \
  --name f16_comparison \
  --kind sbatch
```

The default output directory is `generated_jobs`. On 7 November 2026 these
commands produce `f16_comparison_2026-11-07.sh` or
`f16_comparison_2026-11-07.sbatch`. Generation refuses to overwrite a file
with the same name and date. `--date YYYY-MM-DD` can reproduce an earlier
name, and `--output-dir` selects another destination.

Every generated command contains one complete, versioned JSON case consumed by
`rsrs-experiment run-case`. Therefore the script itself is an exact record of
what will run and does not depend on later edits to the dictionary file.

## Result names, catalogue, and saved solutions

When `output` is omitted, generated cases use a descriptive hierarchy containing
the formulation, test name, ID tolerance, external-near tolerance,
factorisation type, symmetry, and script date. Every result directory contains
the resolved `case_definition.json` and `case_fingerprint.sha256`.

Runs are indexed in `results/experiment_index.sqlite` by default. Search by
formulation and common parameters:

```bash
rsrs-experiment search --formulation bempp_cl_helmholtz_combined \
  --kappa 1.73913 --tol-id 0.01 --status complete
```

Filter arbitrary resolved JSON parameters and return reusable result records:

```bash
rsrs-experiment search \
  --parameter operator.parameters.expansion_order=8 \
  --parameter sampling_operator.parameters.expansion_order=4 \
  --json
```

`--paths` returns only matching output directories. The JSON response includes
the complete case definition and latest report, including paths to numerical
artifacts.

For normal use, avoid the long search command. Copy
[`configs/catalog_request_template.json`](../configs/catalog_request_template.json),
fill in only the filters you remember, and leave the others as `null`:

```json
{
  "catalog": "/path/to/results/experiment_index.sqlite",
  "output": "table",
  "query": {
    "formulation": "bempp_cl_helmholtz_combined",
    "status": "complete",
    "kappa": 1.73913,
    "parameters": {
      "operator.parameters.expansion_order": 8,
      "sampling_operator.parameters.expansion_order": 4
    }
  }
}
```

Then run only:

```bash
rsrs-experiment query my_request.json
```

Set `output` to `table`, `paths`, or `json`. The same request format will also
be used by catalogue-driven publication plotting, so the experiment selection
does not need to be written twice.

Requested solve vectors are stored in `solutions.h5`. It contains `/rhs` and,
when computed, `/solutions/unpreconditioned`, `/solutions/preconditioned`, and
`/solutions/direct_rsrs_inverse`. These coefficient matrices can be reused for
far-field, RCS, or other postprocessing without rerunning GMRES.

When a bundle shares an identical physical operator, tolerance, right-hand-side
count, and seed, unpreconditioned GMRES is run only for the first case. Later
cases copy the compatible `/solutions/unpreconditioned` dataset from that first
archive after verifying that the stored right-hand sides match.
New cases use `sampling.generator_version = 2`. Sparse JL version 2 places
exactly one nonzero per global column in every complete
`sparse_inverse_density`-row window. Version 1 remains available only to
reproduce an existing cache generated with independent Bernoulli occupancy.
For complex operators use `complex_sparse_jl`; new configurations reject a
real `sparse_jl` test matrix embedded in complex arithmetic.

### Checkpoint retention

Set `execution.checkpoint_retention` to control disk usage during resumable
HDF5 factorization:

- `null`: retain all compact checkpoints (the default);
- `1`: retain only the newest checkpoint (recommended for quota-limited runs);
- `N`: retain the newest `N` checkpoints.

The timing report records the raw sample cache, every retained checkpoint file,
their individual sizes, and the total disk footprint.
