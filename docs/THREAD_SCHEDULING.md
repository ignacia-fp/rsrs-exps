# Level-aware thread scheduling

The scheduler has two policies:

- `fixed`: the legacy behavior; every level uses the configured Rayon count,
  while BLAS remains fixed to one during RSRS factorization.
- `adaptive`: chooses the Rayon count per level from the number and estimated
  size of independent boxes. BLAS remains fixed to one.

The native Rust level loop consumes the Rayon schedule at level barriers. BLAS
calibration is not used by RSRS factorization because BLAS settings are usually
process-global and cannot be changed safely while Rayon workers run.

The native factorizer accepts a generated Rayon schedule through the RSRS
configuration:

```json
{
  "rsrs": {
    "factorization_threads": 8,
    "rayon_threads_by_level": [8, 8, 4, 1]
  }
}
```

The list is indexed by octree level. Missing entries use
`factorization_threads`, so old configurations remain valid. BLAS remains a
process-level setting and is fixed to one during factorization.
