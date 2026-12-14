# Optional disk-backed RSRS factors

The current HDF5/LRU implementation stores raw samples and mutable working
sketches on disk. The factorization itself is still resident in memory. A
factor-backed mode must therefore be implemented separately; serializing the
current `SampledMultilevelFactorization` value is not sufficient because it
contains a Rayon thread pool and private factor representations.

## Proposed format

Each factor file contains:

1. A versioned header with scalar type, dimension, symmetry, cycle count, and
   factorization options.
2. One independently readable record per cycle, in application order.
3. Cycle metadata: active indices, skeleton/redundant/remaining indices, and
   diagonal-block metadata.
4. Materialized elementary updates and diagonal inverse/matrix data in a
   canonical column-major representation.
5. A checksum per record and a final manifest checksum.

The on-disk object should expose the same `apply` operations as the in-memory
factorization. It should open the manifest once, then load one cycle at a time
for each forward or transpose/adjoint application. A small cycle LRU can be
added later; the first implementation should use a one-cycle resident policy
so memory behavior is measurable.

## Compatibility rules

- `InMemory` remains the default and is unchanged.
- `DiskBacked` initially accepts only materialized `LuHybrid`/direct-inverse
  blocks. Pivoted-LU factors must first be materialized through the existing
  apply path, avoiding a second serialized pivot format.
- The file is never used as a sample cache; factor files and sample caches are
  separate artifacts.
- A round-trip test must compare `NoTrans`, `Transpose`, and `Adjoint` applies
  against the original factorization before enabling the benchmark mode.

## Benchmark acceptance criteria

For the 5,041-DOF BIEGrid case, compare in-memory and disk-backed modes using
the same factors and right-hand sides. Record factorization time, file size,
peak RSS during apply, first-apply load time, subsequent-apply time, and the
relative difference in every reported error. The disk-backed mode is accepted
only if the round-trip error is below `1e-12` and the in-memory result remains
bitwise-compatible within the existing numerical tolerance.
