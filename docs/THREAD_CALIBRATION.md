# Thread calibration

`rsrs-experiment calibrate` runs a small, independent dense-linear-algebra
benchmark. It does not construct a BEM operator or read a sample cache. The
result is a JSON profile containing the host/BLAS fingerprint and timings for
GEMM, QR, LU, and Cholesky at representative panel sizes.

Example:

```bash
rsrs-experiment calibrate \
  --output ~/.config/rsrs/thread_calibration.json \
  --sizes 128 256 512 \
  --max-threads 64 \
  --repeats 2
```

Run it once per node class. Use `--force` after changing the CPU allocation or
BLAS library to replace an existing profile.
The normal package installation does not run this benchmark automatically.

The current profile is independent measurement data. It is not consumed by
RSRS factorization, which keeps BLAS at one thread and schedules Rayon by
level. It may still be useful for separate Python-side GMRES, error, or field
workloads. Older case files containing the calibration settings remain
readable, but those settings are ignored during RSRS factorization.

For reference, older configurations used settings such as:

```json
{
  "execution": {
    "factorization_thread_policy": "calibrated",
    "calibration_profile": "~/.config/rsrs/thread_calibration.json",
    "calibration_kernel": "qr",
    "calibration_size": 512,
    "allow_unverified_backend": false
  }
}
```

These settings no longer change the RSRS factorization thread count.

For macOS Accelerate, set `allow_unverified_backend` to `true` only when an
empirical calibration is acceptable. The report will label the selection as
`verification_mode: "empirical"`; it will never be presented as a verified
thread count.
