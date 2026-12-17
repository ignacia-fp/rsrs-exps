#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RSRS_ROOT="${RSRS_ROOT:-$ROOT/../rsrs}"
SO_KERNELS_ROOT="${SO_KERNELS_ROOT:-$ROOT/../so-kernels}"
KIFMM_ROOT="${KIFMM_ROOT:-$ROOT/external/kifmm-for-rsrs}"
status=0
check_cmd() {
  if command -v "$1" >/dev/null 2>&1; then
    printf '[ok] %-12s %s\n' "$1" "$(command -v "$1")"
  else
    printf '[missing] %s\n' "$1"; status=1
  fi
}
printf '%s\n' '=== rsrs-exps Irene preflight ==='
printf 'root=%s\nrsrs=%s\nso-kernels=%s\nkifmm=%s\n' "$ROOT" "$RSRS_ROOT" "$SO_KERNELS_ROOT" "$KIFMM_ROOT"
for command_name in python3 cargo rustc cc make cmake clang tar; do check_cmd "$command_name"; done
for path in "$ROOT/pyproject.toml" "$ROOT/external/bempp-cl/pyproject.toml" "$KIFMM_ROOT/kifmm/pyproject.toml" "$RSRS_ROOT/bindings/python/pyproject.toml" "$SO_KERNELS_ROOT/pyproject.toml"; do
  if [ -e "$path" ]; then
    printf '[ok] source       %s\n' "$path"
  else
    printf '[missing] source  %s\n' "$path"; status=1
  fi
done
printf '%s\n' '--- optional/system checks ---'
for command_name in h5cc mpicc fftw-wisdom-3 pkg-config gmsh; do
  if command -v "$command_name" >/dev/null 2>&1; then
    printf '[ok] optional     %-12s %s\n' "$command_name" "$(command -v "$command_name")"
  else
    printf '[note] optional    %s not found\n' "$command_name"
  fi
done
if [ -n "${CCCWORKDIR:-}" ]; then
  printf '[ok] CCCWORKDIR   %s\n' "$CCCWORKDIR"; df -h "$CCCWORKDIR" || true
else
  printf '[note] CCCWORKDIR is not set\n'
fi
if cargo metadata --manifest-path "$RSRS_ROOT/bindings/python/Cargo.toml" --offline --format-version 1 >/dev/null 2>&1; then
  printf '[ok] RSRS Cargo metadata is available offline\n'
else
  printf '[note] RSRS Cargo crates are not cached; include the vendor bundle\n'
fi
if cargo metadata --manifest-path "$KIFMM_ROOT/kifmm/Cargo.toml" --offline --format-version 1 >/dev/null 2>&1; then
  printf '[ok] KiFMM Cargo metadata is available offline\n'
else
  printf '[note] KiFMM Cargo crates are not cached; include the vendor bundle\n'
fi
exit "$status"
