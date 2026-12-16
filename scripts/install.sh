#!/usr/bin/env bash
set -euo pipefail

# Public installation entry point.  The detailed dependency logic remains in
# setup_local.sh/setup_deps.sh so cluster users can override modules, paths,
# and offline behavior without maintaining a second installer.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Install rsrs-exps, RSRS, so-kernels, and optional FMM backends.

Usage:
  bash scripts/install.sh [setup_local.sh options]

Useful options:
  --python BIN                 Python interpreter to use
  --deps-dir PATH              Dependency/build cache location
  --install-system-packages   Install Debian/Ubuntu prerequisites
  --install-rust               Install Rust with rustup if needed
  --skip-rust-build           Install Python tooling without building RSRS

For clusters, load the compiler/Python/HDF5/BLAS modules first and run without
--install-system-packages.  For offline use, set AUTO_FETCH_REPOS=0 and point
RSRS_ROOT and SO_KERNELS_ROOT at existing checkouts.
EOF
  exit 0
fi

case "$(uname -s)" in
  Darwin|Linux) ;;
  *) echo "[install] unsupported platform: $(uname -s)" >&2; exit 2 ;;
esac

exec bash "$REPO_ROOT/scripts/setup_local.sh" "$@"
