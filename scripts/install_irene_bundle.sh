#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_ROOT="${IRENE_INSTALL_ROOT:-${CCCWORKDIR:?Set CCCWORKDIR or IRENE_INSTALL_ROOT}/rsrs-install}"
mkdir -p "$INSTALL_ROOT"

copy_tree() {
  local source="$1" dest="$2"
  mkdir -p "$dest"
  tar -C "$source" -cf - . | tar -C "$dest" -xf -
}

copy_tree "$BUNDLE_ROOT/rsrs-exps" "$INSTALL_ROOT/rsrs-exps"
copy_tree "$BUNDLE_ROOT/rsrs" "$INSTALL_ROOT/rsrs"
copy_tree "$BUNDLE_ROOT/so-kernels" "$INSTALL_ROOT/so-kernels"
copy_tree "$BUNDLE_ROOT/.vendor" "$INSTALL_ROOT/rsrs-exps/.vendor"

export CARGO_HOME="${CARGO_HOME:-$INSTALL_ROOT/.cargo-home}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$INSTALL_ROOT/.cargo-target}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$INSTALL_ROOT/.cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$INSTALL_ROOT/.cache/pip}"
export WORKSPACE="$INSTALL_ROOT/rsrs-exps"
export RSRS_ROOT="$INSTALL_ROOT/rsrs"
export SO_KERNELS_ROOT="$INSTALL_ROOT/so-kernels"
export DEPS_DIR="${DEPS_DIR:-$INSTALL_ROOT/.deps}"
export VENV_DIR="${VENV_DIR:-$INSTALL_ROOT/.venv}"
export AUTO_FETCH_REPOS=0
export INIT_SUBMODULES=0
export BUILD_RSRS_HDF5="${BUILD_RSRS_HDF5:-0}"
export BUILD_KIFMM="${BUILD_KIFMM:-1}"
export ENABLE_EXAFMM="${ENABLE_EXAFMM:-0}"

if compgen -G "$BUNDLE_ROOT/wheelhouse/*.whl" >/dev/null; then
  export IRENE_WHEELHOUSE="$BUNDLE_ROOT/wheelhouse"
  echo '[install] wheelhouse detected; Python dependencies can be installed offline'
else
  echo '[install] WARNING: no wheelhouse found; Python dependencies need network or preloaded packages' >&2
fi

cd "$WORKSPACE"
exec env CARGO_HOME="$CARGO_HOME" CARGO_TARGET_DIR="$CARGO_TARGET_DIR" UV_CACHE_DIR="$UV_CACHE_DIR" \
  RSRS_ROOT="$RSRS_ROOT" SO_KERNELS_ROOT="$SO_KERNELS_ROOT" DEPS_DIR="$DEPS_DIR" VENV_DIR="$VENV_DIR" \
  AUTO_FETCH_REPOS=0 INIT_SUBMODULES=0 bash "$WORKSPACE/scripts/setup_deps.sh"
