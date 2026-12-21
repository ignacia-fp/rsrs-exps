#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

WORKSPACE="${WORKSPACE:-$REPO_ROOT}"
DEPS_DIR="${DEPS_DIR:-$WORKSPACE/.deps}"
VENV_DIR="${VENV_DIR:-$WORKSPACE/.venv}"
LOCAL_EXAFMM_DIR="${LOCAL_EXAFMM_DIR:-$WORKSPACE/external/exafmm-t}"
BEMPP_REPO_URL="${BEMPP_REPO_URL:-https://github.com/ignacia-fp/bempp-cl.git}"
BEMPP_REPO_REF="${BEMPP_REPO_REF:-9ac86a1bad593a41e7c810cac6e3d25041f6ef92}"
KIFMM_REPO_URL="${KIFMM_REPO_URL:-https://github.com/ignacia-fp/kifmm.git}"
KIFMM_REPO_REF="${KIFMM_REPO_REF:-3c0328a354e452af3890fb1ddf4d0751b1c536ff}"
KIFMM_BUILD_MODE="${KIFMM_BUILD_MODE:-native}"
LOCAL_BEMPP_DIR="${LOCAL_BEMPP_DIR:-$DEPS_DIR/src/bempp-cl-${BEMPP_REPO_REF:0:12}}"
LOCAL_KIFMM_DIR="${LOCAL_KIFMM_DIR:-$DEPS_DIR/src/kifmm-${KIFMM_REPO_REF:0:12}}"
RSRS_ROOT="${RSRS_ROOT:-$WORKSPACE/../rsrs}"
AUTO_FETCH_REPOS="${AUTO_FETCH_REPOS:-1}"
RSRS_REPO_URL="${RSRS_REPO_URL:-https://github.com/bempp/rsrs.git}"
# Pin the Python extension to the tested level-budget workspace revision.
# Users can override this explicitly when testing a different revision.
RSRS_REPO_REF="${RSRS_REPO_REF:-3239d5143459b33c5b97c1683a9ce0b0880da4e1}"
SO_KERNELS_REPO_URL="${SO_KERNELS_REPO_URL:-https://github.com/ignacia-fp/so-kernels.git}"
SO_KERNELS_REPO_REF="${SO_KERNELS_REPO_REF:-45c9e758d7210ce4ca937c7854113cdc38050197}"
SO_KERNELS_ROOT="${SO_KERNELS_ROOT:-$DEPS_DIR/src/so-kernels-${SO_KERNELS_REPO_REF:0:12}}"
INIT_SUBMODULES="${INIT_SUBMODULES:-1}"
BUILD_RSRS_EXTENSION="${BUILD_RSRS_EXTENSION:-1}"
BUILD_KIFMM="${BUILD_KIFMM:-1}"
BUILD_RSRS_HDF5="${BUILD_RSRS_HDF5:-0}"
EXAFMM_PREFIX="${EXAFMM_PREFIX:-$DEPS_DIR/exafmm-prefix}"
PYTHON_BIN="${PYTHON_BIN:-}"
ENABLE_EXAFMM="${ENABLE_EXAFMM:-auto}"
# Optional directory containing the LP64 BLAS/LAPACK selected when building
# the RSRS extension.  It must also precede system BLAS at runtime; otherwise
# a binary built for LP64 may resolve an ABI-incompatible implementation.
RSRS_BLAS_LIB_DIR="${RSRS_BLAS_LIB_DIR:-}"

if [ "$ENABLE_EXAFMM" = "auto" ]; then
  case "$(uname -s)" in
    Darwin) ENABLE_EXAFMM=0 ;;
    *)
      case "$(uname -m)" in
        aarch64|arm64)
          # The checked-out ExaFMM-T release requires x86 SIMD intrinsics.
          # KiFMM and the Python tests remain usable on ARM; callers can
          # override this with ENABLE_EXAFMM=1 when supplying an ARM port.
          ENABLE_EXAFMM=0
          ;;
        *) ENABLE_EXAFMM=1 ;;
      esac
      ;;
  esac
fi

if [ -z "$PYTHON_BIN" ]; then
  if command -v python3.10 >/dev/null 2>&1; then
    PYTHON_BIN="python3.10"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "[setup] ERROR: python3.10 or python3 is required to create the virtual environment"
    exit 1
  fi
fi

echo "[setup] pwd before cd: $(pwd)"
echo "[setup] Using WORKSPACE=$WORKSPACE"
echo "[setup] Using DEPS_DIR=$DEPS_DIR"
echo "[setup] Using LOCAL_EXAFMM_DIR=$LOCAL_EXAFMM_DIR"
echo "[setup] Using LOCAL_BEMPP_DIR=$LOCAL_BEMPP_DIR"
echo "[setup] Using LOCAL_KIFMM_DIR=$LOCAL_KIFMM_DIR"
echo "[setup] RSRS_ROOT=$RSRS_ROOT"
echo "[setup] SO_KERNELS_ROOT=$SO_KERNELS_ROOT"
echo "[setup] AUTO_FETCH_REPOS=$AUTO_FETCH_REPOS"
echo "[setup] BUILD_RSRS_EXTENSION=$BUILD_RSRS_EXTENSION"
echo "[setup] BUILD_KIFMM=$BUILD_KIFMM"
echo "[setup] BUILD_RSRS_HDF5=$BUILD_RSRS_HDF5"
echo "[setup] Using EXAFMM_PREFIX=$EXAFMM_PREFIX"
echo "[setup] Using PYTHON_BIN=$PYTHON_BIN"
echo "[setup] ENABLE_EXAFMM=$ENABLE_EXAFMM"
echo "[setup] RSRS_BLAS_LIB_DIR=${RSRS_BLAS_LIB_DIR:-system default}"

mkdir -p "$DEPS_DIR"
cd "$WORKSPACE"
echo "[setup] pwd after cd: $(pwd)"

ensure_git_checkout() {
  local path="$1" url="$2" ref="$3" label="$4"
  if [ -d "$path/.git" ] || [ -f "$path/.git" ]; then
    echo "[setup] Using existing $label at $path"
    return 0
  fi
  if [ "$AUTO_FETCH_REPOS" != "1" ]; then
    return 1
  fi
  echo "[setup] Fetching $label at $ref into $path"
  mkdir -p "$(dirname "$path")"
  # ``ref`` may be a branch/tag or an exact commit.  ``git clone --branch``
  # rejects commit hashes, so clone first and resolve the requested ref in a
  # second step.  This also makes pinned installs reproducible.
  git clone --filter=blob:none "$url" "$path"
  git -C "$path" fetch --no-tags origin "$ref"
  git -C "$path" checkout --detach "$ref"
}

if [ "$INIT_SUBMODULES" = "1" ] && [ -f "$REPO_ROOT/.gitmodules" ]; then
  echo "[setup] Initialising repository submodules"
  git -C "$REPO_ROOT" submodule sync --recursive
  git -C "$REPO_ROOT" submodule update --init --recursive
fi

# RSRS and so-kernels are sibling repositories during development.  For a
# fresh cluster checkout, place them in the ignored dependency directory so
# the user only needs to clone rsrs-exps itself.
if [ ! -e "$RSRS_ROOT/bindings/python/pyproject.toml" ]; then
  fetched_rsrs="$DEPS_DIR/src/rsrs"
  if ensure_git_checkout "$fetched_rsrs" "$RSRS_REPO_URL" "$RSRS_REPO_REF" "RSRS"; then
    RSRS_ROOT="$fetched_rsrs"
  fi
fi
if [ ! -e "$SO_KERNELS_ROOT/pyproject.toml" ]; then
  ensure_git_checkout "$SO_KERNELS_ROOT" "$SO_KERNELS_REPO_URL" "$SO_KERNELS_REPO_REF" "so-kernels"
fi

# Fetch optimized backends independently of the pinned legacy submodules.
if [ ! -f "$LOCAL_BEMPP_DIR/pyproject.toml" ]; then
  ensure_git_checkout "$LOCAL_BEMPP_DIR" "$BEMPP_REPO_URL" "$BEMPP_REPO_REF" "optimized Bempp-cl"
fi
if [ "$BUILD_KIFMM" = "1" ] && [ ! -f "$LOCAL_KIFMM_DIR/kifmm/Cargo.toml" ]; then
  ensure_git_checkout "$LOCAL_KIFMM_DIR" "$KIFMM_REPO_URL" "$KIFMM_REPO_REF" "optimized KiFMM"
fi

cpu_count() {
  if command -v nproc >/dev/null 2>&1; then
    nproc
  elif command -v sysctl >/dev/null 2>&1; then
    sysctl -n hw.ncpu
  else
    echo 1
  fi
}

prepend_path_var() {
  local var_name="$1"
  local path_entry="$2"
  local current_value="${!var_name:-}"

  if [ -z "$current_value" ]; then
    printf -v "$var_name" "%s" "$path_entry"
  elif [ ":$current_value:" != *":$path_entry:"* ]; then
    printf -v "$var_name" "%s" "$path_entry:$current_value"
  fi

  export "$var_name"
}

if [ -n "$RSRS_BLAS_LIB_DIR" ]; then
  if [ ! -d "$RSRS_BLAS_LIB_DIR" ]; then
    echo "[setup] ERROR: RSRS_BLAS_LIB_DIR is not a directory: $RSRS_BLAS_LIB_DIR"
    exit 1
  fi
  prepend_path_var LIBRARY_PATH "$RSRS_BLAS_LIB_DIR"
  case "$(uname -s)" in
    Darwin) prepend_path_var DYLD_LIBRARY_PATH "$RSRS_BLAS_LIB_DIR" ;;
    *) prepend_path_var LD_LIBRARY_PATH "$RSRS_BLAS_LIB_DIR" ;;
  esac
fi

kifmm_library_name() {
  case "$(uname -s)" in
    Darwin) echo "libkifmm.dylib" ;;
    MINGW*|MSYS*|CYGWIN*|Windows_NT) echo "kifmm.dll" ;;
    *) echo "libkifmm.so" ;;
  esac
}

source_tree_newer_than_marker() {
  local source_dir="$1"
  local marker="$2"

  if [ ! -f "$marker" ]; then
    return 0
  fi

  if find "$source_dir" \
    \( -path "$source_dir/.git" -o -path "$source_dir/target" -o -path "$source_dir/.venv" -o -path "$source_dir/.eggs" -o -path "$source_dir/build" -o -path "$source_dir/dist" -o -name "__pycache__" -o -name "*.egg-info" \) -prune \
    -o -type f -newer "$marker" -print -quit | grep -q .; then
    return 0
  fi

  return 1
}

sync_source_tree() {
  local source_dir="$1"
  local dest_dir="$2"

  rm -rf "$dest_dir"
  mkdir -p "$dest_dir"

  tar -C "$source_dir" \
    --exclude=.git \
    --exclude=.eggs \
    --exclude=build \
    --exclude=dist \
    --exclude='*.egg-info' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    -cf - . | tar -C "$dest_dir" -xf -
}

configure_kifmm_runtime_env() {
  local kifmm_root="$1"
  local kifmm_lib="$kifmm_root/target/release/$(kifmm_library_name)"

  export BEMPP_KIFMM_ROOT="$kifmm_root"
  export KIFMM_ROOT="$kifmm_root"

  if [ -f "$kifmm_lib" ]; then
    export BEMPP_KIFMM_LIBRARY="$kifmm_lib"
    export KIFMM_LIBRARY="$kifmm_lib"
  else
    unset BEMPP_KIFMM_LIBRARY || true
    unset KIFMM_LIBRARY || true
  fi

  echo "[setup] BEMPP_KIFMM_ROOT=$BEMPP_KIFMM_ROOT"
  if [ -n "${BEMPP_KIFMM_LIBRARY:-}" ]; then
    echo "[setup] BEMPP_KIFMM_LIBRARY=$BEMPP_KIFMM_LIBRARY"
  fi
}

configure_exafmm_runtime_env() {
  local exafmm_prefix="$1"

  export EXAFMM_PREFIX="$exafmm_prefix"
  prepend_path_var CPATH "$exafmm_prefix/include"
  prepend_path_var C_INCLUDE_PATH "$exafmm_prefix/include"
  prepend_path_var CPLUS_INCLUDE_PATH "$exafmm_prefix/include"
  prepend_path_var LIBRARY_PATH "$exafmm_prefix/lib"
  prepend_path_var PKG_CONFIG_PATH "$exafmm_prefix/lib/pkgconfig"

  case "$(uname -s)" in
    Darwin) prepend_path_var DYLD_LIBRARY_PATH "$exafmm_prefix/lib" ;;
    *) prepend_path_var LD_LIBRARY_PATH "$exafmm_prefix/lib" ;;
  esac

  echo "[setup] EXAFMM_PREFIX=$EXAFMM_PREFIX"
}

configure_hdf5_runtime_env() {
  local system="$(uname -s)"
  local prefix="${HDF5_DIR:-}"

  if [ -z "$prefix" ]; then
    if [ "$system" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
      prefix="$(brew --prefix hdf5 2>/dev/null || true)"
    elif command -v h5cc >/dev/null 2>&1; then
      # h5cc is normally installed below <prefix>/bin.
      prefix="$(dirname "$(dirname "$(readlink -f "$(command -v h5cc)")")")"
    fi
  fi

  # Ubuntu/Debian multi-arch fallback when h5cc is not on PATH.
  if [ -z "$prefix" ] && [ -f /usr/include/hdf5/serial/hdf5.h ]; then
    prefix="/usr"
  fi

  if [ -z "$prefix" ] || [ ! -d "$prefix" ]; then
    echo "[setup] ERROR: BUILD_RSRS_HDF5=1 but no HDF5 installation was found."
    echo "[setup] Load an HDF5 1.x module or set HDF5_DIR explicitly."
    exit 1
  fi

  # Explicit Ubuntu/Debian staging path. Do this before the generic prefix
  # logic so h5cc's /usr prefix cannot hide the multi-arch library layout.
  if [ "$system" != "Darwin" ] && [ -f /usr/include/hdf5/serial/hdf5.h ]; then
    staged="$DEPS_DIR/hdf5-prefix"
    rm -rf "$staged/include" "$staged/lib"
    mkdir -p "$staged/include" "$staged/lib"
    cp -a /usr/include/hdf5/serial/. "$staged/include/"
    local serial_library="$(find /usr/lib /lib -type f -name 'libhdf5_serial.so.*' 2>/dev/null | head -1)"
    if [ -z "$serial_library" ]; then
      echo "[setup] ERROR: Ubuntu HDF5 headers found but libhdf5_serial is missing."
      exit 1
    fi
    cp -L "$serial_library" "$staged/lib/libhdf5.so"
    for library in /usr/lib/*/hdf5/serial/libhdf5*.so* /usr/lib/*/libhdf5*.so*; do
      [ -e "$library" ] || continue
      cp -L "$library" "$staged/lib/$(basename "$library")"
    done
    prefix="$staged"
  fi

  # Debian/Ubuntu ship serial HDF5 below include/hdf5/serial and use the
  # libhdf5_serial name. hdf5-rust expects the conventional prefix layout,
  # so create a small private compatibility prefix instead of modifying /usr.
  local staged="$DEPS_DIR/hdf5-prefix"
  if [ -f "$staged/include/hdf5.h" ] && [ -f "$staged/lib/libhdf5.so" ]; then
    prefix="$staged"
  elif [ -f "$prefix/include/hdf5/serial/hdf5.h" ] && [ -d "$prefix/lib" ] \
      && [ ! -f "$prefix/include/hdf5.h" ]; then
    mkdir -p "$staged/include" "$staged/lib"
    rm -f "$staged/include/hdf5.h" "$staged/lib/libhdf5.so"
    ln -s "$prefix/include/hdf5/serial/hdf5.h" "$staged/include/hdf5.h"
    for header in "$prefix/include/hdf5/serial"/*.h; do
      ln -sfn "$header" "$staged/include/$(basename "$header")"
    done
    local library
    library="$(find "$prefix/lib" /usr/lib /usr/lib64 -type f -name 'libhdf5_serial.so*' 2>/dev/null | head -1)"
    if [ -z "$library" ]; then
      echo "[setup] ERROR: Debian HDF5 headers found but libhdf5_serial is missing."
      exit 1
    fi
    cp -L "$library" "$staged/lib/libhdf5.so"
    # Debian multi-arch packages keep the companion HDF5 libraries in a
    # separate hdf5/serial directory.  h5py and hdf5-rust load these through
    # the conventional libhdf5.so name, so expose the complete set in the
    # private prefix as well.
    for library in \
      /usr/lib/*/hdf5/serial/libhdf5*.so* \
      /usr/lib/*/libhdf5*.so*; do
      [ -e "$library" ] || continue
      cp -L "$library" "$staged/lib/$(basename "$library")"
    done
    prefix="$staged"
  fi

  # Refresh an existing staged prefix too. Docker dependency volumes can
  # outlive the image, so merely checking for one old symlink is insufficient
  # and can leave hdf5-rust unable to discover the runtime library.
  if [ "$prefix" = "$staged" ]; then
    local runtime_library=""
    runtime_library="$(find /usr/lib /lib -type f -name 'libhdf5.so*' 2>/dev/null | head -1)"
    if [ -n "$runtime_library" ]; then
      cp -L "$runtime_library" "$staged/lib/libhdf5.so"
    fi
    for library in \
      /usr/lib/*/hdf5/serial/libhdf5*.so* \
      /usr/lib/*/libhdf5*.so*; do
      [ -e "$library" ] || continue
      cp -L "$library" "$staged/lib/$(basename "$library")"
    done
  fi

  if [ ! -d "$prefix/include" ] || [ ! -d "$prefix/lib" ] || [ ! -f "$prefix/include/hdf5.h" ]; then
    echo "[setup] ERROR: HDF5_DIR does not contain include/ and lib/: $prefix"
    exit 1
  fi
  if [ ! -s "$prefix/lib/libhdf5.so" ]; then
    echo "[setup] ERROR: HDF5 runtime library is missing at $prefix/lib/libhdf5.so"
    find /usr/lib /lib -name 'libhdf5*.so*' -print 2>/dev/null | head -20 || true
    exit 1
  fi

  local version=""
  if command -v h5cc >/dev/null 2>&1; then
    version="$(h5cc -showconfig 2>/dev/null | awk -F: '/HDF5 Version/ {gsub(/[[:space:]]/, "", $2); print $2; exit}')"
  fi
  if [[ "$version" == 2.* ]]; then
    echo "[setup] ERROR: HDF5 $version is not supported by hdf5-rust; use HDF5 1.x."
    exit 1
  fi

  export HDF5_DIR="$prefix"
  prepend_path_var CPATH "$prefix/include"
  prepend_path_var LIBRARY_PATH "$prefix/lib"
  # Keep Debian's multi-arch HDF5 runtime directories visible as well as the
  # compatibility prefix. This is needed when h5py probes libhdf5 via ctypes.
  for hdf5_libdir in /usr/lib/*/hdf5/serial /usr/lib/*; do
    [ -d "$hdf5_libdir" ] || continue
    if compgen -G "$hdf5_libdir/libhdf5*.so*" >/dev/null 2>&1; then
      prepend_path_var LD_LIBRARY_PATH "$hdf5_libdir"
    fi
  done
  case "$system" in
    Darwin) prepend_path_var DYLD_LIBRARY_PATH "$prefix/lib" ;;
    *) prepend_path_var LD_LIBRARY_PATH "$prefix/lib" ;;
  esac
  echo "[setup] HDF5_DIR=$HDF5_DIR ($system)"
}

write_local_env_file() {
  local env_file="$WORKSPACE/.rsrs-env.sh"

  {
    printf '#!/usr/bin/env bash\n'
    printf '# Generated by scripts/setup_deps.sh. Source this after activating the configured venv.\n'
    printf 'export RSRS_WORKSPACE="%s"\n' "$WORKSPACE"
    printf 'export RSRS_VENV_DIR="%s"\n' "$VENV_DIR"
    printf 'export PYTHON_INCLUDE_DIR="%s"\n' "$PYTHON_INCLUDE_DIR"
    printf 'export PYTHON_LIB_DIR="%s"\n' "$PYTHON_LIB_DIR"
    printf 'export BEMPP_KIFMM_ROOT="%s"\n' "${BEMPP_KIFMM_ROOT:-}"
    printf 'export KIFMM_ROOT="%s"\n' "${KIFMM_ROOT:-}"
    if [ -n "${BEMPP_KIFMM_LIBRARY:-}" ]; then
      printf 'export BEMPP_KIFMM_LIBRARY="%s"\n' "$BEMPP_KIFMM_LIBRARY"
      printf 'export KIFMM_LIBRARY="%s"\n' "$KIFMM_LIBRARY"
    fi
    cat <<'EOF'
export PATH="$RSRS_VENV_DIR/bin${PATH:+:$PATH}"
export PYTHONPATH="$RSRS_WORKSPACE${PYTHONPATH:+:$PYTHONPATH}"
EOF

    if [ -n "$RSRS_BLAS_LIB_DIR" ]; then
      printf 'export RSRS_BLAS_LIB_DIR="%s"\n' "$RSRS_BLAS_LIB_DIR"
      case "$(uname -s)" in
        Darwin)
          cat <<'EOF'
export DYLD_LIBRARY_PATH="$RSRS_BLAS_LIB_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
EOF
          ;;
        *)
          cat <<'EOF'
export LD_LIBRARY_PATH="$RSRS_BLAS_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOF
          ;;
      esac
    fi

    if [ "$ENABLE_EXAFMM" = "1" ]; then
      printf 'export EXAFMM_PREFIX="%s"\n' "$EXAFMM_PREFIX"
      cat <<'EOF'
export CPATH="$EXAFMM_PREFIX/include${CPATH:+:$CPATH}"
export C_INCLUDE_PATH="$EXAFMM_PREFIX/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
export CPLUS_INCLUDE_PATH="$EXAFMM_PREFIX/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LIBRARY_PATH="$EXAFMM_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PKG_CONFIG_PATH="$EXAFMM_PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
EOF

      case "$(uname -s)" in
        Darwin)
          cat <<'EOF'
export DYLD_LIBRARY_PATH="$EXAFMM_PREFIX/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
EOF
          ;;
        *)
          cat <<'EOF'
export LD_LIBRARY_PATH="$EXAFMM_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
EOF
          ;;
      esac
    fi
  } > "$env_file"

  chmod 0644 "$env_file"
  echo "[setup] Wrote reusable environment exports to $env_file"
}

base_python_has_pip() {
  "$PYTHON_BIN" -m pip --version >/dev/null 2>&1
}

ensure_virtualenv_available() {
  if "$PYTHON_BIN" -m virtualenv --version >/dev/null 2>&1; then
    return 0
  fi

  if ! base_python_has_pip; then
    echo "[setup] ERROR: $PYTHON_BIN can create a virtual environment but cannot bootstrap pip or virtualenv."
    echo "[setup] Install pip/virtualenv for the base interpreter first, or pass --python to a different interpreter."
    exit 1
  fi

  echo "[setup] Installing virtualenv for fallback venv bootstrap"
  "$PYTHON_BIN" -m pip install --user virtualenv >/dev/null
}

venv_is_usable() {
  [ -f "$VENV_DIR/bin/activate" ] && "$VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1
}

create_venv_with_fallback() {
  echo "[setup] Creating Python venv in $VENV_DIR"
  rm -rf "$VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR" || true

  if venv_is_usable; then
    return 0
  fi

  echo "[setup] Built-in venv bootstrap was incomplete; retrying with virtualenv"
  rm -rf "$VENV_DIR"
  ensure_virtualenv_available
  "$PYTHON_BIN" -m virtualenv -p "$PYTHON_BIN" "$VENV_DIR"

  if ! venv_is_usable; then
    echo "[setup] ERROR: failed to create a usable virtual environment in $VENV_DIR"
    exit 1
  fi
}

require_local_checkout() {
  local path="$1"
  local label="$2"
  local hint="$3"
  local expected_file="$4"

  if [ ! -d "$path" ]; then
    echo "[setup] ERROR: expected $label at $path"
    echo "[setup] $hint"
    exit 1
  fi

  if [ ! -e "$path/$expected_file" ]; then
    echo "[setup] ERROR: $label at $path is missing $expected_file"
    echo "[setup] $hint"
    exit 1
  fi
}

# --- Python venv bootstrap ---
VENV_CREATED=0
if [ ! -x "$VENV_DIR/bin/python" ] || ! venv_is_usable; then
  create_venv_with_fallback
  VENV_CREATED=1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

# Do not rely on an unversioned `python` executable being present in the
# base image or in the venv.  Some minimal Linux images provide only
# python3/python3.X, even though the venv itself is usable.
VENV_PYTHON="$VENV_DIR/bin/python"
if [ ! -x "$VENV_PYTHON" ]; then
  echo "[setup] ERROR: virtual-environment interpreter is missing: $VENV_PYTHON"
  exit 1
fi
VENV_BIN="$VENV_DIR/bin"
UV_BIN="$VENV_BIN/uv"
MATURIN_BIN="$VENV_BIN/maturin"

echo "[setup] Python: $("$VENV_PYTHON" --version)"
"$VENV_PYTHON" -m pip install -U pip >/dev/null
"$VENV_PYTHON" -m pip install -U uv maturin >/dev/null
if [ ! -x "$UV_BIN" ] || [ ! -x "$MATURIN_BIN" ]; then
  echo "[setup] ERROR: venv tools were not installed (uv=$UV_BIN, maturin=$MATURIN_BIN)"
  exit 1
fi
export UV_LINK_MODE=copy

export PYTHON_INCLUDE_DIR="$("$VENV_PYTHON" -c "import sysconfig; print(sysconfig.get_paths()['include'])")"
export PYTHON_LIB_DIR="$("$VENV_PYTHON" -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR') or '')")"

echo "[setup] PYTHON_INCLUDE_DIR=$PYTHON_INCLUDE_DIR"
echo "[setup] PYTHON_LIB_DIR=$PYTHON_LIB_DIR"

# --- Ensure gmsh is available inside the venv ---
TARGET_GMSH="$VENV_DIR/bin/gmsh"
SYS_GMSH="$(command -v gmsh || true)"

if [ -x "$TARGET_GMSH" ]; then
  echo "[setup] Using gmsh from venv: $TARGET_GMSH"
elif [ -n "$SYS_GMSH" ]; then
  echo "[setup] Linking system gmsh into venv: $SYS_GMSH"
  rm -f "$TARGET_GMSH"
  ln -s "$SYS_GMSH" "$TARGET_GMSH"
else
  echo "[setup] gmsh not found on PATH; installing the Python gmsh package into the venv"
  "$VENV_PYTHON" -m pip install gmsh >/dev/null
fi

if [ ! -x "$TARGET_GMSH" ]; then
  echo "[setup] ERROR: gmsh is still unavailable after setup."
  echo "[setup] Install a system gmsh binary, or ensure 'python -m pip install gmsh' succeeds for the chosen interpreter."
  exit 1
fi

# --- exafmm-t ---
if [ "$ENABLE_EXAFMM" = "1" ]; then
  require_local_checkout \
    "$LOCAL_EXAFMM_DIR" \
    "exafmm-t checkout" \
    "Run 'git submodule update --init --recursive' so the external repositories are available." \
    "setup.py"

  EXAFMM_SOURCE_DIR="$LOCAL_EXAFMM_DIR"
  EXAFMM_BUILD_DIR="$DEPS_DIR/exafmm-t"
  EXAFMM_INSTALL_MARKER="$DEPS_DIR/.exafmm_installed.ok"
  EXAFMM_INSTALL_SOURCE_FILE="$DEPS_DIR/.exafmm_install_source"
  EXAFMM_INSTALL_PREFIX_FILE="$DEPS_DIR/.exafmm_install_prefix"
  EXAFMM_INSTALL_SOURCE="$EXAFMM_SOURCE_DIR"
  EXAFMM_PREVIOUS_SOURCE="$(cat "$EXAFMM_INSTALL_SOURCE_FILE" 2>/dev/null || true)"
  EXAFMM_PREVIOUS_PREFIX="$(cat "$EXAFMM_INSTALL_PREFIX_FILE" 2>/dev/null || true)"

  configure_exafmm_runtime_env "$EXAFMM_PREFIX"

  if [ "$VENV_CREATED" = "1" ] || [ "$EXAFMM_PREVIOUS_SOURCE" != "$EXAFMM_INSTALL_SOURCE" ] || [ "$EXAFMM_PREVIOUS_PREFIX" != "$EXAFMM_PREFIX" ] || source_tree_newer_than_marker "$EXAFMM_SOURCE_DIR" "$EXAFMM_INSTALL_MARKER"; then
    echo "[setup] Staging exafmm-t from submodule checkout at $LOCAL_EXAFMM_DIR"
    sync_source_tree "$EXAFMM_SOURCE_DIR" "$EXAFMM_BUILD_DIR"
    echo "[setup] Building & installing exafmm-t"
    pushd "$EXAFMM_BUILD_DIR" >/dev/null
    mkdir -p "$EXAFMM_PREFIX"
    CFLAGS="-O3" CXXFLAGS="-O3" ./configure --prefix="$EXAFMM_PREFIX"
    make -j"$(cpu_count)"
    make install
    "$VENV_PYTHON" -m pip install .
    popd >/dev/null
    printf '%s\n' "$EXAFMM_INSTALL_SOURCE" > "$EXAFMM_INSTALL_SOURCE_FILE"
    printf '%s\n' "$EXAFMM_PREFIX" > "$EXAFMM_INSTALL_PREFIX_FILE"
    touch "$EXAFMM_INSTALL_MARKER"
  fi
else
  echo "[setup] Skipping exafmm-t setup on this platform."
  echo "[setup] ExaFMM is not supported on macOS hosts; use KiFMM, dense assembly, or Docker/linux for ExaFMM runs."
fi

# ---- Python runtime dependencies ----
# The local RSRS and so-kernels installs intentionally use --no-deps so they
# cannot replace the checked-out native extensions with remote wheels. Install
# the experiment-layer dependencies explicitly here instead.
echo "[setup] Installing Python runtime dependencies"
"$UV_BIN" pip install \
  "numpy>=1.26,<3" \
  "scipy>=1.11,<2" \
  "threadpoolctl>=3.5,<4" \
  "numpy-stl>=3.2,<5" \
  "pytest>=8,<9"

# ---- h5py ----
# A normal Python run only needs the manylinux wheel.  Building h5py from
# source is reserved for the optional Rust/HDF5 path, where it must link to
# the same system HDF5 installation as hdf5-rust.  This distinction matters
# on clusters such as Nimbus that provide no libhdf5.so at all.
BUILD_H5PY_FROM_SOURCE="${BUILD_H5PY_FROM_SOURCE:-0}"
if [ "$VENV_CREATED" = "1" ] || [ ! -f "$DEPS_DIR/.h5py_installed.ok" ]; then
  if [ "$BUILD_H5PY_FROM_SOURCE" = "1" ] || [ "$BUILD_RSRS_HDF5" = "1" ]; then
    echo "[setup] Installing h5py from source against system HDF5"
    "$UV_BIN" pip install --no-binary=h5py h5py
  else
    echo "[setup] Installing h5py from the binary wheel"
    "$UV_BIN" pip install h5py
  fi
  touch "$DEPS_DIR/.h5py_installed.ok"
fi

# ---- Bempp-cl (optimized checkout by default) ----
require_local_checkout \
  "$LOCAL_BEMPP_DIR" \
  "bempp-cl checkout" \
  "Allow backend fetching or set LOCAL_BEMPP_DIR to an existing checkout." \
  "pyproject.toml"

BEMPP_INSTALL_SOURCE="$LOCAL_BEMPP_DIR"

if [ "$VENV_CREATED" = "1" ] || [ ! -f "$DEPS_DIR/.bempp_installed.ok" ] || [ "$(cat "$DEPS_DIR/.bempp_installed.ok" 2>/dev/null || true)" != "$BEMPP_INSTALL_SOURCE" ]; then
  echo "[setup] Installing bempp-cl from checkout at $LOCAL_BEMPP_DIR"
  "$UV_BIN" pip install -e "$LOCAL_BEMPP_DIR"
  echo "$BEMPP_INSTALL_SOURCE" > "$DEPS_DIR/.bempp_installed.ok"
fi

if [ "$BUILD_KIFMM" = "1" ]; then
  # ---- KiFMM (native optimized shared library by default) ----
  require_local_checkout \
    "$LOCAL_KIFMM_DIR" \
    "KiFMM checkout" \
    "Allow backend fetching or set LOCAL_KIFMM_DIR to an existing checkout." \
    "kifmm/Cargo.toml"

  KIFMM_SOURCE_DIR="$LOCAL_KIFMM_DIR"
  KIFMM_INSTALL_MARKER="$DEPS_DIR/.kifmm_installed.ok"
  KIFMM_INSTALL_SOURCE_FILE="$DEPS_DIR/.kifmm_install_source"
  KIFMM_INSTALL_SOURCE="$KIFMM_SOURCE_DIR|$KIFMM_BUILD_MODE|${KIFMM_FEATURES:-default}|${KIFMM_RUSTFLAGS:-native}"
  KIFMM_PREVIOUS_SOURCE="$(cat "$KIFMM_INSTALL_SOURCE_FILE" 2>/dev/null || true)"

  if [ "$VENV_CREATED" = "1" ] || [ "$KIFMM_PREVIOUS_SOURCE" != "$KIFMM_INSTALL_SOURCE" ] || [ ! -f "$KIFMM_SOURCE_DIR/target/release/$(kifmm_library_name)" ] || source_tree_newer_than_marker "$KIFMM_SOURCE_DIR" "$KIFMM_INSTALL_MARKER"; then
    echo "[setup] Building KiFMM from $LOCAL_KIFMM_DIR ($KIFMM_BUILD_MODE)"
    case "$KIFMM_BUILD_MODE" in
      native)
        bash "$SO_KERNELS_ROOT/scripts/build-kifmm.sh" "$KIFMM_SOURCE_DIR"
        ;;
      legacy)
        pushd "$KIFMM_SOURCE_DIR/kifmm" >/dev/null
        "$MATURIN_BIN" develop --release
        popd >/dev/null
        ;;
      *) echo "Unknown KIFMM_BUILD_MODE: $KIFMM_BUILD_MODE" >&2; exit 1 ;;
    esac
    printf '%s\n' "$KIFMM_INSTALL_SOURCE" > "$KIFMM_INSTALL_SOURCE_FILE"
    touch "$KIFMM_INSTALL_MARKER"
  fi
  configure_kifmm_runtime_env "$KIFMM_SOURCE_DIR"
  if [ "$KIFMM_BUILD_MODE" = "native" ] && [ -z "${BEMPP_KIFMM_LIBRARY:-}" ]; then
    echo "Optimized KiFMM shared library missing after build" >&2
    exit 1
  fi
else
  echo "[setup] Skipping KiFMM build (BUILD_KIFMM=$BUILD_KIFMM)"
fi
write_local_env_file

# ---- Python kernel and sample-fed RSRS packages ----
require_local_checkout "$SO_KERNELS_ROOT" "so-kernels checkout" \
  "Clone so-kernels beside rsrs-exps or set SO_KERNELS_ROOT." "pyproject.toml"
"$UV_BIN" pip install -e "$SO_KERNELS_ROOT" --no-deps

require_local_checkout "$RSRS_ROOT" "RSRS checkout" \
  "Clone rsrs beside rsrs-exps or set RSRS_ROOT." "bindings/python/pyproject.toml"
if [ "$BUILD_RSRS_EXTENSION" = "1" ]; then
  echo "[setup] Building sample-fed RSRS Python extension"
  RSRS_MATURIN_FEATURES=()
  if [ "$BUILD_RSRS_HDF5" = "1" ]; then
    configure_hdf5_runtime_env
    RSRS_MATURIN_FEATURES+=(--features hdf5-store)
  fi
  pushd "$RSRS_ROOT/bindings/python" >/dev/null
  "$MATURIN_BIN" develop --release "${RSRS_MATURIN_FEATURES[@]}"
  popd >/dev/null
else
  echo "[setup] Skipping RSRS Python extension build"
fi
"$UV_BIN" pip install -e "$WORKSPACE" --no-deps

# If no command was provided (common with some compose setups), default to bash.
if [ "$#" -eq 0 ]; then
  exec bash
else
  exec "$@"
fi
