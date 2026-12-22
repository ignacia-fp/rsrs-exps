#!/usr/bin/env bash
# Build the pinned modular RSRS dependency with HDF5 and optional dense backends.
set -euo pipefail
if (($# != 2)); then
    echo 'Usage: install-native-rsrs.sh PREFIX PYTHON' >&2
    exit 2
fi
prefix=$(realpath -m "$1")
python_executable=$(realpath "$2")
repo=$(cd "$(dirname "$0")/.." && pwd)
revision=$("$python_executable" -c 'import pathlib,re,sys; print(re.search(r"bempp/rsrs.git@([0-9a-f]+)",pathlib.Path(sys.argv[1]).read_text())[1])' "$repo/pyproject.toml")
mkdir -p "$prefix"
if [[ ! -d "$prefix/source/.git" ]]; then
    git clone https://github.com/bempp/rsrs.git "$prefix/source"
    git -C "$prefix/source" checkout --detach "$revision"
fi
[[ $(git -C "$prefix/source" rev-parse HEAD) == "$revision" ]]
[[ -z $(git -C "$prefix/source" status --porcelain --untracked-files=no) ]]
export CARGO_HOME="$prefix/cargo-home"
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-2}
export PYO3_PYTHON="$python_executable"
export BINDGEN_EXTRA_CLANG_ARGS="${BINDGEN_EXTRA_CLANG_ARGS:--isystem $(gcc -print-file-name=include)}"
native_features=${RSRS_NATIVE_FEATURES:-hdf5-store,faer-parallel}
"$python_executable" -m pip install --config-settings="build-args=--features $native_features" "$prefix/source/bindings/python"
"$python_executable" -c 'from bempp_rsrs import RsrsSessionC64; assert hasattr(RsrsSessionC64,"factorize_hdf5")'
git -C "$prefix/source" rev-parse HEAD >"$prefix/source-revision.txt"
if [[ -f "$prefix/source/Cargo.lock" ]]; then
    cp "$prefix/source/Cargo.lock" "$prefix/resolved-Cargo.lock"
fi
