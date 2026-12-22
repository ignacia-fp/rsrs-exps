#!/bin/bash
#MSUB -r rsrs-refresh-build
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 16
#MSUB -M 3500
#MSUB -T 14400
#MSUB -m work
set -eo pipefail
PREFIX=/ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/experiments/rsrs-refresh-20261222
cd "$PREFIX"
exec >>build.log 2>&1
date -Is
source /ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/activate.sh
module load tbb/26.0.0
export PATH="$RUST_EXEDIR:$(dirname "$LLVM_CONFIG"):$PATH"
BASE_PYTHON=$(command -v python)
export RSRS_REFRESH_BUILD_ROOT=/ccc/scratch/cont003/gen18004/fierroma/rsrs-refresh-20261222
mkdir -p "$RSRS_REFRESH_BUILD_ROOT/cargo-home"
if ! test -f "$RSRS_REFRESH_BUILD_ROOT/vendor/.unpacked"; then
    tar -xzf "$RSRS_REFRESH_BUILD_ROOT/vendor.tar.gz" -C "$RSRS_REFRESH_BUILD_ROOT"
    touch "$RSRS_REFRESH_BUILD_ROOT/vendor/.unpacked"
fi
"$BASE_PYTHON" -m venv "$PREFIX/venv"
export RSRS_REFRESH_ROOT="$PREFIX"
"$BASE_PYTHON" - <<'PY'
import json, os, subprocess, sys
from pathlib import Path
root=Path(os.environ['RSRS_REFRESH_ROOT'])
site=subprocess.check_output([str(root/'venv/bin/python'),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],universal_newlines=True).strip()
paths=[p for p in sys.path if p.endswith(('site-packages','dist-packages'))]
Path(site,'platform-dependencies.pth').write_text('\n'.join(paths)+'\n')
config=(root/'vendor-config.toml').read_text()
scratch=Path(os.environ['RSRS_REFRESH_BUILD_ROOT'])
config=config.replace('directory = "target/native/irene-rsrs-refresh-20261222/vendor"','directory = "'+str(scratch/'vendor')+'"')
(scratch/'cargo-home/config.toml').write_text(config)
print('[installation] inherited platform dependency directories',json.dumps(paths),flush=True)
PY
source "$PREFIX/venv/bin/activate"
# Activating a nested virtualenv restores its saved PATH; restore module tools
# afterwards so Cargo remains visible inside the batch job.
export PATH="$RUST_EXEDIR:$(dirname "$LLVM_CONFIG"):$PATH"
command -v cargo
cargo --version
python -m pip install --no-index --no-deps --force-reinstall wheels/*.whl
export CARGO_HOME="$RSRS_REFRESH_BUILD_ROOT/cargo-home" CARGO_TARGET_DIR="$RSRS_REFRESH_BUILD_ROOT/build"
export RUSTFLAGS='-C target-cpu=native' PYO3_PYTHON="$PREFIX/venv/bin/python"
export LIBCLANG_PATH=$("$LLVM_CONFIG" --libdir) HDF5_DIR="$HDF5_ROOT"
export LIBRARY_PATH="$OPENBLAS_LIBDIR:$HDF5_LIBDIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_MAX_ACTIVE_LEVELS=1 OMP_DYNAMIC=FALSE
export RAYON_NUM_THREADS=16 NUMBA_NUM_THREADS=16 NUMBA_THREADING_LAYER=tbb
export OMP_PROC_BIND=false OPENBLAS_MAIN_FREE=1 GOTOBLAS_MAIN_FREE=1 MALLOC_ARENA_MAX=2
unset OMP_PLACES GOMP_CPU_AFFINITY RSRS_EXPERIMENT_SCHEDULING_PROFILE
cargo test --offline --locked --release -j8 --manifest-path src/rsrs/Cargo.toml -p rsrs-core --features faer-parallel --lib -- --test-threads=1
cargo test --offline --locked --release -j8 --manifest-path src/rsrs/Cargo.toml -p rsrs --features hdf5-store,faer-parallel --test hdf5_workspace -- --test-threads=1
cargo build --offline --locked --release -j8 --manifest-path src/rsrs/Cargo.toml -p bempp-rsrs-python --features hdf5-store,faer-parallel
mkdir -p python/bempp_rsrs lib cache/numba cache/matplotlib
cp src/rsrs/bindings/python/python/bempp_rsrs/*.py python/bempp_rsrs/
install -m755 "$CARGO_TARGET_DIR/release/lib_bempp_rsrs.so" python/bempp_rsrs/_bempp_rsrs.abi3.so
strip --strip-unneeded python/bempp_rsrs/_bempp_rsrs.abi3.so
cp /ccc/work/cont003/gen18004/fierroma/rsrs-suite-20261221/lib/libkifmm.so lib/libkifmm.so
cp /ccc/work/cont003/gen18004/fierroma/pollution-platform/tools/inlet-tetraleaf-e3a58ef/lib/libbempp_tetraleaf.so lib/libbempp_tetraleaf.so
export RSRS_CPU_BUDGET=16
source "$PREFIX/activate.sh"
ccc_mprun -n1 python -u verify-stack.py
sha256sum lib/*.so python/bempp_rsrs/_bempp_rsrs.abi3.so >library.sha256
touch installation-complete
date -Is
