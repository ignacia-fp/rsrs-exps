#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RSRS_ROOT="${RSRS_ROOT:-$ROOT/../rsrs}"
SO_KERNELS_ROOT="${SO_KERNELS_ROOT:-$ROOT/../so-kernels}"
RSRS_VENDOR="${RSRS_VENDOR:-/tmp/rsrs-vendor}"
KIFMM_VENDOR="${KIFMM_VENDOR:-/tmp/kifmm-vendor}"
WHEELHOUSE="${IRENE_WHEELHOUSE:-}"
OUT="${1:-$ROOT/../rsrs-irene-bundle-$(date +%Y%m%d-%H%M%S).tar.gz}"

for path in "$ROOT" "$RSRS_ROOT" "$SO_KERNELS_ROOT" "$ROOT/external/bempp-cl" "$ROOT/external/exafmm-t" "$ROOT/external/kifmm-for-rsrs"; do
  [ -d "$path" ] || { echo "[bundle] missing source tree: $path" >&2; exit 1; }
done
for path in "$RSRS_VENDOR" "$KIFMM_VENDOR"; do
  [ -d "$path" ] || { echo "[bundle] missing Cargo vendor tree: $path" >&2; exit 1; }
done

stage="$(mktemp -d /tmp/rsrs-irene-bundle.XXXXXX)"
trap 'rm -rf "$stage"' EXIT
bundle="$stage/rsrs-irene-bundle"
mkdir -p "$bundle" "$bundle/.vendor/rsrs" "$bundle/.vendor/kifmm"

copy_tree() {
  local source="$1" dest="$2"
  mkdir -p "$dest"
  COPYFILE_DISABLE=1 tar -C "$source" \
    --exclude=.git --exclude=.venv --exclude=.deps --exclude=target \
    --exclude=build --exclude=dist --exclude='*.egg-info' \
    --exclude=__pycache__ --exclude='*.pyc' --exclude=results \
    --exclude=logs -cf - . | tar -C "$dest" -xf -
}

copy_tree "$ROOT" "$bundle/rsrs-exps"
copy_tree "$RSRS_ROOT" "$bundle/rsrs"
copy_tree "$SO_KERNELS_ROOT" "$bundle/so-kernels"
COPYFILE_DISABLE=1 tar -C "$RSRS_VENDOR" -cf - . | tar -C "$bundle/.vendor/rsrs" -xf -
COPYFILE_DISABLE=1 tar -C "$KIFMM_VENDOR" -cf - . | tar -C "$bundle/.vendor/kifmm" -xf -

mkdir -p "$bundle/rsrs/.cargo" "$bundle/rsrs-exps/external/kifmm-for-rsrs/.cargo"
cat > "$bundle/rsrs/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "vendored-sources"
[source.vendored-sources]
directory = "../rsrs-exps/.vendor/rsrs"
[net]
offline = true
EOF
cat > "$bundle/rsrs-exps/external/kifmm-for-rsrs/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = "vendored-sources"
[source.vendored-sources]
directory = "../../.vendor/kifmm"
[net]
offline = true
EOF

if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
  copy_tree "$WHEELHOUSE" "$bundle/wheelhouse"
else
  mkdir -p "$bundle/wheelhouse"
  printf '%s\n' 'No Python wheelhouse was supplied. Populate wheelhouse/ before offline installation.' > "$bundle/wheelhouse/README.txt"
fi

cp "$ROOT/scripts/install_irene_bundle.sh" "$bundle/install_irene_bundle.sh"
chmod 0755 "$bundle/install_irene_bundle.sh"
{
  echo "created=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "rsrs_exps=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo uncommitted)"
  echo "rsrs=$(git -C "$RSRS_ROOT" rev-parse HEAD 2>/dev/null || echo uncommitted)"
  echo "so_kernels=$(git -C "$SO_KERNELS_ROOT" rev-parse HEAD 2>/dev/null || echo uncommitted)"
  echo "wheelhouse=$([ -n "$WHEELHOUSE" ] && echo supplied || echo missing)"
} > "$bundle/MANIFEST.txt"

mkdir -p "$(dirname "$OUT")"
tar -C "$stage" -czf "$OUT" rsrs-irene-bundle
printf '[bundle] wrote %s\n' "$OUT"
du -h "$OUT"
