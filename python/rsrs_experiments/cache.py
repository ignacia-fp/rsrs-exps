"""On-disk, row-ordered sample cache assembled from worker batches."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np


FAMILIES = ("y_test", "y_sketch", "z_test", "z_sketch")


def _load_legacy_family(directory: Path, prefix: str, *, max_rows: int | None = None) -> np.ndarray:
    """Read one historical multipart HDF5 family without the old binding API."""
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("legacy RSRS sample caches require h5py") from exc
    parts: list[np.ndarray] = []
    rows: int | None = None
    for path in sorted(directory.glob(f"{prefix}_file.*.h5")):
        with h5py.File(path, "r") as file:
            shape = tuple(int(value) for value in np.asarray(file.attrs["shape"]).reshape(-1))
            if len(shape) != 2:
                raise ValueError(f"invalid legacy sample shape {shape} in {path}")
            rows = shape[0] if rows is None else rows
            if rows != shape[0]:
                raise ValueError(f"inconsistent legacy row count in {path}")
            real = np.asarray(file["real"])
            values = real if "imag" not in file else real + 1j * np.asarray(file["imag"])
            columns = values.size // rows
            parts.append(np.asarray(values).reshape(columns, rows).T)
    if not parts or rows is None:
        raise FileNotFoundError(f"no legacy parts for {prefix} in {directory}")
    result = np.concatenate(parts, axis=1)
    return result if max_rows is None else result[: int(max_rows)]
TEST_DISTRIBUTIONS = (
    "gaussian",
    "circular_complex_gaussian",
    "sparse_jl",
    "complex_sparse_jl",
    "srht",
)
TEST_GENERATOR_VERSION = 2


def normalize_test_distribution(
    name: str,
    dtype: np.dtype | str,
    *,
    generator_version: int = TEST_GENERATOR_VERSION,
) -> str:
    normalized = str(name).strip().lower().replace("-", "_")
    aliases = {
        "auto": (
            "circular_complex_gaussian"
            if np.issubdtype(np.dtype(dtype), np.complexfloating)
            else "gaussian"
        ),
        "real_standard_normal": "gaussian",
        "circular_complex_standard_normal": "circular_complex_gaussian",
        "sparsejl": "sparse_jl",
        "complexsparsejl": "complex_sparse_jl",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in TEST_DISTRIBUTIONS:
        raise ValueError(
            f"unknown test distribution {name!r}; choose {', '.join(TEST_DISTRIBUTIONS)}"
        )
    if not np.issubdtype(np.dtype(dtype), np.complexfloating) and normalized in {
        "circular_complex_gaussian",
        "complex_sparse_jl",
    }:
        raise ValueError(f"{normalized} requires a complex operator dtype")
    if (
        generator_version != 1
        and np.issubdtype(np.dtype(dtype), np.complexfloating)
        and normalized in {
            "gaussian",
            "sparse_jl",
            "srht",
        }
    ):
        raise ValueError(
            f"{normalized} is real-valued; use circular_complex_gaussian or "
            "complex_sparse_jl for a complex operator"
        )
    return normalized


def gaussian_rows(
    dimension: int,
    row_start: int,
    row_stop: int,
    seed: int,
    family: int,
    dtype: np.dtype | str,
) -> np.ndarray:
    """Recreate deterministic Gaussian test rows from cache metadata.

    Each row owns an independent ``SeedSequence`` derived from the global
    seed, test family, and global row index.  The result is therefore
    independent of worker count, batching, resumption, and load order.
    """

    dtype = np.dtype(dtype)
    complex_values = np.issubdtype(dtype, np.complexfloating)
    rows = np.empty((row_stop - row_start, dimension), dtype=dtype)
    for row in range(row_start, row_stop):
        rng = np.random.default_rng(np.random.SeedSequence([seed, family, row]))
        values = rng.standard_normal(dimension)
        if complex_values:
            values = values + 1j * rng.standard_normal(dimension)
        rows[row - row_start] = values
    return rows


_MASK64 = (1 << 64) - 1
_FAMILY_STREAMS = (0x595F544553545F31, 0x5A5F544553545F31)


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _canonical_word(seed: int, family: int, counter: int) -> int:
    return _splitmix64(
        (int(seed) ^ _FAMILY_STREAMS[int(family)] ^ ((counter * 0xD1342543DE82EF95) & _MASK64))
        & _MASK64
    )


def _normal_at(seed: int, family: int, scalar_index: int) -> float:
    pair = scalar_index // 2
    first = pair * 2
    denominator = float(1 << 53)
    u1 = ((_canonical_word(seed, family, first) >> 11) + 0.5) / denominator
    u2 = ((_canonical_word(seed, family, first + 1) >> 11) + 0.5) / denominator
    radius = math.sqrt(-2.0 * math.log(u1))
    angle = math.tau * u2
    return radius * (math.cos(angle) if scalar_index % 2 == 0 else math.sin(angle))


def _python_canonical_rows(
    dimension: int,
    row_start: int,
    row_stop: int,
    seed: int,
    family: int,
    dtype: np.dtype,
    distribution: str,
    sparse_inverse_density: int,
    generator_version: int,
) -> np.ndarray:
    """Small dependency-free fallback for the Rust canonical generator."""

    if sparse_inverse_density < 1:
        raise ValueError("sparse_inverse_density must be positive")
    complex_output = np.issubdtype(dtype, np.complexfloating)
    result = np.empty((row_stop - row_start, dimension), dtype=dtype)
    order = 1 << max(0, (dimension - 1).bit_length())
    if distribution == "srht" and row_stop > order:
        raise ValueError(f"SRHT supports at most {order} rows for dimension {dimension}")
    multiplier = _canonical_word(seed, family, 0x535248545F524F57) | 1
    offset = _canonical_word(seed, family, 0x535248545F4F4646)
    sparse_scale = math.sqrt(sparse_inverse_density)
    for row in range(row_start, row_stop):
        for column in range(dimension):
            scalar_index = row * dimension + column
            if distribution == "gaussian":
                value = _normal_at(seed, family, scalar_index)
            elif distribution == "circular_complex_gaussian":
                real_index = scalar_index * 2
                value = complex(
                    _normal_at(seed, family, real_index),
                    _normal_at(seed, family, real_index + 1),
                ) / math.sqrt(2.0)
            elif distribution in {"sparse_jl", "complex_sparse_jl"}:
                if generator_version == 1:
                    occupied = _canonical_word(seed, family, scalar_index * 2)
                    present = occupied % sparse_inverse_density == 0
                    phase = _canonical_word(seed, family, scalar_index * 2 + 1)
                elif generator_version == TEST_GENERATOR_VERSION:
                    block = row // sparse_inverse_density
                    occupancy_counter = (
                        (0x534A4C545F4F4343 if distribution == "sparse_jl" else 0x43534A4C5F4F4343)
                        ^ ((block * 0x9E3779B97F4A7C15) & _MASK64)
                        ^ ((column * 0xBF58476D1CE4E5B9) & _MASK64)
                    )
                    present = row % sparse_inverse_density == (
                        _canonical_word(seed, family, occupancy_counter)
                        % sparse_inverse_density
                    )
                    phase_counter = (
                        (0x534A4C545F534947 if distribution == "sparse_jl" else 0x43534A4C5F504841)
                        ^ ((block * 0x9E3779B97F4A7C15) & _MASK64)
                        ^ ((column * 0xBF58476D1CE4E5B9) & _MASK64)
                    )
                    phase = _canonical_word(seed, family, phase_counter)
                else:
                    raise ValueError(f"unsupported test generator version {generator_version}")
                if not present:
                    value = 0.0j if complex_output else 0.0
                else:
                    if distribution == "sparse_jl":
                        value = sparse_scale if phase & 1 == 0 else -sparse_scale
                    else:
                        value = (
                            sparse_scale,
                            1j * sparse_scale,
                            -sparse_scale,
                            -1j * sparse_scale,
                        )[phase & 3]
            else:
                hadamard_row = (multiplier * row + offset) & (order - 1)
                hadamard_sign = 1.0 if (hadamard_row & column).bit_count() % 2 == 0 else -1.0
                diagonal = _canonical_word(seed, family, 0x535248545F440000 + column)
                value = hadamard_sign * (1.0 if diagonal & 1 == 0 else -1.0)
            result[row - row_start, column] = value
    return result


def test_rows(
    dimension: int,
    row_start: int,
    row_stop: int,
    seed: int,
    family: int,
    dtype: np.dtype | str,
    distribution: str = "auto",
    sparse_inverse_density: int = 8,
    generator_version: int = TEST_GENERATOR_VERSION,
) -> np.ndarray:
    """Generate canonical test rows shared by Rust and Python.

    The native extension is used in production. The pure-Python fallback
    implements the same counter-based recipe for lightweight source-tree tests.
    """

    dtype = np.dtype(dtype)
    distribution = normalize_test_distribution(
        distribution, dtype, generator_version=generator_version
    )
    try:
        from bempp_rsrs import generate_test_rows
    except (ImportError, AttributeError):
        return _python_canonical_rows(
            dimension,
            row_start,
            row_stop,
            seed,
            family,
            dtype,
            distribution,
            sparse_inverse_density,
            generator_version,
        )
    values = generate_test_rows(
        distribution,
        int(seed),
        "y" if int(family) == 0 else "z",
        int(row_start),
        int(row_stop - row_start),
        int(dimension),
        complex_output=np.issubdtype(dtype, np.complexfloating),
        sparse_inverse_density=int(sparse_inverse_density),
        generator_version=int(generator_version),
    )
    return np.asarray(values, dtype=dtype)


@dataclass(frozen=True)
class SampleCache:
    path: Path

    @property
    def legacy_directory(self) -> Path | None:
        """Return a historical multipart HDF5 directory, if present."""

        candidates = (self.path, self.path / "sampling")
        for candidate in candidates:
            if next(candidate.glob("y_test_file.*.h5"), None) is not None:
                return candidate
        return None

    @property
    def manifest(self) -> dict:
        manifest = self.path / "manifest.json"
        if manifest.is_file():
            return json.loads(manifest.read_text())
        legacy = self.legacy_directory
        if legacy is None:
            raise FileNotFoundError(f"no sample-cache manifest or legacy HDF5 parts in {self.path}")
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError("legacy RSRS sample caches require h5py") from exc
        first = sorted(legacy.glob("y_test_file.*.h5"))[0]
        with h5py.File(first, "r") as file:
            shape = tuple(int(value) for value in np.asarray(file.attrs["shape"]).reshape(-1))
            if len(shape) != 2:
                raise ValueError(f"invalid legacy sample shape {shape} in {first}")
            dtype = np.dtype(np.complex128 if "imag" in file else np.float64)
        return {
            "format": "legacy_multipart_hdf5",
            "dimension": shape[1],
            "sample_count": shape[0],
            "dtype": str(dtype),
            "has_z": bool(list(legacy.glob("z_test_file.*.h5"))),
            "legacy_directory": str(legacy),
        }

    @property
    def chunks_dir(self) -> Path:
        return self.path / "chunks"

    def chunk_paths(self) -> list[Path]:
        return sorted(self.chunks_dir.glob("batch_*.npz"))

    def arrays(
        self,
        *,
        mmap_mode: str | None = "r",
        max_rows: int | None = None,
    ) -> dict[str, np.ndarray]:
        manifest = self.manifest
        sample_count = int(manifest["sample_count"])
        if max_rows is not None:
            if max_rows < 1:
                raise ValueError("max_rows must be positive")
            sample_count = min(sample_count, int(max_rows))
        if manifest.get("format") == "legacy_multipart_hdf5":
            legacy = Path(manifest["legacy_directory"])
            names = FAMILIES if manifest["has_z"] else FAMILIES[:2]
            return {
                name: _load_legacy_family(legacy, name, max_rows=sample_count)
                for name in names
            }
        names = FAMILIES if manifest["has_z"] else FAMILIES[:2]
        arrays_dir = self.path / "arrays"
        stored = set(manifest.get("stored_families", names))
        values = {
            name: np.load(arrays_dir / f"{name}.npy", mmap_mode=mmap_mode)[:sample_count]
            for name in names
            if name in stored and (arrays_dir / f"{name}.npy").is_file()
        }
        missing_tests = [name for name in names if name.endswith("_test") and name not in values]
        if missing_tests:
            generator = manifest.get("test_generator")
            if not isinstance(generator, dict) or generator.get("type") not in {
                "gaussian_seed_sequence",
                "rsrs_counter_based",
            }:
                raise ValueError(
                    f"cache {self.path} omits test matrices but has no supported generator metadata"
                )
            families = generator.get("families", {"y_test": 0, "z_test": 1})
            for name in missing_tests:
                arguments = (
                    int(manifest["dimension"]), 0, sample_count,
                    int(generator["seed"]), int(families[name]),
                    np.dtype(manifest["dtype"]),
                )
                values[name] = (
                    gaussian_rows(*arguments)
                    if generator.get("type") == "gaussian_seed_sequence"
                    else test_rows(
                        *arguments,
                        distribution=str(generator.get("distribution", "auto")),
                        sparse_inverse_density=int(generator.get("sparse_inverse_density", 8)),
                        generator_version=int(generator.get("version", 1)),
                    )
                )
        return {name: values[name] for name in names}

    def sample_bundle(self, *, max_rows: int | None = None):
        from bempp_rsrs import SampleBundle

        legacy = self.legacy_directory
        if legacy is not None and not (self.path / "manifest.json").is_file():
            values = self.arrays(max_rows=max_rows)
            bundle = SampleBundle(
                values["y_test"], values["y_sketch"],
                values.get("z_test"), values.get("z_sketch"),
            )
            if bundle.z_test is None or not np.iscomplexobj(bundle.y_test):
                return bundle
            # Historical Rust caches store the Trans sketch family in RSRS's
            # internal representation: conj(Omega_z)^T and
            # conj(A^T Omega_z)^T.  The Python/native API accepts the natural
            # algebraic-transpose pair and performs that conjugation itself.
            # Convert exactly once at the legacy-cache boundary.
            return SampleBundle(
                bundle.y_test,
                bundle.y_sketch,
                np.conjugate(bundle.z_test),
                np.conjugate(bundle.z_sketch),
            )

        values = self.arrays(max_rows=max_rows)
        return SampleBundle(
            values["y_test"],
            values["y_sketch"],
            values.get("z_test"),
            values.get("z_sketch"),
        )

    def sketch_inputs(self, *, max_rows: int | None = None) -> dict[str, Any]:
        """Return only the stored sketches and deterministic test recipes.

        Sketch-only caches are the preferred hand-off to native RSRS: the Rust
        binding regenerates canonical test rows from the recorded seeds, so the
        Python process never materialises a second ``N x s`` pair.  Full/legacy
        caches deliberately raise here and continue through ``sample_bundle``
        so their historical loading semantics remain unchanged.
        """
        manifest = self.manifest
        generator = manifest.get("test_generator")
        stored = set(manifest.get("stored_families", ()))
        if not isinstance(generator, dict) or generator.get("type") != "rsrs_counter_based":
            raise ValueError("cache has no canonical deterministic test generator")
        required = {"y_sketch"} | ({"z_sketch"} if manifest.get("has_z") else set())
        if not required.issubset(stored):
            raise ValueError("cache does not store the complete sketch-only family")
        values = self.arrays(max_rows=max_rows)
        return {
            "y_sketch": values["y_sketch"],
            "z_sketch": values.get("z_sketch"),
            "y_seed": int(generator.get("seed", manifest.get("seed", 0))),
            "z_seed": int(generator.get("seed", manifest.get("seed", 0))),
            "z_adjoint": str(generator.get("z_convention", "transpose")).lower()
            in {"adjoint", "conjugate_transpose"},
        }

    def iter_chunks(self) -> Iterator[tuple[Path, dict[str, np.ndarray]]]:
        for path in self.chunk_paths():
            with np.load(path) as data:
                yield path, {name: np.asarray(data[name]) for name in data.files}


def assemble_cache(
    path: Path,
    batch_results: list[dict],
    *,
    store_test_matrices: bool = True,
    seed: int = 0,
    distribution: str = "auto",
    sparse_inverse_density: int = 8,
    generator_version: int = TEST_GENERATOR_VERSION,
) -> SampleCache:
    ordered = sorted(batch_results, key=lambda item: item["row_start"])
    if not ordered or ordered[0]["row_start"] != 0:
        raise RuntimeError("sample batches do not start at row zero")
    expected = 0
    for item in ordered:
        if item["row_start"] != expected:
            raise RuntimeError(
                f"sample batch gap or overlap at row {expected}: {item['row_start']}"
            )
        expected = item["row_stop"]

    total = expected
    dimension = int(ordered[0]["dimension"])
    dtype = np.dtype(ordered[0]["dtype"])
    has_z = bool(ordered[0]["has_z"])
    all_names = FAMILIES if has_z else FAMILIES[:2]
    names = (
        all_names
        if store_test_matrices
        else tuple(name for name in all_names if name.endswith("_sketch"))
    )
    arrays_dir = path / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        name: np.lib.format.open_memmap(
            arrays_dir / f"{name}.npy", mode="w+", dtype=dtype, shape=(total, dimension)
        )
        for name in names
    }
    for item in ordered:
        with np.load(item["chunk"]) as chunk:
            row_slice = slice(item["row_start"], item["row_stop"])
            for name in names:
                if name in chunk:
                    values = np.asarray(chunk[name])
                elif name.endswith("_test"):
                    family = 0 if name == "y_test" else 1
                    values = test_rows(
                        dimension,
                        item["row_start"],
                        item["row_stop"],
                        seed,
                        family,
                        dtype,
                        distribution,
                        sparse_inverse_density,
                        generator_version,
                    )
                else:
                    raise RuntimeError(f"{item['chunk']}: missing {name}")
                if values.shape != (item["row_stop"] - item["row_start"], dimension):
                    raise RuntimeError(f"{item['chunk']}: invalid {name} shape {values.shape}")
                outputs[name][row_slice] = values
    for output in outputs.values():
        output.flush()
    return SampleCache(path)
