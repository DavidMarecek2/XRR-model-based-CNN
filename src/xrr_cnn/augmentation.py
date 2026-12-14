"""Augmented training sets for the sparse-sampling and shot-noise CNNs (paper Steps 2-5).

Steps 2 and 4 build the augmented batches and save them under their original file names;
Steps 3 and 5 load them, rebuilding them deterministically if the earlier step was skipped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from xrr_cnn._typing import SeedLike
from xrr_cnn.constants import N_Q_POINTS, N_TIME_STEPS, PARAMETER_NAMES
from xrr_cnn.paths import DEMO_LABELS_NORM_PATH, DEMO_RQT_LINEAR_PATH, REPO_ROOT
from xrr_cnn.preprocessing import apply_poisson_noise, apply_sparse_dropout, normalize_reflectivity_log

AugmentationKind = Literal["sparse", "noise"]

# Critical-edge count rates C drawn for the shot-noise training set (Implementation of noise.ipynb)
DEFAULT_COUNT_LEVELS: tuple[float, ...] = (
    10,
    20,
    50,
    100,
    200,
    400,
    1e3,
    2e3,
    4e3,
    1e4,
    2e4,
    4e4,
    1e5,
    2e5,
    4e5,
    1e6,
    2e6,
    4e6,
)

# Upper bound of the per-map dropout rate; the paper trains on 0-99.9 %, the 50-map demo caps it
DEFAULT_MAX_DROPOUT = 0.98

DEFAULT_AUGMENTATION_SEED = 42

_BATCH_FILE_NAMES: dict[str, tuple[str, str]] = {
    "sparse": ("training_data_Drop.npy", "training_Label_Drop.npy"),
    "noise": ("training_data_Noise.npy", "training_Label_Noise.npy"),
}


def load_demo_training_set(
    rqt_path: Path | str = DEMO_RQT_LINEAR_PATH,
    labels_path: Path | str = DEMO_LABELS_NORM_PATH,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Load the demo subset: linear ``R(q, t)`` maps ``(N, 80, 109)`` and normalized labels ``(N, 10)``."""
    rqt_linear = np.asarray(np.load(rqt_path), dtype=np.float64).reshape(-1, N_TIME_STEPS, N_Q_POINTS)
    labels = np.asarray(np.load(labels_path, allow_pickle=True), dtype=np.float64)
    return rqt_linear, labels.reshape(-1, len(PARAMETER_NAMES))


def build_sparse_training_batch(
    rqt_norm: ArrayLike,
    max_dropout: float = DEFAULT_MAX_DROPOUT,
    seed: SeedLike = None,
) -> NDArray[np.float64]:
    """Apply an independent dropout rate drawn from ``U(0, max_dropout)`` to every normalized map."""
    rng = np.random.default_rng(seed)
    maps = np.asarray(rqt_norm, dtype=np.float64)
    rates = rng.uniform(0.0, max_dropout, size=len(maps))
    return np.stack(
        [apply_sparse_dropout(m, float(rate), seed=rng) for m, rate in zip(maps, rates, strict=True)]
    )


def build_noisy_training_batch(
    rqt_linear: ArrayLike,
    count_levels: tuple[float, ...] = DEFAULT_COUNT_LEVELS,
    seed: SeedLike = None,
) -> NDArray[np.float64]:
    """Apply Poisson shot noise with a count rate drawn from ``count_levels`` to every linear map."""
    rng = np.random.default_rng(seed)
    maps = np.asarray(rqt_linear, dtype=np.float64)
    return np.stack([apply_poisson_noise(m, float(rng.choice(count_levels)), seed=rng) for m in maps])


def build_augmented_batch(
    kind: AugmentationKind,
    seed: SeedLike = DEFAULT_AUGMENTATION_SEED,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build the sparse or noisy training batch ``(maps, labels)`` from the demo subset."""
    rqt_linear, labels = load_demo_training_set()
    if kind == "sparse":
        return build_sparse_training_batch(normalize_reflectivity_log(rqt_linear), seed=seed), labels
    if kind == "noise":
        return build_noisy_training_batch(rqt_linear, seed=seed), labels
    raise ValueError(f"Unsupported augmentation kind: {kind!r}")


def augmented_batch_paths(kind: AugmentationKind, cache_dir: Path | str = REPO_ROOT) -> tuple[Path, Path]:
    """File paths ``(maps, labels)`` used by the published notebooks for the given batch."""
    try:
        data_name, labels_name = _BATCH_FILE_NAMES[kind]
    except KeyError:
        raise ValueError(f"Unsupported augmentation kind: {kind!r}") from None
    return Path(cache_dir) / data_name, Path(cache_dir) / labels_name


def save_augmented_batch(
    kind: AugmentationKind,
    maps: ArrayLike,
    labels: ArrayLike,
    cache_dir: Path | str = REPO_ROOT,
) -> tuple[Path, Path]:
    """Save a batch under its published file names and return the written paths."""
    data_path, labels_path = augmented_batch_paths(kind, cache_dir)
    np.save(data_path, np.asarray(maps))
    np.save(labels_path, np.asarray(labels))
    return data_path, labels_path


def load_augmented_batch(
    kind: AugmentationKind,
    cache_dir: Path | str = REPO_ROOT,
    seed: SeedLike = DEFAULT_AUGMENTATION_SEED,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Load a batch saved by Step 2/4, or rebuild it with ``seed`` when no saved batch exists."""
    data_path, labels_path = augmented_batch_paths(kind, cache_dir)
    if data_path.exists() and labels_path.exists():
        return np.load(data_path), np.load(labels_path, allow_pickle=True)
    return build_augmented_batch(kind, seed=seed)
