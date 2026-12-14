"""Data-handling and reflectivity curve generation utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_SRC_DIR = Path(__file__).resolve().parent / "src"
if not _SRC_DIR.exists():
    _SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config_loader import config  # noqa: E402
from xrr_cnn.reflectivity import (  # noqa: E402
    apply_shot_noise,
    apply_slit_convolution,
    gauss,
    make_reflectivity_curves,
)


def _get_label_bounds() -> tuple[list[float], list[float]]:
    min_thickness, max_thickness = config().get_thickness()
    min_roughness, max_roughness = config().get_roughness()
    min_sld, max_sld = config().get_scattering_length_density()
    return (
        min_thickness + min_roughness + min_sld,
        max_thickness + max_roughness + max_sld,
    )


def restore_labels(labels: NDArray[np.floating]) -> NDArray[np.float64]:
    """Restore min-max normalized labels using bounds from ``config_loader``."""
    arr = np.asarray(labels, dtype=np.float64).copy()
    min_labels, max_labels = _get_label_bounds()
    for idx, (lo, hi) in enumerate(zip(min_labels, max_labels, strict=True)):
        if lo == hi:
            arr = np.insert(arr, idx, hi, axis=1)
        else:
            arr[:, idx] = arr[:, idx] * (hi - lo) + lo
    return arr


def normalize_labels(labels: NDArray[np.floating]) -> NDArray[np.float64]:
    """Min-max normalize label columns using bounds from ``config_loader``."""
    arr = np.asarray(labels, dtype=np.float64).copy()
    min_labels, max_labels = _get_label_bounds()
    for idx, (lo, hi) in enumerate(zip(min_labels, max_labels, strict=True)):
        if hi != lo:
            arr[:, idx] = (arr[:, idx] - lo) / (hi - lo)
    return arr


def remove_oxide_thickness(labels: NDArray[np.floating]) -> NDArray[np.float64]:
    """Remove native oxide thickness column (column index 1)."""
    return np.delete(np.asarray(labels, dtype=np.float64), 1, axis=1)


def insert_oxide_thickness(
    path_train_data: str | Path,
    labels: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Re-insert native oxide thickness column from reference ASCII table."""
    train_data = np.loadtxt(path_train_data, skiprows=1)
    return np.insert(np.asarray(labels, dtype=np.float64), 1, train_data[:, 1], axis=1)


def remove_constant_labels(labels: NDArray[np.floating]) -> NDArray[np.float64]:
    """Drop columns whose configured min and max bounds are identical."""
    arr = np.asarray(labels, dtype=np.float64).copy()
    min_labels, max_labels = _get_label_bounds()
    for idx in reversed(range(arr.shape[1])):
        if min_labels[idx] == max_labels[idx]:
            arr = np.delete(arr, idx, axis=1)
    return arr


__all__ = [
    "apply_shot_noise",
    "apply_slit_convolution",
    "gauss",
    "insert_oxide_thickness",
    "make_reflectivity_curves",
    "normalize_labels",
    "remove_constant_labels",
    "remove_oxide_thickness",
    "restore_labels",
]
