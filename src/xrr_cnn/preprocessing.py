"""Normalization of reflectivities and labels, measurement-degradation models, and data loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import poisson

from xrr_cnn._typing import SeedLike
from xrr_cnn.constants import LOG_NORMALIZATION_SPAN
from xrr_cnn.paths import EXPERIMENTAL_DATA_DIR

ScalingPreset = Literal["standard", "noise"]

# Affine label scaling ``normalized = (physical + offset) * scale`` of the published checkpoints.
# "standard" decodes the baseline and sparse-sampling models; "noise" reproduces Label_Norm.npy
# and decodes the shot-noise model. Columns follow PARAMETER_NAMES: G1 G2 G3 G4 a b c d g sld.
_LABEL_SCALING: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {
    "standard": (
        np.array([-0.1, -0.2, -0.2, 0.0, 0.0, 0.5, 0.0, 6.1, 0.0, 0.0]),
        np.array([1.0, 1.0, 1.0, 0.7, 1.5, 1 / 1.5, 3.0, 1 / 7.0, 20.0, 1 / 1.5e15]),
    ),
    "noise": (
        np.array([-0.1, -0.2, -0.2, 0.0, 0.0, 0.5, 0.0, 7.1, 0.0, 0.0]),
        np.array([1.0, 1.0, 1.0, 0.55, 1.5, 1 / 1.3, 2.0, 1 / 7.5, 9.0, 1 / 2.0e15]),
    ),
}


@dataclass(frozen=True)
class ExperimentalDIPDataset:
    """Real-time XRR of DIP growth at 403 K (ESRF ID10B) with manual Parratt32 reference fits."""

    q_inv_a: NDArray[np.float64]
    reflectivity_rqt: NDArray[np.float64]  # linear R, shape (N_t, N_q)
    reflectivity_norm: NDArray[np.float64]  # log-normalized R, shape (N_t, N_q)
    exposure_angstrom: NDArray[np.float64]  # nominal exposure of each scan
    ref_exposure_angstrom: NDArray[np.float64]
    ref_thickness_angstrom: NDArray[np.float64]
    ref_roughness_angstrom: NDArray[np.float64]
    ref_sld_1e6_inv_a2: NDArray[np.float64]


def normalize_reflectivity_log(
    reflectivity: ArrayLike,
    log_span: float = LOG_NORMALIZATION_SPAN,
) -> NDArray[np.float64]:
    """Map ``R`` in ``[exp(-S), 1]`` onto ``[0, 1]`` via ``(ln R + S) / S``; zero counts map to 0."""
    r_arr = np.clip(np.asarray(reflectivity, dtype=np.float64), 0.0, 1.0)
    with np.errstate(divide="ignore"):
        normalized = (np.log(r_arr) + log_span) / log_span
    return np.where(r_arr > 0.0, normalized, 0.0)


def denormalize_reflectivity_log(
    norm_reflectivity: ArrayLike,
    log_span: float = LOG_NORMALIZATION_SPAN,
) -> NDArray[np.float64]:
    """Invert :func:`normalize_reflectivity_log`."""
    return np.exp((np.asarray(norm_reflectivity, dtype=np.float64) - 1.0) * log_span)


def _label_scaling(preset: ScalingPreset) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        return _LABEL_SCALING[preset]
    except KeyError:
        raise ValueError(f"Unsupported scaling preset: {preset!r}") from None


def normalize_growth_labels(labels: ArrayLike, preset: ScalingPreset) -> NDArray[np.float64]:
    """Scale physical parameter vectors ``(..., 10)`` to the CNN's ``[0, 1]`` target range."""
    offset, scale = _label_scaling(preset)
    return (np.asarray(labels, dtype=np.float64) + offset) * scale


def denormalize_growth_labels(norm_labels: ArrayLike, preset: ScalingPreset) -> NDArray[np.float64]:
    """Map normalized CNN outputs ``(..., 10)`` back to physical growth parameters."""
    offset, scale = _label_scaling(preset)
    return np.asarray(norm_labels, dtype=np.float64) / scale - offset


def apply_sparse_dropout(
    data: ArrayLike,
    dropout_rate: float,
    *,
    rescale: bool = True,
    seed: SeedLike = None,
) -> NDArray[np.float64]:
    """Zero a random ``dropout_rate`` fraction of points to emulate sparse ``(q, t)`` sampling.

    With ``rescale=True`` the kept points are scaled by ``1 / (1 - dropout_rate)``, matching the
    Keras ``Dropout`` layer that the sparse-sampling CNN saw during training.
    """
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must satisfy 0.0 <= dropout_rate < 1.0.")

    arr = np.asarray(data, dtype=np.float64)
    keep_probability = 1.0 - dropout_rate
    keep = np.random.default_rng(seed).random(arr.shape) < keep_probability
    scale = 1.0 / keep_probability if rescale else 1.0
    return np.where(keep, arr * scale, 0.0)


def apply_poisson_noise(
    reflectivity_linear: ArrayLike,
    max_counts_cps: float,
    *,
    log_normalize: bool = True,
    log_span: float = LOG_NORMALIZATION_SPAN,
    seed: SeedLike = None,
) -> NDArray[np.float64]:
    """Photon shot noise ``Poisson(C * R) / C`` for ``C`` counts in the total-reflection region."""
    if max_counts_cps <= 0.0:
        raise ValueError("max_counts_cps must be positive.")

    expected_counts = np.clip(np.asarray(reflectivity_linear, dtype=np.float64), 0.0, 1.0) * max_counts_cps
    rng = np.random.default_rng(seed)
    noisy = poisson.rvs(mu=expected_counts, random_state=rng) / max_counts_cps
    return normalize_reflectivity_log(noisy, log_span=log_span) if log_normalize else noisy


def load_experimental_dip_dataset(data_dir: Path | str = EXPERIMENTAL_DATA_DIR) -> ExperimentalDIPDataset:
    """Load ``Data_DIP_403K.dat`` (row 0: q, rows 1-80: R) and the Parratt32 reference fits."""
    folder = Path(data_dir)
    raw_data = np.asarray(np.load(folder / "Data_DIP_403K.dat", allow_pickle=True), dtype=np.float64)
    raw_labels = np.asarray(np.load(folder / "Labels_DIP_403K.dat", allow_pickle=True), dtype=np.float64)
    ref_exposure, ref_thickness, ref_roughness, ref_sld = raw_labels

    reflectivity = np.clip(raw_data[1:], 1e-12, 1.0)
    return ExperimentalDIPDataset(
        q_inv_a=raw_data[0],
        reflectivity_rqt=reflectivity,
        reflectivity_norm=normalize_reflectivity_log(reflectivity),
        exposure_angstrom=np.linspace(0.0, ref_exposure[-1], len(reflectivity)),
        ref_exposure_angstrom=ref_exposure,
        ref_thickness_angstrom=ref_thickness,
        ref_roughness_angstrom=ref_roughness,
        ref_sld_1e6_inv_a2=ref_sld,
    )
