"""Normalization, sparse-sampling dropout, Poisson shot-noise, and experimental dataset loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import poisson

from xrr_cnn.constants import LOG_NORMALIZATION_SPAN, MAX_EXPOSURE_ANGSTROM

ScalingPreset = Literal["standard", "noise"]


@dataclass(frozen=True)
class ExperimentalDIPDataset:
    """Real-time ESRF ID10B DIP (403 K) XRR growth map and manual Parratt32 reference fits."""

    q_inv_a: NDArray[np.float64]
    reflectivity_rqt: NDArray[np.float64]
    reflectivity_norm: NDArray[np.float64]
    exposure_angstrom: NDArray[np.float64]
    ref_exposure_angstrom: NDArray[np.float64]
    ref_thickness_angstrom: NDArray[np.float64]
    ref_roughness_angstrom: NDArray[np.float64]
    ref_sld_1e6_inv_a2: NDArray[np.float64]


def normalize_reflectivity_log(
    reflectivity: NDArray[np.floating],
    log_span: float = LOG_NORMALIZATION_SPAN,
) -> NDArray[np.float64]:
    """Map linear reflectivity ``R in [exp(-log_span), 1]`` into ``[0, 1]`` via ``(ln R + S) / S``."""
    r_arr = np.asarray(reflectivity, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = (np.log(np.clip(r_arr, 0.0, 1.0)) + log_span) / log_span
    return np.where(np.isfinite(norm) & (r_arr > 0.0), norm, 0.0)


def denormalize_reflectivity_log(
    norm_reflectivity: NDArray[np.floating],
    log_span: float = LOG_NORMALIZATION_SPAN,
) -> NDArray[np.float64]:
    """Invert ``(ln R + S) / S`` back to linear reflectivity ``R``."""
    norm_arr = np.asarray(norm_reflectivity, dtype=np.float64)
    return np.exp(norm_arr * log_span - log_span)


def normalize_growth_labels(
    labels: NDArray[np.floating],
    preset: ScalingPreset = "noise",
) -> NDArray[np.float64]:
    """Map physical 10-parameter vectors ``[G1..G4, a, b, c, d, g, sld]`` into ``[0, 1]``."""
    raw = np.asarray(labels, dtype=np.float64)
    single = raw.ndim == 1
    arr = np.atleast_2d(raw).copy()

    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] - 0.1
    out[:, 1] = arr[:, 1] - 0.2
    out[:, 2] = arr[:, 2] - 0.2
    out[:, 4] = arr[:, 4] * 1.5

    if preset == "standard":
        out[:, 3] = arr[:, 3] * 0.7
        out[:, 5] = (arr[:, 5] + 0.5) / 1.5
        out[:, 6] = arr[:, 6] * 3.0
        out[:, 7] = (arr[:, 7] + 6.1) / 7.0
        out[:, 8] = arr[:, 8] * 20.0
        out[:, 9] = arr[:, 9] / 1.5e15
    elif preset == "noise":
        out[:, 3] = arr[:, 3] * 0.55
        out[:, 5] = (arr[:, 5] + 0.5) / 1.3
        out[:, 6] = arr[:, 6] * 2.0
        out[:, 7] = (arr[:, 7] + 7.1) / 7.5
        out[:, 8] = arr[:, 8] * 9.0
        out[:, 9] = arr[:, 9] / 2.0e15
    else:
        raise ValueError(f"Unsupported scaling preset: {preset!r}")

    return out[0] if single else out


def denormalize_growth_labels(
    norm_labels: NDArray[np.floating],
    preset: ScalingPreset = "standard",
) -> NDArray[np.float64]:
    """Invert normalized CNN output predictions ``[0, 1]^10`` back to physical growth parameters."""
    norm = np.asarray(norm_labels, dtype=np.float64)
    single = norm.ndim == 1
    arr = np.atleast_2d(norm).copy()

    out = np.empty_like(arr, dtype=np.float64)
    out[:, 0] = arr[:, 0] + 0.1
    out[:, 1] = arr[:, 1] + 0.2
    out[:, 2] = arr[:, 2] + 0.2
    out[:, 4] = arr[:, 4] / 1.5

    if preset == "standard":
        out[:, 3] = arr[:, 3] / 0.7
        out[:, 5] = arr[:, 5] * 1.5 - 0.5
        out[:, 6] = arr[:, 6] / 3.0
        out[:, 7] = arr[:, 7] * 7.0 - 6.1
        out[:, 8] = arr[:, 8] / 20.0
        out[:, 9] = arr[:, 9] * 1.5e15
    elif preset == "noise":
        out[:, 3] = arr[:, 3] / 0.55
        out[:, 5] = arr[:, 5] * 1.3 - 0.5
        out[:, 6] = arr[:, 6] / 2.0
        out[:, 7] = arr[:, 7] * 7.5 - 7.1
        out[:, 8] = arr[:, 8] / 9.0
        out[:, 9] = arr[:, 9] * 2.0e15
    else:
        raise ValueError(f"Unsupported scaling preset: {preset!r}")

    return out[0] if single else out


def apply_sparse_dropout(
    data: NDArray[np.floating],
    dropout_rate: float,
    rescale: bool = True,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Randomly zero out ``dropout_rate`` fraction of reflectivity points to emulate sparse sampling.

    When ``rescale=True`` (matching Keras inverted ``Dropout(..., training=True)``),
    surviving points are scaled by ``1 / (1 - dropout_rate)`` so the first Conv2D layer's
    activation magnitude stays invariant across sampling densities.
    """
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must satisfy 0.0 <= dropout_rate < 1.0.")

    arr = np.asarray(data, dtype=np.float64)
    if dropout_rate == 0.0:
        return arr.copy()

    rng = np.random.default_rng(seed)
    keep_prob = 1.0 - dropout_rate
    keep_mask = (rng.random(arr.shape) < keep_prob).astype(np.float64)
    scale = (1.0 / keep_prob) if rescale else 1.0
    return arr * keep_mask * scale


def apply_poisson_noise(
    reflectivity_linear: NDArray[np.floating],
    max_counts_cps: float,
    log_normalize: bool = True,
    log_span: float = LOG_NORMALIZATION_SPAN,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Simulate photon shot noise ``Poisson(C * R) / C`` at critical-edge count rate ``C``."""
    if max_counts_cps <= 0.0:
        raise ValueError("max_counts_cps must be positive.")

    r_clipped = np.clip(np.asarray(reflectivity_linear, dtype=np.float64), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    noisy_linear = poisson.rvs(mu=r_clipped * max_counts_cps, random_state=rng) / float(max_counts_cps)

    if not log_normalize:
        return noisy_linear
    return normalize_reflectivity_log(noisy_linear, log_span=log_span)


def load_experimental_dip_dataset(data_dir: Path | str) -> ExperimentalDIPDataset:
    """Load the ESRF ID10B DIP (403 K) ``R(q, t)`` dataset and manual Parratt32 reference fits."""
    folder = Path(data_dir)
    raw_data = np.asarray(np.load(folder / "Data_DIP_403K.dat", allow_pickle=True), dtype=np.float64)
    raw_labels = np.asarray(np.load(folder / "Labels_DIP_403K.dat", allow_pickle=True), dtype=np.float64)

    q_inv_a = raw_data[0, :]
    rqt = np.clip(raw_data[1:, :], 1e-12, 1.0)
    rqt_norm = normalize_reflectivity_log(rqt)
    max_qcm_exposure = float(raw_labels[0, -1]) if raw_labels.size else MAX_EXPOSURE_ANGSTROM
    exposure = np.linspace(0.0, max_qcm_exposure, rqt.shape[0], dtype=np.float64)

    return ExperimentalDIPDataset(
        q_inv_a=q_inv_a,
        reflectivity_rqt=rqt,
        reflectivity_norm=rqt_norm,
        exposure_angstrom=exposure,
        ref_exposure_angstrom=raw_labels[0, :],
        ref_thickness_angstrom=raw_labels[1, :],
        ref_roughness_angstrom=raw_labels[2, :],
        ref_sld_1e6_inv_a2=raw_labels[3, :],
    )
