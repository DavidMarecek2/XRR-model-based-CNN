"""Goodness-of-fit and thin-film trajectory accuracy metrics for real-time XRR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from xrr_cnn.growth_model import GrowthTrajectory
from xrr_cnn.preprocessing import ExperimentalDIPDataset


@dataclass(frozen=True)
class ScenarioMetrics:
    """Quantitative error metrics comparing a predicted growth scenario against reference fits."""

    log_chi_squared: float
    thickness_mae_angstrom: float
    roughness_mae_angstrom: float
    sld_abs_error_1e6_inv_a2: float


def compute_log_chi_squared(
    r_experimental: NDArray[np.floating],
    r_predicted: NDArray[np.floating],
    floor: float = 1e-12,
) -> float:
    """Compute mean squared log-reflectivity deviation ``mean((ln R_exp - ln R_pred)^2)``."""
    r_exp = np.clip(np.asarray(r_experimental, dtype=np.float64), floor, None)
    r_pred = np.clip(np.asarray(r_predicted, dtype=np.float64), floor, None)
    if r_exp.shape != r_pred.shape:
        raise ValueError(f"Shape mismatch: {r_exp.shape} vs {r_pred.shape}")
    return float(np.mean(np.square(np.log(r_exp) - np.log(r_pred))))


def evaluate_against_manual_fit(
    trajectory: GrowthTrajectory,
    film_sld_1e6_inv_a2: float,
    simulated_rqt: NDArray[np.floating],
    dataset: ExperimentalDIPDataset,
) -> ScenarioMetrics:
    """Compare predicted ``(d(t), sigma(t), SLD, R(q,t))`` against manual Parratt32 fits."""
    # Exclude t = 0 anchor when computing nonzero-film SLD error
    valid_ref = dataset.ref_exposure_angstrom > 0.0
    ref_exp = dataset.ref_exposure_angstrom[valid_ref]

    pred_d_at_ref = np.interp(ref_exp, dataset.exposure_angstrom, trajectory.thickness_angstrom)
    pred_sigma_at_ref = np.interp(ref_exp, dataset.exposure_angstrom, trajectory.roughness_angstrom)

    thickness_mae = float(np.mean(np.abs(pred_d_at_ref - dataset.ref_thickness_angstrom[valid_ref])))
    roughness_mae = float(
        np.mean(np.abs(pred_sigma_at_ref - dataset.ref_roughness_angstrom[valid_ref]))
    )
    mean_ref_sld = float(np.mean(dataset.ref_sld_1e6_inv_a2[valid_ref]))
    sld_err = float(abs(film_sld_1e6_inv_a2 - mean_ref_sld))
    chi2 = compute_log_chi_squared(dataset.reflectivity_rqt, simulated_rqt)

    return ScenarioMetrics(
        log_chi_squared=chi2,
        thickness_mae_angstrom=thickness_mae,
        roughness_mae_angstrom=roughness_mae,
        sld_abs_error_1e6_inv_a2=sld_err,
    )
