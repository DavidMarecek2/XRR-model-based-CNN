"""Goodness-of-fit metrics against the measured ``R(q, t)`` and the manual reference fits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from xrr_cnn.growth_model import GrowthFit
from xrr_cnn.preprocessing import ExperimentalDIPDataset


@dataclass(frozen=True)
class ScenarioMetrics:
    """Deviation of a growth fit from the data (log chi^2) and from the Parratt32 reference."""

    log_chi_squared: float
    thickness_mae_angstrom: float
    roughness_mae_angstrom: float
    sld_abs_error_1e6_inv_a2: float


def compute_log_chi_squared(
    r_experimental: ArrayLike, r_predicted: ArrayLike, floor: float = 1e-12
) -> float:
    """Mean squared deviation of the log reflectivities, ``mean((ln R_exp - ln R_pred)^2)``."""
    r_exp = np.clip(np.asarray(r_experimental, dtype=np.float64), floor, None)
    r_pred = np.clip(np.asarray(r_predicted, dtype=np.float64), floor, None)
    if r_exp.shape != r_pred.shape:
        raise ValueError(f"Shape mismatch: {r_exp.shape} vs {r_pred.shape}.")
    return float(np.mean(np.square(np.log(r_exp) - np.log(r_pred))))


def evaluate_against_manual_fit(fit: GrowthFit, dataset: ExperimentalDIPDataset) -> ScenarioMetrics:
    """Compare a growth fit with the manual individual-curve fits at the reference exposures."""
    has_film = dataset.ref_exposure_angstrom > 0.0  # the t = 0 reference row describes the bare substrate
    ref_exposure = dataset.ref_exposure_angstrom[has_film]

    def mae(predicted: ArrayLike, reference: ArrayLike) -> float:
        at_reference = np.interp(ref_exposure, dataset.exposure_angstrom, np.asarray(predicted))
        return float(np.mean(np.abs(at_reference - np.asarray(reference)[has_film])))

    return ScenarioMetrics(
        log_chi_squared=compute_log_chi_squared(dataset.reflectivity_rqt, fit.simulated_rqt),
        thickness_mae_angstrom=mae(fit.trajectory.thickness_angstrom, dataset.ref_thickness_angstrom),
        roughness_mae_angstrom=mae(fit.trajectory.roughness_angstrom, dataset.ref_roughness_angstrom),
        sld_abs_error_1e6_inv_a2=abs(
            fit.parameters.sld_1e6_inv_a2 - float(np.mean(dataset.ref_sld_1e6_inv_a2[has_film]))
        ),
    )
