"""Modified Trofimov kinetic rate-equation model for layer-by-layer thin-film growth."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import integrate

from xrr_cnn.constants import (
    DIP_MONOLAYER_THICKNESS_A,
    MAX_TIME_AU,
    N_MONOLAYERS,
    SYNTHETIC_PARAMETER_BOUNDS,
    TIME_STEP_AU,
)


@dataclass(frozen=True)
class GrowthTrajectory:
    """Time-resolved monolayer coverages, film thickness, and interfacial roughness."""

    times: NDArray[np.float64]
    monolayer_indices: NDArray[np.float64]
    thetacrit: NDArray[np.float64]
    coverages: NDArray[np.float64]
    thickness_ml: NDArray[np.float64]
    roughness_ml: NDArray[np.float64]
    thickness_angstrom: NDArray[np.float64]
    roughness_angstrom: NDArray[np.float64]


def feeding_zone_xi(
    theta: NDArray[np.float64] | float,
    theta_crit: NDArray[np.float64] | float,
) -> NDArray[np.float64]:
    """Compute the feeding-zone fraction ``Xi_n(Theta_n, Theta_{n,cr})`` above critical coverage."""
    theta_arr = np.asarray(theta, dtype=np.float64)
    crit_arr = np.asarray(theta_crit, dtype=np.float64)
    result = np.zeros(np.broadcast_shapes(theta_arr.shape, crit_arr.shape), dtype=np.float64)

    above_crit = theta_arr > crit_arr
    saturated = above_crit & ((theta_arr >= 1.0) | (crit_arr >= 1.0))
    interior = above_crit & (theta_arr > 0.0) & (theta_arr < 1.0) & (crit_arr > 0.0) & (crit_arr < 1.0)

    result[saturated] = 1.0
    if np.any(interior):
        expo_theta = np.sqrt(-np.log(1.0 - np.broadcast_to(theta_arr, result.shape)[interior]))
        expo_crit = np.sqrt(-np.log(1.0 - np.broadcast_to(crit_arr, result.shape)[interior]))
        diff = expo_theta - expo_crit
        result[interior] = 1.0 - np.exp(-(diff * diff))

    return result


def compute_critical_coverages(
    a: float,
    b: float,
    c: float,
    d: float,
    g: float,
    n_monolayers: int = N_MONOLAYERS,
) -> NDArray[np.float64]:
    """Compute critical coverages ``Theta_{n,cr}`` via piecewise ``tanh`` + exponential crossover."""
    x = np.linspace(0.0, float(n_monolayers), n_monolayers, dtype=np.float64)
    denom = 0.5 * np.tanh(-0.5 * d) + 0.5
    z = a * ((0.5 * np.tanh(-0.5 * (x + d)) + 0.5) / denom)

    last_above_idx = 0
    for j in range(n_monolayers):
        if z[j] > c:
            last_above_idx = j
        else:
            z[j] = (c - g) * np.exp(-b * x[j - last_above_idx]) + g
    return np.clip(z, 0.0, 0.999999)


def trofimov_ode_rhs(
    coverages: NDArray[np.float64],
    _time: float,
    thetacrit: NDArray[np.float64],
    growth_rates: Sequence[float],
) -> NDArray[np.float64]:
    """Evaluate coupled Trofimov rate equations ``dTheta_n / dt`` for monolayers ``1..N``."""
    r1, r2, r3, r_bulk = (
        float(growth_rates[0]),
        float(growth_rates[1]),
        float(growth_rates[2]),
        float(growth_rates[3]),
    )
    n_layers = len(thetacrit)
    rates = np.zeros(n_layers, dtype=np.float64)

    xi = feeding_zone_xi(coverages, thetacrit)

    if coverages[0] < 0.99999999:
        rates[0] = r1 * (1.0 - coverages[0]) + r2 * (coverages[0] - xi[0])
    rates[1] = r2 * (xi[0] - coverages[1]) + r_bulk * (coverages[1] - xi[1])
    rates[2] = r3 * (xi[1] - coverages[2]) + r_bulk * (coverages[2] - xi[2])
    rates[3:] = r_bulk * (xi[2 : n_layers - 1] - xi[3:n_layers])
    return rates


def solve_growth_ode(
    growth_rates: Sequence[float],
    thetacrit: NDArray[np.float64],
    times: NDArray[np.float64] | Sequence[float] | None = None,
    monolayer_thickness_a: float = DIP_MONOLAYER_THICKNESS_A,
    mxstep: int = 500,
) -> GrowthTrajectory:
    """Integrate the coupled monolayer ODE system to obtain ``d(t)`` and ``sigma(t)``."""
    if times is None:
        t_arr = np.arange(0.0, MAX_TIME_AU, TIME_STEP_AU, dtype=np.float64)
    else:
        t_arr = np.asarray(times, dtype=np.float64)

    n_layers = len(thetacrit)
    x0 = np.zeros(n_layers, dtype=np.float64)
    sol = integrate.odeint(trofimov_ode_rhs, x0, t_arr, args=(thetacrit, growth_rates), mxstep=mxstep)

    coverages = sol.T  # shape: (n_layers, n_times)
    thickness_ml = np.sum(coverages, axis=0)

    layer_numbers = np.arange(1, n_layers, dtype=np.float64)[:, None]
    layer_deltas = coverages[:-1, :] - coverages[1:, :]
    variance_ml2 = np.abs(np.sum(layer_deltas * (layer_numbers - thickness_ml[None, :]) ** 2, axis=0))
    roughness_ml = np.sqrt(variance_ml2)

    return GrowthTrajectory(
        times=t_arr,
        monolayer_indices=np.linspace(0.0, float(n_layers), n_layers, dtype=np.float64),
        thetacrit=np.asarray(thetacrit, dtype=np.float64),
        coverages=coverages,
        thickness_ml=thickness_ml,
        roughness_ml=roughness_ml,
        thickness_angstrom=thickness_ml * monolayer_thickness_a,
        roughness_angstrom=roughness_ml * monolayer_thickness_a,
    )


def simulate_growth_from_parameters(
    g1: float,
    g2: float,
    g3: float,
    g4: float,
    a: float,
    b: float,
    c: float,
    d: float,
    g: float,
    times: NDArray[np.float64] | Sequence[float] | None = None,
    n_monolayers: int = N_MONOLAYERS,
    monolayer_thickness_a: float = DIP_MONOLAYER_THICKNESS_A,
) -> GrowthTrajectory:
    """Compute critical coverages and solve the Trofimov growth trajectory from 9 kinetic parameters."""
    thetacrit = compute_critical_coverages(a=a, b=b, c=c, d=d, g=g, n_monolayers=n_monolayers)
    return solve_growth_ode(
        growth_rates=(g1, g2, g3, g4),
        thetacrit=thetacrit,
        times=times,
        monolayer_thickness_a=monolayer_thickness_a,
    )


def sample_random_growth_parameters(
    n_samples: int,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Uniformly sample ``(n_samples, 10)`` physical parameter vectors ``[G1..G4, a, b, c, d, g, sld]``."""
    rng = np.random.default_rng(seed)
    cols = [
        rng.uniform(low, high, size=n_samples)
        for low, high in SYNTHETIC_PARAMETER_BOUNDS.values()
    ]
    return np.column_stack(cols)
