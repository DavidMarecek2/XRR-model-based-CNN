"""Modified Trofimov rate-equation model of layer-by-layer thin-film growth.

Following Woll et al. (Phys. Rev. B 84, 075479, 2011), the coverage ``Theta_n(t)`` of every
monolayer ``n`` evolves under coupled rate equations. Layer ``n + 1`` starts to nucleate once
layer ``n`` exceeds its critical coverage ``Theta_{n,cr}``; film thickness and RMS roughness
follow directly from the coverage profile.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate

from xrr_cnn._typing import SeedLike
from xrr_cnn.constants import (
    DIP_MONOLAYER_THICKNESS_A,
    MAX_TIME_AU,
    N_MONOLAYERS,
    PARAMETER_NAMES,
    SYNTHETIC_PARAMETER_BOUNDS,
    TIME_STEP_AU,
)

# Coverage above which the first monolayer counts as closed (keeps log(1 - Theta) finite)
_FIRST_LAYER_CLOSED = 0.99999999
_MAX_CRITICAL_COVERAGE = 0.999999
_ODE_MAX_STEPS = 500


@dataclass(frozen=True)
class GrowthParameters:
    """The 10 physical labels regressed by the CNN.

    ``g1``-``g4`` are the growth rates of the 1st, 2nd, 3rd and all following monolayers,
    ``a``-``g`` shape the critical-coverage profile (see :func:`compute_critical_coverages`),
    and ``sld`` is the film scattering length density in ``m^-2``.
    """

    g1: float
    g2: float
    g3: float
    g4: float
    a: float
    b: float
    c: float
    d: float
    g: float
    sld: float

    @classmethod
    def from_vector(cls, values: ArrayLike) -> GrowthParameters:
        """Create from a length-10 vector ordered as :data:`~xrr_cnn.constants.PARAMETER_NAMES`."""
        vector = np.asarray(values, dtype=np.float64).ravel()
        if vector.size != len(PARAMETER_NAMES):
            raise ValueError(f"Expected {len(PARAMETER_NAMES)} values, got {vector.size}.")
        return cls(*(float(value) for value in vector))

    def to_vector(self) -> NDArray[np.float64]:
        """Return the values ordered as :data:`~xrr_cnn.constants.PARAMETER_NAMES`."""
        return np.array(astuple(self), dtype=np.float64)

    def as_dict(self) -> dict[str, float]:
        """Map the published parameter names (``"G1"``, ..., ``"sld"``) to their values."""
        return dict(zip(PARAMETER_NAMES, astuple(self), strict=True))

    @property
    def growth_rates(self) -> tuple[float, float, float, float]:
        return (self.g1, self.g2, self.g3, self.g4)

    @property
    def sld_1e6_inv_a2(self) -> float:
        """Film SLD in the conventional ``10^-6 Å^-2`` units."""
        return self.sld / 1e14


@dataclass(frozen=True)
class GrowthTrajectory:
    """Monolayer coverages over time and the resulting film thickness and RMS roughness."""

    times: NDArray[np.float64]
    thetacrit: NDArray[np.float64]
    coverages: NDArray[np.float64]  # shape (n_monolayers, n_times)
    thickness_ml: NDArray[np.float64]
    roughness_ml: NDArray[np.float64]
    monolayer_thickness_a: float = DIP_MONOLAYER_THICKNESS_A

    @property
    def thickness_angstrom(self) -> NDArray[np.float64]:
        return self.thickness_ml * self.monolayer_thickness_a

    @property
    def roughness_angstrom(self) -> NDArray[np.float64]:
        return self.roughness_ml * self.monolayer_thickness_a

    @property
    def monolayer_grid(self) -> NDArray[np.float64]:
        """Monolayer coordinate on which :attr:`thetacrit` is defined."""
        return monolayer_grid(len(self.thetacrit))


class GrowthFit(Protocol):
    """A growth-model description of an ``R(q, t)`` data set (CNN prediction or co-refinement)."""

    @property
    def parameters(self) -> GrowthParameters: ...

    @property
    def trajectory(self) -> GrowthTrajectory: ...

    @property
    def simulated_rqt(self) -> NDArray[np.float64]: ...


def default_time_grid() -> NDArray[np.float64]:
    """Growth times ``0, 0.2, ..., 15.8`` (arb. u.), one per measured ``R(q, t)`` scan."""
    return np.arange(0.0, MAX_TIME_AU, TIME_STEP_AU, dtype=np.float64)


def monolayer_grid(n_monolayers: int = N_MONOLAYERS) -> NDArray[np.float64]:
    """Monolayer coordinate ``linspace(0, N, N)`` used by the published critical-coverage profile."""
    return np.linspace(0.0, float(n_monolayers), n_monolayers, dtype=np.float64)


def feeding_zone_xi(theta: ArrayLike, theta_crit: ArrayLike) -> NDArray[np.float64]:
    """Fraction ``Xi_n`` of layer ``n`` that feeds layer ``n + 1`` once ``Theta_n > Theta_{n,cr}``."""
    theta_arr, crit_arr = np.broadcast_arrays(
        np.asarray(theta, dtype=np.float64),
        np.asarray(theta_crit, dtype=np.float64),
    )
    xi = np.zeros(theta_arr.shape, dtype=np.float64)

    above_crit = theta_arr > crit_arr
    saturated = above_crit & ((theta_arr >= 1.0) | (crit_arr >= 1.0))
    interior = above_crit & (theta_arr > 0.0) & (theta_arr < 1.0) & (crit_arr > 0.0) & (crit_arr < 1.0)

    xi[saturated] = 1.0
    delta = np.sqrt(-np.log1p(-theta_arr[interior])) - np.sqrt(-np.log1p(-crit_arr[interior]))
    xi[interior] = 1.0 - np.exp(-(delta**2))
    return xi


def compute_critical_coverages(
    a: float,
    b: float,
    c: float,
    d: float,
    g: float,
    n_monolayers: int = N_MONOLAYERS,
) -> NDArray[np.float64]:
    """Critical coverages ``Theta_{n,cr}`` as a ``tanh`` profile with an exponential tail.

    The profile starts at ``a`` and follows a ``tanh`` shifted by ``d``. Once it drops below the
    crossover value ``c`` it decays as ``(c - g) * exp(-b * x) + g`` towards the asymptote ``g``,
    where ``x`` is measured from the crossover monolayer.
    """
    x = monolayer_grid(n_monolayers)
    profile = a * (0.5 * np.tanh(-0.5 * (x + d)) + 0.5) / (0.5 * np.tanh(-0.5 * d) + 0.5)

    crossover_idx = 0
    for idx in range(n_monolayers):
        if profile[idx] > c:
            crossover_idx = idx
        else:
            profile[idx] = (c - g) * np.exp(-b * x[idx - crossover_idx]) + g
    return np.clip(profile, 0.0, _MAX_CRITICAL_COVERAGE)


def trofimov_ode_rhs(
    coverages: NDArray[np.float64],
    _time: float,
    thetacrit: NDArray[np.float64],
    growth_rates: Sequence[float],
) -> NDArray[np.float64]:
    """Right-hand side ``dTheta_n / dt`` with separate rates for the first three monolayers."""
    rate_1, rate_2, rate_3, rate_bulk = growth_rates
    xi = feeding_zone_xi(coverages, thetacrit)
    rates = np.zeros_like(coverages)

    if coverages[0] < _FIRST_LAYER_CLOSED:
        rates[0] = rate_1 * (1.0 - coverages[0]) + rate_2 * (coverages[0] - xi[0])
    rates[1] = rate_2 * (xi[0] - coverages[1]) + rate_bulk * (coverages[1] - xi[1])
    rates[2] = rate_3 * (xi[1] - coverages[2]) + rate_bulk * (coverages[2] - xi[2])
    rates[3:] = rate_bulk * (xi[2:-1] - xi[3:])
    return rates


def solve_growth_ode(
    growth_rates: Sequence[float],
    thetacrit: NDArray[np.float64],
    times: ArrayLike | None = None,
    monolayer_thickness_a: float = DIP_MONOLAYER_THICKNESS_A,
) -> GrowthTrajectory:
    """Integrate the coupled monolayer equations and derive thickness and roughness."""
    t = default_time_grid() if times is None else np.asarray(times, dtype=np.float64)
    initial = np.zeros(len(thetacrit), dtype=np.float64)
    solution = integrate.odeint(
        trofimov_ode_rhs,
        initial,
        t,
        args=(thetacrit, tuple(growth_rates)),
        mxstep=_ODE_MAX_STEPS,
    )

    coverages = solution.T
    thickness_ml = coverages.sum(axis=0)
    # Roughness = standard deviation of the height distribution P(n) = Theta_n - Theta_{n+1}
    layer_heights = np.arange(1, len(thetacrit), dtype=np.float64)[:, None]
    height_variance = np.sum((coverages[:-1] - coverages[1:]) * (layer_heights - thickness_ml) ** 2, axis=0)

    return GrowthTrajectory(
        times=t,
        thetacrit=np.asarray(thetacrit, dtype=np.float64),
        coverages=coverages,
        thickness_ml=thickness_ml,
        roughness_ml=np.sqrt(np.abs(height_variance)),
        monolayer_thickness_a=monolayer_thickness_a,
    )


def simulate_growth(
    params: GrowthParameters,
    times: ArrayLike | None = None,
    n_monolayers: int = N_MONOLAYERS,
    monolayer_thickness_a: float = DIP_MONOLAYER_THICKNESS_A,
) -> GrowthTrajectory:
    """Solve the growth model for ``params``; the film SLD does not affect the kinetics."""
    thetacrit = compute_critical_coverages(params.a, params.b, params.c, params.d, params.g, n_monolayers)
    return solve_growth_ode(params.growth_rates, thetacrit, times, monolayer_thickness_a)


def sample_random_growth_parameters(n_samples: int, seed: SeedLike = None) -> list[GrowthParameters]:
    """Draw parameter sets uniformly from :data:`~xrr_cnn.constants.SYNTHETIC_PARAMETER_BOUNDS`."""
    rng = np.random.default_rng(seed)
    columns = [rng.uniform(*SYNTHETIC_PARAMETER_BOUNDS[name], size=n_samples) for name in PARAMETER_NAMES]
    return [GrowthParameters.from_vector(row) for row in np.column_stack(columns)]
