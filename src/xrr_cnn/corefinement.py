"""Global co-refinement of all ``R(q, t)`` scans with ``refnx`` and differential evolution.

Rather than fitting every scan independently, the film thickness and roughness of each scan are
slaved to the growth model, so the whole time series is described by the nine kinetic
parameters plus the film SLD.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, differential_evolution

from xrr_cnn.constants import (
    KINETIC_PARAMETER_NAMES,
    MAX_TIME_AU,
    N_MONOLAYERS,
    SYNTHETIC_PARAMETER_BOUNDS,
    SYNTHETIC_SUBSTRATE,
    SubstrateConfig,
)
from xrr_cnn.growth_model import GrowthParameters, GrowthTrajectory, simulate_growth
from xrr_cnn.preprocessing import ExperimentalDIPDataset

if TYPE_CHECKING:
    from refnx.analysis import GlobalObjective, Objective, Parameter, Parameters

# refnx expresses SLDs in 10^-6 Å^-2; the growth parameters use m^-2
_M_INV2_TO_REFNX_SLD = 1e-14

# Starting point of the published co-refinement (Co-ref_model.ipynb)
INITIAL_GROWTH_PARAMETERS = GrowthParameters(
    g1=0.9, g2=0.7, g3=0.85, g4=1.09, a=0.28, b=0.6, c=0.2, d=-5.75, g=0.028, sld=10e14
)

# Search space: the synthetic training ranges with a wider asymptote ``g`` and film SLD range
COREFINEMENT_BOUNDS: dict[str, tuple[float, float]] = {
    **SYNTHETIC_PARAMETER_BOUNDS,
    "g": (0.002, 0.12),
    "sld": (5e14, 20e14),
}


@dataclass(frozen=True)
class CorefinementSetup:
    """``refnx`` objectives of all scans, coupled through the growth-model parameters."""

    global_objective: GlobalObjective
    objectives: list[Objective]
    thicknesses: Parameters  # film thickness per scan [Å], set from the growth model
    roughnesses: Parameters  # film roughness per scan [Å], set from the growth model
    kinetic_params: dict[str, Parameter]
    film_sld: Parameter  # [10^-6 Å^-2]
    times: NDArray[np.float64]
    n_monolayers: int

    @property
    def bounds(self) -> list[tuple[float, float]]:
        """Bounds of the varying parameters, in the order expected by ``global_objective.setp``."""
        return [
            (float(p.bounds.lb), float(p.bounds.ub)) for p in self.global_objective.varying_parameters()
        ]


@dataclass(frozen=True)
class CorefinementResult:
    """Outcome of :func:`run_differential_evolution_corefinement`."""

    optimize_result: OptimizeResult
    parameters: GrowthParameters
    trajectory: GrowthTrajectory
    simulated_rqt: NDArray[np.float64]


def build_dip_corefinement_setup(
    dataset: ExperimentalDIPDataset,
    n_monolayers: int = N_MONOLAYERS,
    substrate: SubstrateConfig = SYNTHETIC_SUBSTRATE,
    initial: GrowthParameters = INITIAL_GROWTH_PARAMETERS,
) -> CorefinementSetup:
    """Create one ``air | film | SiO2 | Si`` model per scan, all sharing the growth parameters."""
    from refnx.analysis import GlobalObjective, Objective, Parameter, Parameters, Transform
    from refnx.dataset import Data1D
    from refnx.reflect import SLD, ReflectModel, Slab

    times = np.linspace(0.0, MAX_TIME_AU, len(dataset.reflectivity_rqt))
    start = initial.as_dict()
    kinetic_params = {
        name: Parameter(start[name], name=name, vary=True, bounds=COREFINEMENT_BOUNDS[name])
        for name in KINETIC_PARAMETER_NAMES
    }
    thicknesses = Parameters(data=[Parameter(1.0, name=f"thickness t={t:.2f}") for t in times])
    roughnesses = Parameters(data=[Parameter(1.0, name=f"roughness t={t:.2f}") for t in times])

    film_sld = SLD(initial.sld * _M_INV2_TO_REFNX_SLD, name="film")
    sld_lower, sld_upper = COREFINEMENT_BOUNDS["sld"]
    film_sld.real.setp(
        vary=True, bounds=(sld_lower * _M_INV2_TO_REFNX_SLD, sld_upper * _M_INV2_TO_REFNX_SLD)
    )
    air = SLD(0.0, name="air")()
    oxide = SLD(substrate.oxide_sld_m_inv2 * _M_INV2_TO_REFNX_SLD, name="SiO2")(
        substrate.oxide_thickness_a, substrate.oxide_roughness_a
    )
    silicon = SLD(substrate.silicon_sld_m_inv2 * _M_INV2_TO_REFNX_SLD, name="Si")(
        0.0, substrate.silicon_roughness_a
    )

    log_transform = Transform("logY")
    objectives = []
    for scan, thickness, roughness in zip(dataset.reflectivity_rqt, thicknesses, roughnesses, strict=True):
        model = ReflectModel(air | Slab(thickness, film_sld, roughness) | oxide | silicon)
        model.threads = 1
        model.dq.value = 0.0
        data = Data1D((dataset.q_inv_a, scan))
        objectives.append(Objective(model, data, use_weights=False, transform=log_transform))
    # The kinetic parameters belong to no slab; attaching them lets the global objective vary them
    objectives[0].auxiliary_params = Parameters(data=list(kinetic_params.values()))

    return CorefinementSetup(
        global_objective=GlobalObjective(objectives),
        objectives=objectives,
        thicknesses=thicknesses,
        roughnesses=roughnesses,
        kinetic_params=kinetic_params,
        film_sld=film_sld.real,
        times=times,
        n_monolayers=n_monolayers,
    )


def current_growth_parameters(setup: CorefinementSetup) -> GrowthParameters:
    """Growth parameters currently held by the ``refnx`` objective."""
    kinetics = [float(setup.kinetic_params[name].value) for name in KINETIC_PARAMETER_NAMES]
    return GrowthParameters.from_vector([*kinetics, float(setup.film_sld.value) / _M_INV2_TO_REFNX_SLD])


def simulate_current_growth(setup: CorefinementSetup) -> GrowthTrajectory:
    """Solve the growth model for the parameters currently held by the ``refnx`` objective."""
    return simulate_growth(
        current_growth_parameters(setup), times=setup.times, n_monolayers=setup.n_monolayers
    )


def make_corefinement_cost_function(setup: CorefinementSetup) -> Callable[[NDArray[np.float64]], float]:
    """Negative log-likelihood of all scans as a function of the varying ``refnx`` parameters."""

    def negative_log_likelihood(values: NDArray[np.float64]) -> float:
        setup.global_objective.setp(values)
        trajectory = simulate_current_growth(setup)
        for thickness, roughness, d, sigma in zip(
            setup.thicknesses,
            setup.roughnesses,
            trajectory.thickness_angstrom,
            trajectory.roughness_angstrom,
            strict=True,
        ):
            thickness.value = float(d)
            roughness.value = float(sigma)
        return float(setup.global_objective.nll())

    return negative_log_likelihood


def run_differential_evolution_corefinement(
    setup: CorefinementSetup,
    *,
    maxiter: int = 1000,
    popsize: int = 15,
    polish: bool = True,
    seed: int = 2,
) -> CorefinementResult:
    """Minimize the global negative log-likelihood with ``scipy.optimize.differential_evolution``."""
    cost = make_corefinement_cost_function(setup)
    optimum = differential_evolution(
        cost, setup.bounds, maxiter=maxiter, popsize=popsize, polish=polish, seed=seed
    )
    cost(optimum.x)  # leave the refnx models at the optimum

    return CorefinementResult(
        optimize_result=optimum,
        parameters=current_growth_parameters(setup),
        trajectory=simulate_current_growth(setup),
        simulated_rqt=np.asarray([objective.generative() for objective in setup.objectives]),
    )
