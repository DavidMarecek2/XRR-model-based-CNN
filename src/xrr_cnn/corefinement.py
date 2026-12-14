"""Global physics-informed XRR co-refinement using ``refnx`` and differential evolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import OptimizeResult, differential_evolution

from xrr_cnn.constants import DIP_MONOLAYER_THICKNESS_A, N_MONOLAYERS
from xrr_cnn.growth_model import GrowthTrajectory, simulate_growth_from_parameters
from xrr_cnn.preprocessing import ExperimentalDIPDataset


@dataclass(frozen=True)
class CorefinementSetup:
    """Configured ``refnx`` global objective coupled to the 10-parameter Trofimov growth model."""

    global_objective: Any
    objectives: list[Any]
    thicks: Any
    sigmas: Any
    kinetic_params: dict[str, Any]
    film_sld_param: Any
    times: NDArray[np.float64]
    n_monolayers: int
    bounds: list[tuple[float, float]]


def build_dip_corefinement_setup(
    dataset: ExperimentalDIPDataset,
    n_monolayers: int = N_MONOLAYERS,
) -> CorefinementSetup:
    """Construct coupled ``refnx`` ``ReflectModel`` objectives over all 80 ``R(q, t)`` scans."""
    from refnx.analysis import GlobalObjective, Objective, Parameter, Parameters, Transform
    from refnx.dataset import Data1D
    from refnx.reflect import SLD, ReflectModel, Slab

    times = np.linspace(0.0, 16.0, num=dataset.reflectivity_rqt.shape[0], dtype=np.float64)
    datasets_1d = [
        Data1D((dataset.q_inv_a, dataset.reflectivity_rqt[idx, :]))
        for idx in range(dataset.reflectivity_rqt.shape[0])
    ]

    g1 = Parameter(0.9, name="G1", vary=True, bounds=(0.5, 1.1))
    g2 = Parameter(0.7, name="G2", vary=True, bounds=(0.5, 1.1))
    g3 = Parameter(0.85, name="G3", vary=True, bounds=(0.7, 1.2))
    g4 = Parameter(1.09, name="G4", vary=True, bounds=(0.9, 1.7))
    a = Parameter(0.28, name="a", vary=True, bounds=(0.2, 0.6))
    b = Parameter(0.6, name="b", vary=True, bounds=(0.05, 0.7))
    c = Parameter(0.2, name="c", vary=True, bounds=(0.11, 0.4))
    d = Parameter(-5.75, name="d", vary=True, bounds=(-7.0, 0.0))
    g = Parameter(0.028, name="g", vary=True, bounds=(0.002, 0.12))

    thicks = Parameters()
    sigmas = Parameters()
    for t_val in times:
        thicks.append(Parameter(1.0, name=f"thick - {t_val:.2f}"))
        sigmas.append(Parameter(1.0, name=f"sigma - {t_val:.2f}"))

    air = SLD(0.0, "Air")()
    sio2 = SLD(19.0, "SiO2")(10.0, 2.5)
    si = SLD(20.0, "Si")(0.0, 1.0)
    film_sld = SLD(10.0, "film")
    film_sld.real.setp(vary=True, bounds=(5.0, 20.0))

    models = []
    for thick_p, sigma_p in zip(thicks, sigmas, strict=True):
        structure = air | Slab(thick_p, film_sld, sigma_p) | sio2 | si
        model = ReflectModel(structure)
        model.threads = 1
        model.dq.value = 0.0
        models.append(model)

    transform = Transform("logY")
    objectives = [
        Objective(model, data_1d, use_weights=False, transform=transform)
        for model, data_1d in zip(models, datasets_1d, strict=True)
    ]
    objectives[0].auxiliary_params = Parameters(data=(g1, g2, g3, g4, a, b, c, d, g))
    global_objective = GlobalObjective(objectives)
    bounds = [(float(p.bounds.lb), float(p.bounds.ub)) for p in global_objective.varying_parameters()]

    return CorefinementSetup(
        global_objective=global_objective,
        objectives=objectives,
        thicks=thicks,
        sigmas=sigmas,
        kinetic_params={
            "G1": g1,
            "G2": g2,
            "G3": g3,
            "G4": g4,
            "a": a,
            "b": b,
            "c": c,
            "d": d,
            "g": g,
        },
        film_sld_param=film_sld.real,
        times=times,
        n_monolayers=n_monolayers,
        bounds=bounds,
    )


def make_corefinement_cost_function(setup: CorefinementSetup) -> Any:
    """Create the negative log-likelihood cost function updating ``d(t)`` and ``sigma(t)``."""
    kp = setup.kinetic_params

    def cost_to_minimise(x_vec: NDArray[np.float64]) -> float:
        setup.global_objective.setp(x_vec)
        traj = simulate_growth_from_parameters(
            g1=float(kp["G1"]),
            g2=float(kp["G2"]),
            g3=float(kp["G3"]),
            g4=float(kp["G4"]),
            a=float(kp["a"]),
            b=float(kp["b"]),
            c=float(kp["c"]),
            d=float(kp["d"]),
            g=float(kp["g"]),
            times=setup.times,
            n_monolayers=setup.n_monolayers,
            monolayer_thickness_a=DIP_MONOLAYER_THICKNESS_A,
        )
        for thick_p, sigma_p, d_val, s_val in zip(
            setup.thicks,
            setup.sigmas,
            traj.thickness_angstrom,
            traj.roughness_angstrom,
            strict=True,
        ):
            thick_p.value = float(d_val)
            sigma_p.value = float(s_val)
        return float(setup.global_objective.nll())

    return cost_to_minimise


def run_differential_evolution_corefinement(
    setup: CorefinementSetup,
    maxiter: int = 1000,
    popsize: int = 15,
    polish: bool = True,
    seed: int = 2,
) -> tuple[OptimizeResult, GrowthTrajectory, NDArray[np.float64]]:
    """Optimize the 10-parameter global co-refinement objective via differential evolution."""
    cost_fn = make_corefinement_cost_function(setup)
    opt_res = differential_evolution(
        cost_fn,
        setup.bounds,
        maxiter=maxiter,
        popsize=popsize,
        polish=polish,
        seed=seed,
    )
    cost_fn(opt_res.x)

    kp = setup.kinetic_params
    trajectory = simulate_growth_from_parameters(
        g1=float(kp["G1"]),
        g2=float(kp["G2"]),
        g3=float(kp["G3"]),
        g4=float(kp["G4"]),
        a=float(kp["a"]),
        b=float(kp["b"]),
        c=float(kp["c"]),
        d=float(kp["d"]),
        g=float(kp["g"]),
        times=setup.times,
        n_monolayers=setup.n_monolayers,
        monolayer_thickness_a=DIP_MONOLAYER_THICKNESS_A,
    )
    rqt_fit = np.asarray([obj.generative() for obj in setup.objectives], dtype=np.float64)
    return opt_res, trajectory, rqt_fit
