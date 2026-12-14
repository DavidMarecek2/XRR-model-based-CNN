"""Physical constants, substrate optical parameters, and kinetic parameter bounds."""

from __future__ import annotations

from dataclasses import dataclass

# Diindenoperylene (DIP) standing-up molecular monolayer spacing (16.6 Å)
DIP_MONOLAYER_THICKNESS_A: float = 16.6

# Reciprocal-space and time-series grid dimensions for R(q, t)
Q_MIN_INV_A: float = 0.01
Q_MAX_INV_A: float = 0.14
N_Q_POINTS: int = 109

N_TIME_STEPS: int = 80
N_MONOLAYERS: int = 35
TIME_STEP_AU: float = 0.2
MAX_TIME_AU: float = 16.0
MAX_EXPOSURE_ANGSTROM: float = 265.6

LOG_NORMALIZATION_SPAN: float = 20.0
# -ln(1e-8): span used to re-normalize reconstructed maps in the shot-noise workflow (Step 8)
NOISE_MODEL_LOG_SPAN: float = 18.420680743952367

PARAMETER_NAMES: tuple[str, ...] = (
    "G1",
    "G2",
    "G3",
    "G4",
    "a",
    "b",
    "c",
    "d",
    "g",
    "sld",
)
# The nine parameters that drive the growth kinetics (everything except the film SLD)
KINETIC_PARAMETER_NAMES: tuple[str, ...] = PARAMETER_NAMES[:-1]

PARAMETER_DISPLAY_LABELS: dict[str, str] = {
    "G1": "G₁ (1st ML rate)",
    "G2": "G₂ (2nd ML rate)",
    "G3": "G₃ (3rd ML rate)",
    "G4": "G₄ (bulk ML rate)",
    "a": "a (initial θ_cr)",
    "b": "b (exp decay rate)",
    "c": "c (crossover θ_cr)",
    "d": "d (tanh shift)",
    "g": "g (asymptotic θ_cr)",
    "sld": "SLD [m⁻²]",
}

# Uniform sampling ranges used for synthetic training data generation
SYNTHETIC_PARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "G1": (0.5, 1.1),
    "G2": (0.5, 1.1),
    "G3": (0.7, 1.2),
    "G4": (0.9, 1.7),
    "a": (0.2, 0.6),
    "b": (0.05, 0.7),
    "c": (0.11, 0.4),
    "d": (-7.0, 0.0),
    "g": (0.002, 0.105),
    "sld": (8.5e14, 18.5e14),
}


@dataclass(frozen=True)
class SubstrateConfig:
    """Optical constants for the Si / native SiO2 substrate beneath the growing film."""

    oxide_thickness_a: float
    oxide_roughness_a: float
    oxide_sld_m_inv2: float
    silicon_roughness_a: float
    silicon_sld_m_inv2: float


# Substrate parameters used for synthetic training data and the refnx co-refinement
SYNTHETIC_SUBSTRATE = SubstrateConfig(
    oxide_thickness_a=10.0,
    oxide_roughness_a=2.5,
    oxide_sld_m_inv2=1.900e15,
    silicon_roughness_a=1.0,
    silicon_sld_m_inv2=2.000e15,
)

# Calibrated substrate parameters for the ESRF ID10B DIP / SiO2 / Si (403 K) experiment
DIP_403K_SUBSTRATE = SubstrateConfig(
    oxide_thickness_a=10.86,
    oxide_roughness_a=5.612,
    oxide_sld_m_inv2=1.903e15,
    silicon_roughness_a=0.1,
    silicon_sld_m_inv2=1.977e15,
)
