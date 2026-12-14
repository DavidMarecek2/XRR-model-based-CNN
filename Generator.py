#!/usr/bin/env python3
"""Generate and visualize a 3D reflectivity surface ``R(q, d)`` across film thicknesses."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

_SRC_DIR = Path(__file__).resolve().parent / "src"
if not _SRC_DIR.exists():
    _SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from xrr_cnn.plotting import plot_3d_reflectivity_surface  # noqa: E402
from xrr_cnn.preprocessing import normalize_reflectivity_log  # noqa: E402
from xrr_cnn.reflectivity import make_reflectivity_curves  # noqa: E402


def simulate_thickness_sweep(
    n_thickness_steps: int = 127,
    n_q_points: int = 1024,
    q_min_inv_a: float = 0.01,
    q_max_inv_a: float = 0.14,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Simulate normalized log-reflectivity ``R(q, d)`` for a growing single layer on Si."""
    q_inv_a = np.linspace(q_min_inv_a, q_max_inv_a, n_q_points, dtype=np.float64)
    q_m_inv = q_inv_a * 1e10
    thicknesses_angstrom = np.arange(1, n_thickness_steps + 1, dtype=np.float64) + 10.0

    thickness_stack = np.column_stack(
        [
            thicknesses_angstrom * 1e-10,
            np.zeros(n_thickness_steps),
            np.zeros(n_thickness_steps),
        ]
    )
    roughness_stack = np.column_stack(
        [
            np.full(n_thickness_steps, 1e-10),
            np.zeros(n_thickness_steps),
            np.zeros(n_thickness_steps),
        ]
    )
    sld_stack = np.column_stack(
        [
            np.full(n_thickness_steps, 20e14),
            np.zeros(n_thickness_steps),
            np.zeros(n_thickness_steps),
        ]
    )

    refl_qd = make_reflectivity_curves(
        q_m_inv,
        thickness_stack,
        roughness_stack,
        sld_stack,
        n_thickness_steps,
    )
    refl_norm = normalize_reflectivity_log(refl_qd, log_span=20.0)
    return thicknesses_angstrom, q_inv_a, refl_norm


def main() -> None:
    thicknesses_a, q_inv_a, refl_norm = simulate_thickness_sweep()
    plot_3d_reflectivity_surface(thicknesses_a, q_inv_a, refl_norm)
    plt.show()


if __name__ == "__main__":
    main()
