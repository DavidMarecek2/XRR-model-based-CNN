#!/usr/bin/env python3
"""Plot the reflectivity surface R(q, d) of a single growing layer (thickness sweep)."""

import sys
from pathlib import Path

# Make `src/xrr_cnn` importable from a source checkout without `pip install -e .`
_SRC = next((p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "xrr_cnn").is_dir()), None)
if _SRC is not None and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib.pyplot as plt  # noqa: E402

from xrr_cnn.plotting import plot_3d_reflectivity_surface  # noqa: E402
from xrr_cnn.preprocessing import normalize_reflectivity_log  # noqa: E402
from xrr_cnn.reflectivity import simulate_thickness_sweep  # noqa: E402

__all__ = ["main", "simulate_thickness_sweep"]


def main() -> None:
    thickness_angstrom, q_inv_a, reflectivity = simulate_thickness_sweep()
    plot_3d_reflectivity_surface(thickness_angstrom, q_inv_a, normalize_reflectivity_log(reflectivity))
    plt.show()


if __name__ == "__main__":
    main()
