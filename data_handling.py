"""Legacy entry point of the original scripts.

Implemented in :mod:`xrr_cnn.reflectivity` (curve simulation) and :mod:`xrr_cnn.config` (labels).
"""

import sys
from pathlib import Path

# Make `src/xrr_cnn` importable from a source checkout without `pip install -e .`
_SRC = next((p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "xrr_cnn").is_dir()), None)
if _SRC is not None and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from xrr_cnn.config import (  # noqa: E402
    insert_oxide_thickness,
    normalize_labels,
    remove_constant_labels,
    remove_oxide_thickness,
    restore_labels,
)
from xrr_cnn.reflectivity import (  # noqa: E402
    apply_shot_noise,
    apply_slit_convolution,
    gauss,
    make_reflectivity_curves,
)

__all__ = [
    "apply_shot_noise",
    "apply_slit_convolution",
    "gauss",
    "insert_oxide_thickness",
    "make_reflectivity_curves",
    "normalize_labels",
    "remove_constant_labels",
    "remove_oxide_thickness",
    "restore_labels",
]
