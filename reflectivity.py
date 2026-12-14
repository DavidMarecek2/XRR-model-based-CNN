"""Legacy entry point of the original scripts; implemented in :mod:`xrr_cnn.reflectivity`."""

import sys
from pathlib import Path

# Make `src/xrr_cnn` importable from a source checkout without `pip install -e .`
_SRC = next((p / "src" for p in Path(__file__).resolve().parents if (p / "src" / "xrr_cnn").is_dir()), None)
if _SRC is not None and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from xrr_cnn.reflectivity import multilayer_reflectivity  # noqa: E402

__all__ = ["multilayer_reflectivity"]
