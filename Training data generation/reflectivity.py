"""Backward-compatible optical transfer-matrix reflectivity module."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if not _SRC_DIR.exists():
    _SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from xrr_cnn.reflectivity import (  # noqa: E402
    _get_k_z,
    _make_reflection_matrix,
    _make_translation_matrix,
    _safe_div,
    multilayer_reflectivity,
)

__all__ = [
    "_get_k_z",
    "_make_reflection_matrix",
    "_make_translation_matrix",
    "_safe_div",
    "multilayer_reflectivity",
]
