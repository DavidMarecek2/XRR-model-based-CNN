"""Locations of the published datasets and CNN checkpoints inside the repository."""

from __future__ import annotations

from pathlib import Path

# Valid for source checkouts and editable installs (``pip install -e .``), where the data lives
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

EXPERIMENTAL_DATA_DIR: Path = REPO_ROOT / "ExperimentalData"
TRAINING_DATA_DIR: Path = REPO_ROOT / "Training data"
CONV_MODELS_DIR: Path = REPO_ROOT / "conv_models"

# Demonstration subset: 50 linear R(q, t) maps and their normalized growth labels
DEMO_RQT_LINEAR_PATH: Path = REPO_ROOT / "data_Norm.npy"
DEMO_LABELS_NORM_PATH: Path = REPO_ROOT / "Label_Norm.npy"

# Pre-trained checkpoints used in paper Steps 6-8
BASELINE_CNN_PATH: Path = CONV_MODELS_DIR / "20211021_exp_adagrad"
SPARSE_CNN_PATH: Path = CONV_MODELS_DIR / "20211109_drop_adam2.h5"
NOISE_CNN_PATH: Path = CONV_MODELS_DIR / "20220123_Noise_adagrad10"
