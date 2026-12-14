"""Publication-quality matplotlib plotting helpers for ``R(q, t)`` maps and growth kinetics."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from xrr_cnn.constants import MAX_EXPOSURE_ANGSTROM, PARAMETER_DISPLAY_LABELS, PARAMETER_NAMES
from xrr_cnn.growth_model import GrowthTrajectory
from xrr_cnn.preprocessing import ExperimentalDIPDataset


def plot_rqt_comparison(
    rqt_predicted_norm: NDArray[np.floating],
    rqt_experimental_norm: NDArray[np.floating],
    q_range: tuple[float, float] = (0.01, 0.14),
    max_exposure_a: float = MAX_EXPOSURE_ANGSTROM,
    pred_title: str = "CNN Reconstructed R(q, t)",
    exp_title: str = "Experimental R(q, t) — DIP 403 K",
    vmin: float | None = None,
    vmax: float | None = None,
) -> Figure:
    """Plot side-by-side 2D space-time XRR maps ``R(q, t)``."""
    pred_2d = np.squeeze(np.asarray(rqt_predicted_norm, dtype=np.float64))
    exp_2d = np.squeeze(np.asarray(rqt_experimental_norm, dtype=np.float64))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=120, sharey=True)
    extent = [q_range[0], q_range[1], max_exposure_a, 0.0]

    im0 = axes[0].imshow(pred_2d, extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title(pred_title)
    axes[0].set_xlabel("q [Å⁻¹]")
    axes[0].set_ylabel("Nominal exposure [Å]")
    fig.colorbar(im0, ax=axes[0], label="Normalized log R")

    im1 = axes[1].imshow(exp_2d, extent=extent, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title(exp_title)
    axes[1].set_xlabel("q [Å⁻¹]")
    fig.colorbar(im1, ax=axes[1], label="Normalized log R")

    plt.tight_layout()
    return fig


def plot_growth_scenario(
    trajectory: GrowthTrajectory,
    film_sld_1e6_inv_a2: float,
    dataset: ExperimentalDIPDataset | None = None,
    label: str = "2D CNN + Growth Model",
) -> Figure:
    """Plot critical coverages ``Theta_{n,cr}``, thickness ``d(t)``, and roughness ``sigma(t)``."""
    exposure = (
        dataset.exposure_angstrom
        if dataset is not None
        else np.linspace(0.0, MAX_EXPOSURE_ANGSTROM, len(trajectory.times))
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=120)

    axes[0].plot(trajectory.monolayer_indices, trajectory.thetacrit, "o-", markersize=3.5, lw=1.4)
    axes[0].set_title("Critical Coverages θₙ,cr")
    axes[0].set_xlabel("Monolayer index n")
    axes[0].set_ylabel("θₙ,cr")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(exposure, trajectory.thickness_angstrom, lw=2.0, label=label)
    if dataset is not None:
        axes[1].plot(
            dataset.ref_exposure_angstrom,
            dataset.ref_thickness_angstrom,
            "ks",
            markersize=4,
            alpha=0.8,
            label="Manual Parratt32 fit",
        )
    axes[1].set_title(f"Film Thickness (SLD = {film_sld_1e6_inv_a2:.2f} × 10⁻⁶ Å⁻²)")
    axes[1].set_xlabel("Exposure [Å]")
    axes[1].set_ylabel("Thickness d(t) [Å]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    axes[2].plot(exposure, trajectory.roughness_angstrom, lw=2.0, color="#d62728", label=label)
    if dataset is not None:
        axes[2].plot(
            dataset.ref_exposure_angstrom,
            dataset.ref_roughness_angstrom,
            "ks",
            markersize=4,
            alpha=0.8,
            label="Manual Parratt32 fit",
        )
    axes[2].set_title("RMS Roughness (Layer-by-Layer Oscillations)")
    axes[2].set_xlabel("Exposure [Å]")
    axes[2].set_ylabel("Roughness σ(t) [Å]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    return fig


def plot_training_history(history_dict: dict[str, Sequence[float]]) -> Figure:
    """Plot training and validation MSE loss and MAE curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=120)

    axes[0].plot(history_dict["loss"], label="Train")
    if "val_loss" in history_dict:
        axes[0].plot(history_dict["val_loss"], label="Validation")
    axes[0].set_yscale("log")
    axes[0].set_title("MSE Loss (log scale)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    mae_key = "mean_absolute_error"
    if mae_key in history_dict:
        axes[1].plot(history_dict[mae_key], label="Train")
        if f"val_{mae_key}" in history_dict:
            axes[1].plot(history_dict[f"val_{mae_key}"], label="Validation")
        axes[1].set_title("Mean Absolute Error")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Normalized MAE")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

    plt.tight_layout()
    return fig


def plot_parameter_parity_grid(
    y_true: NDArray[np.floating],
    y_pred: NDArray[np.floating],
) -> Figure:
    """Plot 2x5 ground-truth vs. CNN-predicted parity scatter plots for all 10 parameters."""
    gt = np.asarray(y_true, dtype=np.float64)
    pr = np.asarray(y_pred, dtype=np.float64)

    fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.6), dpi=120)
    for idx, (ax, name) in enumerate(zip(axes.flat, PARAMETER_NAMES, strict=True)):
        lo = float(min(np.min(gt[:, idx]), np.min(pr[:, idx])))
        hi = float(max(np.max(gt[:, idx]), np.max(pr[:, idx])))
        ax.plot(gt[:, idx], pr[:, idx], "o", markersize=4, alpha=0.55)
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
        ax.set_title(PARAMETER_DISPLAY_LABELS[name], fontsize=9.5)
        ax.set_xlabel("Ground truth", fontsize=8.5)
        ax.set_ylabel("Predicted", fontsize=8.5)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    return fig


def plot_3d_reflectivity_surface(
    thickness_angstrom: NDArray[np.floating],
    q_inv_a: NDArray[np.floating],
    rqt_norm: NDArray[np.floating],
) -> Figure:
    """Render a 3D surface of normalized log-reflectivity across film thickness and ``q``."""
    d_mesh, q_mesh = np.meshgrid(thickness_angstrom, q_inv_a)
    fig = plt.figure(figsize=(8.5, 6.0), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(d_mesh, q_mesh, np.asarray(rqt_norm, dtype=np.float64), cmap="YlGnBu_r", vmin=0, vmax=1)
    ax.set_xlabel("Thickness [Å]")
    ax.set_ylabel("q [Å⁻¹]")
    ax.set_zlabel("Normalized log R")
    ax.set_title("Simulated Real-Time XRR Surface R(q, d)")
    return fig
