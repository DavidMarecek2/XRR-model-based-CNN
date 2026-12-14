"""Matplotlib figures for ``R(q, t)`` maps, growth scenarios, and training diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from xrr_cnn.constants import (
    MAX_EXPOSURE_ANGSTROM,
    N_TIME_STEPS,
    PARAMETER_DISPLAY_LABELS,
    PARAMETER_NAMES,
    Q_MAX_INV_A,
    Q_MIN_INV_A,
)
from xrr_cnn.growth_model import GrowthFit, GrowthTrajectory
from xrr_cnn.preprocessing import ExperimentalDIPDataset

_Q_LABEL = "q [Å⁻¹]"
_EXPOSURE_LABEL = "Exposure [Å]"
_REFERENCE_LABEL = "Manual Parratt32 fit"
_THICKNESS_COLOR = "#1f77b4"
_ROUGHNESS_COLOR = "#d62728"


def _style_axes(ax: Axes, title: str, xlabel: str, ylabel: str, legend: bool = False) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if legend:
        ax.legend(fontsize=8.5)


def _plot_reference(
    ax: Axes, exposure: ArrayLike, values: ArrayLike, label: str = _REFERENCE_LABEL
) -> None:
    ax.plot(exposure, values, "ks", markersize=4, alpha=0.8, label=label)


def plot_rqt_panels(
    maps: Sequence[ArrayLike],
    titles: Sequence[str],
    *,
    max_time: float = float(N_TIME_STEPS),
    time_label: str = "Scan index",
    vmin: float | None = 0.0,
    vmax: float | None = 1.0,
    colorbar_label: str | None = None,
) -> Figure:
    """Show normalized ``R(q, t)`` maps side by side, time running downwards as in the paper."""
    if len(maps) != len(titles):
        raise ValueError("maps and titles must have the same length.")

    fig, axes = plt.subplots(
        1, len(maps), figsize=(4.6 * len(maps), 3.7), dpi=120, sharey=True, squeeze=False
    )
    for idx, (ax, rqt, title) in enumerate(zip(axes[0], maps, titles, strict=True)):
        image = ax.imshow(
            np.squeeze(np.asarray(rqt)),
            extent=(Q_MIN_INV_A, Q_MAX_INV_A, max_time, 0.0),
            aspect="auto",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title)
        ax.set_xlabel(_Q_LABEL)
        if idx == 0:
            ax.set_ylabel(time_label)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label=colorbar_label)
    fig.tight_layout()
    return fig


def plot_rqt_comparison(
    predicted_norm: ArrayLike,
    experimental_norm: ArrayLike,
    *,
    predicted_title: str = "CNN reconstruction R(q, t)",
    experimental_title: str = "Experimental R(q, t) — DIP 403 K",
    vmin: float | None = 0.25,
    vmax: float | None = 1.0,
) -> Figure:
    """Reconstructed next to measured ``R(q, t)`` on the exposure axis of paper Fig. 2."""
    return plot_rqt_panels(
        [predicted_norm, experimental_norm],
        [predicted_title, experimental_title],
        max_time=MAX_EXPOSURE_ANGSTROM,
        time_label=_EXPOSURE_LABEL,
        vmin=vmin,
        vmax=vmax,
        colorbar_label="Normalized log R",
    )


def plot_growth_trajectories(
    trajectories: Sequence[GrowthTrajectory],
    times: ArrayLike,
    *,
    time_label: str = "Growth time [arb. u.]",
    max_curves: int = 8,
) -> Figure:
    """Coverages of the first trajectory plus thickness and roughness of several trajectories."""
    fig, (ax_cov, ax_d, ax_sigma) = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=120)

    first = trajectories[0]
    for layer in range(0, min(20, len(first.coverages)), 2):
        ax_cov.plot(times, first.coverages[layer], lw=1.2, label=f"ML {layer + 1}" if layer < 6 else None)
    for trajectory in trajectories[:max_curves]:
        ax_d.plot(times, trajectory.thickness_angstrom, lw=1.3, alpha=0.8)
        ax_sigma.plot(times, trajectory.roughness_angstrom, lw=1.3, alpha=0.8)

    _style_axes(ax_cov, "Monolayer coverages θₙ(t)", time_label, "Coverage θₙ", legend=True)
    _style_axes(ax_d, "Thickness d(t)", time_label, "Thickness [Å]")
    _style_axes(ax_sigma, "Roughness σ(t)", time_label, "Roughness [Å]")
    fig.tight_layout()
    return fig


def plot_growth_scenario(
    fit: GrowthFit,
    dataset: ExperimentalDIPDataset | None = None,
    *,
    label: str = "2D CNN + growth model",
) -> Figure:
    """Critical coverages, thickness and roughness of a fit, with the manual reference if given."""
    trajectory = fit.trajectory
    exposure = (
        dataset.exposure_angstrom
        if dataset is not None
        else np.linspace(0.0, MAX_EXPOSURE_ANGSTROM, len(trajectory.times))
    )
    fig, (ax_crit, ax_d, ax_sigma) = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=120)

    ax_crit.plot(trajectory.monolayer_grid, trajectory.thetacrit, "o-", markersize=3.5, lw=1.4)
    ax_d.plot(exposure, trajectory.thickness_angstrom, lw=2.0, color=_THICKNESS_COLOR, label=label)
    ax_sigma.plot(exposure, trajectory.roughness_angstrom, lw=2.0, color=_ROUGHNESS_COLOR, label=label)
    if dataset is not None:
        _plot_reference(ax_d, dataset.ref_exposure_angstrom, dataset.ref_thickness_angstrom)
        _plot_reference(ax_sigma, dataset.ref_exposure_angstrom, dataset.ref_roughness_angstrom)

    sld = fit.parameters.sld_1e6_inv_a2
    _style_axes(ax_crit, "Critical coverages θₙ,cr", "Monolayer n", "θₙ,cr")
    _style_axes(ax_d, f"Thickness (SLD = {sld:.2f} × 10⁻⁶ Å⁻²)", _EXPOSURE_LABEL, "d(t) [Å]", legend=True)
    _style_axes(ax_sigma, "RMS roughness", _EXPOSURE_LABEL, "σ(t) [Å]", legend=True)
    fig.tight_layout()
    return fig


def plot_growth_ensemble(
    fits: Sequence[GrowthFit],
    dataset: ExperimentalDIPDataset,
    *,
    label: str,
    title_suffix: str = "",
    colors: tuple[str, str] = (_THICKNESS_COLOR, _ROUGHNESS_COLOR),
    reference_label: str = _REFERENCE_LABEL,
) -> Figure:
    """Thickness and roughness of many fits (e.g. random masks or noise realizations) vs. reference."""
    curves_and_reference = {
        "Thickness d(t)": ([f.trajectory.thickness_angstrom for f in fits], dataset.ref_thickness_angstrom),
        "Roughness σ(t)": ([f.trajectory.roughness_angstrom for f in fits], dataset.ref_roughness_angstrom),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=120)
    for ax, color, (quantity, (curves, reference)) in zip(
        axes, colors, curves_and_reference.items(), strict=True
    ):
        lines = ax.plot(dataset.exposure_angstrom, np.column_stack(curves), color=color, alpha=0.35, lw=1.3)
        lines[0].set_label(label)
        _plot_reference(ax, dataset.ref_exposure_angstrom, reference, reference_label)
        title = f"{quantity} {title_suffix}".strip()
        _style_axes(ax, title, _EXPOSURE_LABEL, f"{quantity} [Å]", legend=True)
    fig.tight_layout()
    return fig


def plot_training_history(history: Mapping[str, Sequence[float]]) -> Figure:
    """Training/validation MSE (log scale) and MAE per epoch."""
    fig, (ax_loss, ax_mae) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=120)
    for ax, metric, title in (
        (ax_loss, "loss", "MSE loss"),
        (ax_mae, "mean_absolute_error", "Mean absolute error"),
    ):
        ax.plot(history[metric], label="Train")
        if f"val_{metric}" in history:
            ax.plot(history[f"val_{metric}"], label="Validation")
        _style_axes(ax, title, "Epoch", "Normalized units", legend=True)
    ax_loss.set_yscale("log")
    fig.tight_layout()
    return fig


def plot_parameter_parity_grid(y_true: ArrayLike, y_pred: ArrayLike) -> Figure:
    """Ground truth vs. prediction for each of the 10 normalized growth parameters."""
    truth = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(y_pred, dtype=np.float64)

    fig, axes = plt.subplots(2, 5, figsize=(14.0, 5.6), dpi=120)
    for idx, (ax, name) in enumerate(zip(axes.flat, PARAMETER_NAMES, strict=True)):
        lower = float(min(truth[:, idx].min(), predicted[:, idx].min()))
        upper = float(max(truth[:, idx].max(), predicted[:, idx].max()))
        ax.plot(truth[:, idx], predicted[:, idx], "o", markersize=4, alpha=0.55)
        ax.plot([lower, upper], [lower, upper], "r--", lw=1.2)
        _style_axes(ax, PARAMETER_DISPLAY_LABELS[name], "Ground truth", "Predicted")
    fig.tight_layout()
    return fig


def plot_3d_reflectivity_surface(
    thickness_angstrom: ArrayLike,
    q_inv_a: ArrayLike,
    rqt_norm: ArrayLike,
) -> Figure:
    """3D surface of normalized log reflectivity over film thickness and ``q``."""
    thickness_mesh, q_mesh = np.meshgrid(thickness_angstrom, q_inv_a)
    fig = plt.figure(figsize=(8.5, 6.0), dpi=120)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(thickness_mesh, q_mesh, np.asarray(rqt_norm), cmap="YlGnBu_r", vmin=0, vmax=1)
    ax.set_xlabel("Thickness [Å]")
    ax.set_ylabel(_Q_LABEL)
    ax.set_zlabel("Normalized log R")
    ax.set_title("Simulated XRR surface R(q, d)")
    return fig
