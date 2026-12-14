"""Vectorized Abelès optical transfer-matrix XRR simulation for thin-film growth."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from xrr_cnn.constants import (
    DIP_403K_SUBSTRATE,
    N_Q_POINTS,
    Q_MAX_INV_A,
    Q_MIN_INV_A,
    SubstrateConfig,
)


def _get_k_z(k_z0: NDArray[np.float64], scattering_length_density: float) -> NDArray[np.float64]:
    return np.sqrt(np.clip(k_z0**2 - 4.0 * np.pi * scattering_length_density, 0.0, None))


def _safe_div(
    numerator: NDArray[np.float64],
    denominator: NDArray[np.float64],
) -> NDArray[np.complex128]:
    result = np.empty(numerator.shape, dtype=np.complex128)
    equal_mask = numerator == denominator
    zero_den = (~equal_mask) & (denominator == 0.0)
    regular = (~equal_mask) & (~zero_den)

    result[equal_mask] = 1.0 + 0.0j
    result[zero_den] = numerator[zero_den] / 1e-20
    result[regular] = numerator[regular] / denominator[regular]
    return result


def _make_reflection_matrix(
    k_z_prev: NDArray[np.float64],
    k_z_next: NDArray[np.float64],
    interface_roughness: float,
) -> NDArray[np.complex128]:
    two_kz_prev = 2.0 * k_z_prev
    sigma2_half = 0.5 * (interface_roughness**2)

    p = _safe_div(np.abs(k_z_prev + k_z_next), two_kz_prev) * np.exp(
        -((k_z_prev - k_z_next) ** 2) * sigma2_half
    )
    m = _safe_div(np.abs(k_z_prev - k_z_next), two_kz_prev) * np.exp(
        -((k_z_prev + k_z_next) ** 2) * sigma2_half
    )
    return np.array([[p, m], [m, p]], dtype=np.complex128)


def _make_translation_matrix(
    k_z: NDArray[np.float64],
    thickness: float,
) -> NDArray[np.complex128]:
    zeros = np.zeros_like(k_z, dtype=np.complex128)
    phase = k_z * thickness
    return np.array([[np.exp(-1j * phase), zeros], [zeros, np.exp(1j * phase)]], dtype=np.complex128)


def _matmul_2x2_q(
    mat_a: NDArray[np.complex128],
    mat_b: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    """Multiply two ``(2, 2, N_q)`` stacks of 2x2 transfer matrices across all q points at once."""
    return np.einsum("ikq,kjq->ijq", mat_a, mat_b)


def multilayer_reflectivity(
    q: Sequence[float] | NDArray[np.floating],
    thickness_layer: Sequence[float] | NDArray[np.floating],
    roughness_interface: Sequence[float] | NDArray[np.floating],
    sld_layer: Sequence[float] | NDArray[np.floating],
    plot: bool = False,
) -> NDArray[np.float64]:
    """Compute specular X-ray reflectivity ``R(q)`` via the Abelès optical transfer matrix.

    Parameters
    ----------
    q:
        Wavevector transfer in ``m^-1`` (i.e. ``q_inv_angstrom * 1e10``).
    thickness_layer:
        Layer thicknesses from top film to substrate in ``m`` (substrate thickness = 0).
    roughness_interface:
        Névot–Croce RMS interfacial roughnesses from ambient/film to oxide/substrate in ``m``.
    sld_layer:
        Real scattering length densities in ``m^-2``.
    plot:
        Optional flag (default ``False``) for interactive single-curve inspection.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    thicknesses = np.asarray(thickness_layer, dtype=np.float64)
    roughnesses = np.asarray(roughness_interface, dtype=np.float64)
    slds = np.asarray(sld_layer, dtype=np.float64)

    if len(thicknesses) != len(slds):
        raise ValueError("number of thicknesses must be equal to number of SLDs")
    if len(roughnesses) != len(slds):
        raise ValueError("number of roughnesses must be equal to number of SLDs")

    k_z0 = q_arr / 2.0
    sld_air = 0.0

    transfer_m: NDArray[np.complex128] | None = None
    for interface in range(len(roughnesses)):
        if interface == 0:
            thickness_prev = 1.0
            k_z_prev = _get_k_z(k_z0, sld_air)
        else:
            thickness_prev = float(thicknesses[interface - 1])
            k_z_prev = _get_k_z(k_z0, float(slds[interface - 1]))

        k_z_next = _get_k_z(k_z0, float(slds[interface]))
        refl_mat = _make_reflection_matrix(k_z_prev, k_z_next, float(roughnesses[interface]))

        if transfer_m is None:
            transfer_m = refl_mat
        else:
            trans_mat = _make_translation_matrix(k_z_prev, thickness_prev)
            transfer_m = _matmul_2x2_q(_matmul_2x2_q(transfer_m, trans_mat), refl_mat)

    assert transfer_m is not None
    r_amp = transfer_m[0, 1, :] / transfer_m[1, 1, :]
    reflectivity = np.abs(r_amp) ** 2

    if plot:
        plt.plot(reflectivity)
    return reflectivity


def apply_shot_noise(
    reflectivity_curve: NDArray[np.float64],
    noise_factor: float = 0.0,
) -> NDArray[np.float64]:
    """Apply clipped Gaussian shot-noise approximation and enforce ``1e-8`` floor."""
    if noise_factor <= 0.0:
        return np.clip(reflectivity_curve, 1e-8, None)
    noisy = np.random.normal(reflectivity_curve, noise_factor * np.sqrt(reflectivity_curve))
    return np.clip(noisy, 1e-8, None)


def gauss(x: NDArray[np.float64], sigma: float = 1.0, mu: float = 0.0) -> NDArray[np.float64]:
    """Evaluate Gaussian instrumental resolution kernel."""
    return (1.0 / (2.0 * np.pi * sigma**2)) * np.exp(-((x - mu) ** 2) / (2.0 * sigma**2))


def apply_slit_convolution(
    q: NDArray[np.float64],
    reflectivity: NDArray[np.float64],
    sigma: float = 0.001,
) -> NDArray[np.float64]:
    """Convolve reflectivity curve ``R(q)`` with a Gaussian angular resolution function."""
    conv_reflectivity = np.zeros_like(reflectivity, dtype=np.float64)
    for idx, q_pos in enumerate(q):
        kernel = gauss(q, sigma=sigma, mu=float(q_pos))
        conv_reflectivity[idx] = float(np.sum((kernel / np.sum(kernel)) * reflectivity))
    return conv_reflectivity


def make_reflectivity_curves(
    q_values: NDArray[np.float64],
    thicknesses: NDArray[np.float64],
    roughnesses: NDArray[np.float64],
    slds: NDArray[np.float64],
    number_of_curves: int | None = None,
    noise_factor: float = 0.0,
) -> NDArray[np.float64]:
    """Simulate a ``(N_q, N_curves)`` matrix of XRR curves from per-step layer stacks."""
    n_curves = len(thicknesses) if number_of_curves is None else number_of_curves
    curves = np.zeros((len(q_values), n_curves), dtype=np.float64)
    for idx in range(n_curves):
        refl = multilayer_reflectivity(
            q_values,
            thicknesses[idx, :],
            roughnesses[idx, :],
            slds[idx, :],
        )
        curves[:, idx] = apply_shot_noise(refl, noise_factor=noise_factor)
    return curves


def simulate_rqt_map(
    thickness_angstrom: Sequence[float] | NDArray[np.floating],
    roughness_angstrom: Sequence[float] | NDArray[np.floating],
    film_sld_m_inv2: float,
    q_inv_a: NDArray[np.float64] | None = None,
    substrate: SubstrateConfig = DIP_403K_SUBSTRATE,
) -> NDArray[np.float64]:
    """Simulate a full ``(N_time, N_q)`` time-dependent XRR map ``R(q, t)``."""
    if q_inv_a is None:
        q_grid_m_inv = np.linspace(Q_MIN_INV_A, Q_MAX_INV_A, N_Q_POINTS, dtype=np.float64) * 1e10
    else:
        q_grid_m_inv = np.asarray(q_inv_a, dtype=np.float64) * 1e10

    d_arr = np.asarray(thickness_angstrom, dtype=np.float64)
    sigma_arr = np.asarray(roughness_angstrom, dtype=np.float64)
    if d_arr.shape != sigma_arr.shape:
        raise ValueError("thickness_angstrom and roughness_angstrom must have matching shapes.")

    n_steps = len(d_arr)
    thicknesses = np.column_stack(
        [
            d_arr * 1e-10,
            np.full(n_steps, substrate.oxide_thickness_a * 1e-10),
            np.zeros(n_steps),
        ]
    )
    roughnesses = np.column_stack(
        [
            sigma_arr * 1e-10,
            np.full(n_steps, substrate.oxide_roughness_a * 1e-10),
            np.full(n_steps, substrate.silicon_roughness_a * 1e-10),
        ]
    )
    slds = np.column_stack(
        [
            np.full(n_steps, float(film_sld_m_inv2)),
            np.full(n_steps, substrate.oxide_sld_m_inv2),
            np.full(n_steps, substrate.silicon_sld_m_inv2),
        ]
    )
    curves_qt = make_reflectivity_curves(q_grid_m_inv, thicknesses, roughnesses, slds, n_steps)
    return curves_qt.T  # shape: (N_time, N_q)
