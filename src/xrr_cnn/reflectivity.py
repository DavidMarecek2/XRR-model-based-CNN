"""Specular X-ray reflectivity of layered films via the Abelès optical transfer-matrix method.

Adapted from the Refl1D formalism (Kienzle et al.). Unless a name says otherwise, lengths are in
metres, wavevector transfer ``q`` in ``m^-1`` and scattering length densities in ``m^-2``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from xrr_cnn._typing import SeedLike
from xrr_cnn.constants import (
    DIP_403K_SUBSTRATE,
    N_Q_POINTS,
    Q_MAX_INV_A,
    Q_MIN_INV_A,
    SubstrateConfig,
)

ANGSTROM = 1e-10
INV_ANGSTROM = 1e10
# Smallest reflectivity kept, so that log-normalization stays finite
REFLECTIVITY_FLOOR = 1e-8


def default_q_grid() -> NDArray[np.float64]:
    """The 109 equidistant ``q`` points (Å⁻¹) between 0.01 and 0.14 used throughout the paper."""
    return np.linspace(Q_MIN_INV_A, Q_MAX_INV_A, N_Q_POINTS, dtype=np.float64)


def _get_k_z(k_z0: NDArray[np.float64], scattering_length_density: float) -> NDArray[np.float64]:
    return np.sqrt(np.clip(k_z0**2 - 4.0 * np.pi * scattering_length_density, 0.0, None))


def _safe_div(numerator: NDArray[np.float64], denominator: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Element-wise division that maps ``x / x -> 1`` and guards against division by zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        quotient = numerator / np.where(denominator == 0.0, 1e-20, denominator)
    return np.where(numerator == denominator, 1.0, quotient).astype(np.complex128)


def _make_reflection_matrix(
    k_z_prev: NDArray[np.float64],
    k_z_next: NDArray[np.float64],
    roughness: float,
) -> NDArray[np.complex128]:
    """Interface matrix with Névot–Croce roughness damping, shape ``(2, 2, N_q)``."""
    half_sigma_sq = 0.5 * roughness**2
    k_sum = k_z_prev + k_z_next
    k_diff = k_z_prev - k_z_next
    p = _safe_div(np.abs(k_sum), 2.0 * k_z_prev) * np.exp(-(k_diff**2) * half_sigma_sq)
    m = _safe_div(np.abs(k_diff), 2.0 * k_z_prev) * np.exp(-(k_sum**2) * half_sigma_sq)
    return np.array([[p, m], [m, p]], dtype=np.complex128)


def _make_translation_matrix(k_z: NDArray[np.float64], thickness: float) -> NDArray[np.complex128]:
    """Phase propagation through a layer of ``thickness``, shape ``(2, 2, N_q)``."""
    zeros = np.zeros_like(k_z, dtype=np.complex128)
    return np.array(
        [[np.exp(-1j * k_z * thickness), zeros], [zeros, np.exp(1j * k_z * thickness)]],
        dtype=np.complex128,
    )


def _matmul_q(left: NDArray[np.complex128], right: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Multiply two stacks of 2x2 matrices for all ``q`` points at once."""
    return np.einsum("ikq,kjq->ijq", left, right)


def multilayer_reflectivity(
    q: ArrayLike,
    thickness_layer: ArrayLike,
    roughness_interface: ArrayLike,
    sld_layer: ArrayLike,
) -> NDArray[np.float64]:
    """Reflectivity ``R(q)`` of a layer stack below vacuum.

    Layers are ordered from the top film down to the substrate (whose thickness is ignored);
    ``roughness_interface[i]`` is the RMS roughness of the top interface of layer ``i``.
    """
    q_arr = np.asarray(q, dtype=np.float64)
    thicknesses = np.asarray(thickness_layer, dtype=np.float64)
    roughnesses = np.asarray(roughness_interface, dtype=np.float64)
    slds = np.asarray(sld_layer, dtype=np.float64)
    if not len(thicknesses) == len(roughnesses) == len(slds):
        raise ValueError("thickness_layer, roughness_interface and sld_layer must have equal lengths.")
    if len(slds) == 0:
        raise ValueError("At least one layer is required.")

    k_z0 = q_arr / 2.0
    # k_z[0] belongs to the vacuum above the film, k_z[i + 1] to layer i
    k_z = [_get_k_z(k_z0, 0.0), *(_get_k_z(k_z0, float(sld)) for sld in slds)]

    transfer = _make_reflection_matrix(k_z[0], k_z[1], float(roughnesses[0]))
    for layer in range(1, len(slds)):
        propagate = _make_translation_matrix(k_z[layer], float(thicknesses[layer - 1]))
        interface = _make_reflection_matrix(k_z[layer], k_z[layer + 1], float(roughnesses[layer]))
        transfer = _matmul_q(_matmul_q(transfer, propagate), interface)

    return np.abs(transfer[0, 1] / transfer[1, 1]) ** 2


def apply_shot_noise(
    reflectivity_curve: ArrayLike,
    noise_factor: float = 0.0,
    seed: SeedLike = None,
) -> NDArray[np.float64]:
    """Add Gaussian counting noise with ``std = noise_factor * sqrt(R)`` and clip to the floor."""
    curve = np.asarray(reflectivity_curve, dtype=np.float64)
    if noise_factor > 0.0:
        curve = np.random.default_rng(seed).normal(curve, noise_factor * np.sqrt(curve))
    return np.clip(curve, REFLECTIVITY_FLOOR, None)


def gauss(x: ArrayLike, sigma: float = 1.0, mu: ArrayLike = 0.0) -> NDArray[np.float64]:
    """Gaussian resolution kernel."""
    offset = np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)
    return np.exp(-(offset**2) / (2.0 * sigma**2)) / (2.0 * np.pi * sigma**2)


def apply_slit_convolution(
    q: ArrayLike,
    reflectivity: ArrayLike,
    sigma: float = 0.001,
) -> NDArray[np.float64]:
    """Convolve ``R(q)`` with a normalized Gaussian instrumental resolution of width ``sigma``."""
    q_arr = np.asarray(q, dtype=np.float64)
    kernel = gauss(q_arr[None, :], sigma=sigma, mu=q_arr[:, None])
    kernel /= kernel.sum(axis=1, keepdims=True)
    return kernel @ np.asarray(reflectivity, dtype=np.float64)


def make_reflectivity_curves(
    q_values: ArrayLike,
    thicknesses: ArrayLike,
    roughnesses: ArrayLike,
    slds: ArrayLike,
    number_of_curves: int | None = None,
    noise_factor: float = 0.0,
    seed: SeedLike = None,
) -> NDArray[np.float64]:
    """Simulate one curve per row of the layer arrays; returns shape ``(N_q, N_curves)``."""
    thickness_rows = np.atleast_2d(np.asarray(thicknesses, dtype=np.float64))
    roughness_rows = np.atleast_2d(np.asarray(roughnesses, dtype=np.float64))
    sld_rows = np.atleast_2d(np.asarray(slds, dtype=np.float64))
    n_curves = len(thickness_rows) if number_of_curves is None else number_of_curves

    rng = np.random.default_rng(seed)
    curves = [
        apply_shot_noise(
            multilayer_reflectivity(q_values, thickness_rows[idx], roughness_rows[idx], sld_rows[idx]),
            noise_factor=noise_factor,
            seed=rng,
        )
        for idx in range(n_curves)
    ]
    return np.column_stack(curves)


def simulate_rqt_map(
    thickness_angstrom: ArrayLike,
    roughness_angstrom: ArrayLike,
    film_sld_m_inv2: float,
    q_inv_a: ArrayLike | None = None,
    substrate: SubstrateConfig = DIP_403K_SUBSTRATE,
) -> NDArray[np.float64]:
    """Simulate ``R(q, t)`` of a film on Si/SiO2 for each ``(d, sigma)`` step; shape ``(N_t, N_q)``."""
    q_grid = default_q_grid() if q_inv_a is None else np.asarray(q_inv_a, dtype=np.float64)
    q_m_inv = q_grid * INV_ANGSTROM
    film_thickness = np.asarray(thickness_angstrom, dtype=np.float64)
    film_roughness = np.asarray(roughness_angstrom, dtype=np.float64)
    if film_thickness.shape != film_roughness.shape:
        raise ValueError("thickness_angstrom and roughness_angstrom must have matching shapes.")

    oxide_thickness = substrate.oxide_thickness_a * ANGSTROM
    interface_roughness = (substrate.oxide_roughness_a * ANGSTROM, substrate.silicon_roughness_a * ANGSTROM)
    slds = (film_sld_m_inv2, substrate.oxide_sld_m_inv2, substrate.silicon_sld_m_inv2)

    curves = [
        multilayer_reflectivity(
            q_m_inv, (d * ANGSTROM, oxide_thickness, 0.0), (sigma * ANGSTROM, *interface_roughness), slds
        )
        for d, sigma in zip(film_thickness, film_roughness, strict=True)
    ]
    return np.clip(np.stack(curves), REFLECTIVITY_FLOOR, None)


def simulate_thickness_sweep(
    n_thickness_steps: int = 127,
    n_q_points: int = 1024,
    q_min_inv_a: float = Q_MIN_INV_A,
    q_max_inv_a: float = Q_MAX_INV_A,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reflectivity of a single 1 Å-rough layer (SLD 2e15 m⁻²) growing from 11 Å in 1 Å steps.

    Returns ``(thickness_angstrom, q_inv_a, reflectivity)`` with ``reflectivity`` of shape
    ``(n_q_points, n_thickness_steps)``.
    """
    q_inv_a = np.linspace(q_min_inv_a, q_max_inv_a, n_q_points, dtype=np.float64)
    thickness_angstrom = 10.0 + np.arange(1, n_thickness_steps + 1, dtype=np.float64)
    curves = [
        multilayer_reflectivity(
            q_inv_a * INV_ANGSTROM, (d * ANGSTROM, 0.0, 0.0), (ANGSTROM, 0.0, 0.0), (2e15, 0.0, 0.0)
        )
        for d in thickness_angstrom
    ]
    return thickness_angstrom, q_inv_a, np.clip(np.column_stack(curves), REFLECTIVITY_FLOOR, None)
