"""Unit tests for kinetic growth ODEs, transfer-matrix reflectivity, and data preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import reflectivity as compat_refl
from Generator import simulate_thickness_sweep
from xrr_cnn.growth_model import (
    compute_critical_coverages,
    feeding_zone_xi,
    sample_random_growth_parameters,
    simulate_growth_from_parameters,
)
from xrr_cnn.preprocessing import (
    apply_poisson_noise,
    apply_sparse_dropout,
    denormalize_growth_labels,
    denormalize_reflectivity_log,
    normalize_growth_labels,
    normalize_reflectivity_log,
)
from xrr_cnn.reflectivity import multilayer_reflectivity, simulate_rqt_map

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_feeding_zone_xi_boundary_and_monotonicity() -> None:
    theta = np.array([0.0, 0.2, 0.5, 0.8, 1.0])
    xi = feeding_zone_xi(theta, 0.3)

    assert xi[0] == 0.0
    assert xi[1] == 0.0
    assert 0.0 < xi[2] < xi[3] < 1.0
    assert xi[4] == 1.0


def test_trofimov_ode_monotonic_thickness_and_layer_oscillations() -> None:
    traj = simulate_growth_from_parameters(
        g1=0.95,
        g2=0.85,
        g3=0.90,
        g4=1.05,
        a=0.55,
        b=0.25,
        c=0.35,
        d=-5.5,
        g=0.05,
    )
    assert traj.coverages.shape == (35, 80)
    assert np.isclose(traj.thickness_angstrom[0], 0.0)
    assert np.all(np.diff(traj.thickness_angstrom) >= -1e-9)
    assert traj.thickness_angstrom[-1] > 200.0
    assert np.all(np.isfinite(traj.roughness_angstrom))

    sampled = sample_random_growth_parameters(8, seed=7)
    assert sampled.shape == (8, 10)
    crit = compute_critical_coverages(0.4, 0.3, 0.2, -4.0, 0.02)
    assert crit.shape == (35,)
    assert np.all((crit >= 0.0) & (crit < 1.0))


def test_transfer_matrix_reflectivity_total_reflection_and_compatibility() -> None:
    q_m_inv = np.linspace(0.005, 0.14, 109) * 1e10
    thicknesses = [200e-10, 10e-10, 0.0]
    roughnesses = [5e-10, 2.5e-10, 1e-10]
    slds = [12e14, 19e14, 20e14]

    refl = multilayer_reflectivity(q_m_inv, thicknesses, roughnesses, slds)
    refl_compat = compat_refl.multilayer_reflectivity(q_m_inv, thicknesses, roughnesses, slds)
    np.testing.assert_allclose(refl, refl_compat, rtol=1e-13)

    # Below Si critical edge (q_c ~ 0.0317 A^-1), total external reflection yields R = 1.
    assert np.allclose(refl[:3], 1.0, atol=1e-6)
    assert refl[-1] < 1e-4

    rqt = simulate_rqt_map(np.linspace(0.0, 250.0, 10), np.linspace(2.0, 15.0, 10), 11e14)
    assert rqt.shape == (10, 109)

    d_a, q_a, surf = simulate_thickness_sweep(n_thickness_steps=12, n_q_points=64)
    assert surf.shape == (64, 12)
    assert d_a.shape == (12,)
    assert q_a.shape == (64,)


def test_label_normalization_matches_published_artifacts() -> None:
    raw_theta = np.load(REPO_ROOT / "Training data" / "label_Theta.npy", allow_pickle=True)
    saved_norm = np.load(REPO_ROOT / "Label_Norm.npy", allow_pickle=True)

    computed_norm = normalize_growth_labels(raw_theta, preset="noise")
    np.testing.assert_allclose(computed_norm, saved_norm, atol=1e-6)

    for preset in ("standard", "noise"):
        recovered = denormalize_growth_labels(
            normalize_growth_labels(raw_theta, preset=preset),
            preset=preset,
        )
        np.testing.assert_allclose(recovered, raw_theta, rtol=1e-12)

    r_vals = np.geomspace(1e-7, 1.0, 50)
    np.testing.assert_allclose(
        denormalize_reflectivity_log(normalize_reflectivity_log(r_vals)),
        r_vals,
        rtol=1e-12,
    )


def test_sparse_dropout_and_poisson_shot_noise() -> None:
    ones = np.ones((80, 109), dtype=np.float64)
    dropped = apply_sparse_dropout(ones, dropout_rate=0.8, rescale=True, seed=123)
    zero_fraction = float(np.mean(dropped == 0.0))
    assert 0.75 < zero_fraction < 0.85
    assert np.isclose(np.mean(dropped), 1.0, atol=0.08)

    with pytest.raises(ValueError, match="dropout_rate"):
        apply_sparse_dropout(ones, dropout_rate=1.0)

    clean_r = np.geomspace(1e-4, 1.0, 200)
    high_flux = apply_poisson_noise(clean_r, max_counts_cps=1e8, log_normalize=False, seed=42)
    np.testing.assert_allclose(high_flux, clean_r, rtol=0.05)
