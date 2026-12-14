"""Physics, preprocessing and augmentation tests that need neither TensorFlow nor refnx."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from xrr_cnn.augmentation import build_augmented_batch, load_augmented_batch, save_augmented_batch
from xrr_cnn.growth_model import (
    GrowthParameters,
    compute_critical_coverages,
    feeding_zone_xi,
    sample_random_growth_parameters,
    simulate_growth,
)
from xrr_cnn.paths import DEMO_LABELS_NORM_PATH, TRAINING_DATA_DIR
from xrr_cnn.preprocessing import (
    apply_poisson_noise,
    apply_sparse_dropout,
    denormalize_growth_labels,
    denormalize_reflectivity_log,
    normalize_growth_labels,
    normalize_reflectivity_log,
)
from xrr_cnn.reflectivity import multilayer_reflectivity, simulate_rqt_map, simulate_thickness_sweep

LAYER_BY_LAYER = GrowthParameters(
    g1=0.95, g2=0.85, g3=0.90, g4=1.05, a=0.55, b=0.25, c=0.35, d=-5.5, g=0.05, sld=1.1e15
)


def test_feeding_zone_is_zero_below_critical_coverage_and_saturates() -> None:
    xi = feeding_zone_xi(np.array([0.0, 0.2, 0.5, 0.8, 1.0]), 0.3)

    assert xi[0] == 0.0
    assert xi[1] == 0.0
    assert 0.0 < xi[2] < xi[3] < 1.0
    assert xi[4] == 1.0


def test_growth_model_produces_monotonic_thickness() -> None:
    trajectory = simulate_growth(LAYER_BY_LAYER)

    assert trajectory.coverages.shape == (35, 80)
    assert trajectory.thickness_angstrom[0] == pytest.approx(0.0)
    assert np.all(np.diff(trajectory.thickness_angstrom) >= -1e-9)
    assert trajectory.thickness_angstrom[-1] > 200.0
    assert np.all(np.isfinite(trajectory.roughness_angstrom))

    critical = compute_critical_coverages(a=0.4, b=0.3, c=0.2, d=-4.0, g=0.02)
    assert np.all((critical >= 0.0) & (critical < 1.0))


def test_growth_parameters_round_trip_through_vectors() -> None:
    for params in sample_random_growth_parameters(8, seed=7):
        assert GrowthParameters.from_vector(params.to_vector()) == params

    with pytest.raises(ValueError, match="Expected 10 values"):
        GrowthParameters.from_vector(np.zeros(9))


def test_bare_substrate_reflectivity_matches_fresnel() -> None:
    q = np.linspace(0.005, 0.14, 200) * 1e10
    substrate_sld = 2.0e15

    k_vacuum = q / 2.0
    k_substrate = np.sqrt(np.clip(k_vacuum**2 - 4.0 * np.pi * substrate_sld, 0.0, None))
    fresnel = ((k_vacuum - k_substrate) / (k_vacuum + k_substrate)) ** 2

    np.testing.assert_allclose(
        multilayer_reflectivity(q, [0.0], [0.0], [substrate_sld]), fresnel, rtol=1e-12
    )


def test_film_on_substrate_reflectivity() -> None:
    q = np.linspace(0.005, 0.14, 109) * 1e10
    reflectivity = multilayer_reflectivity(
        q, [200e-10, 10e-10, 0.0], [5e-10, 2.5e-10, 1e-10], [12e14, 19e14, 20e14]
    )

    assert np.allclose(reflectivity[:3], 1.0, atol=1e-6)  # total external reflection below the Si edge
    assert reflectivity[-1] < 1e-4
    assert simulate_rqt_map(np.linspace(0.0, 250.0, 10), np.linspace(2.0, 15.0, 10), 11e14).shape == (
        10,
        109,
    )

    thickness, q_inv_a, sweep = simulate_thickness_sweep(n_thickness_steps=12, n_q_points=64)
    assert sweep.shape == (len(q_inv_a), len(thickness))

    with pytest.raises(ValueError, match="equal lengths"):
        multilayer_reflectivity(q, [1e-9], [1e-10, 1e-10], [1e15])


def test_label_scaling_reproduces_published_artifacts() -> None:
    physical = np.load(TRAINING_DATA_DIR / "label_Theta.npy", allow_pickle=True)
    published_normalized = np.load(DEMO_LABELS_NORM_PATH, allow_pickle=True)

    np.testing.assert_allclose(normalize_growth_labels(physical, "noise"), published_normalized, atol=1e-6)
    for preset in ("standard", "noise"):
        round_trip = denormalize_growth_labels(normalize_growth_labels(physical, preset), preset)
        np.testing.assert_allclose(round_trip, physical, rtol=1e-12)
    with pytest.raises(ValueError, match="Unsupported scaling preset"):
        normalize_growth_labels(physical, "unknown")  # type: ignore[arg-type]

    reflectivity = np.geomspace(1e-7, 1.0, 50)
    np.testing.assert_allclose(
        denormalize_reflectivity_log(normalize_reflectivity_log(reflectivity)), reflectivity, rtol=1e-12
    )


def test_sparse_dropout_preserves_mean_and_poisson_noise_converges() -> None:
    ones = np.ones((80, 109))
    dropped = apply_sparse_dropout(ones, dropout_rate=0.8, seed=123)

    assert 0.75 < np.mean(dropped == 0.0) < 0.85
    assert np.mean(dropped) == pytest.approx(1.0, abs=0.08)
    with pytest.raises(ValueError, match="dropout_rate"):
        apply_sparse_dropout(ones, dropout_rate=1.0)

    clean = np.geomspace(1e-4, 1.0, 200)
    high_flux = apply_poisson_noise(clean, max_counts_cps=1e8, log_normalize=False, seed=42)
    np.testing.assert_allclose(high_flux, clean, rtol=0.05)


def test_augmented_batches_are_reproducible_and_cached(tmp_path: Path) -> None:
    rebuilt, labels = load_augmented_batch("sparse", cache_dir=tmp_path, seed=3)
    assert rebuilt.shape == (50, 80, 109)
    assert labels.shape == (50, 10)
    np.testing.assert_array_equal(build_augmented_batch("sparse", seed=3)[0], rebuilt)

    save_augmented_batch("sparse", rebuilt, labels, cache_dir=tmp_path)
    cached, _ = load_augmented_batch("sparse", cache_dir=tmp_path, seed=999)
    np.testing.assert_array_equal(cached, rebuilt)

    noisy, _ = build_augmented_batch("noise", seed=3)
    assert noisy.shape == (50, 80, 109)
    assert np.all((noisy >= 0.0) & (noisy <= 1.0))
    with pytest.raises(ValueError, match="Unsupported augmentation kind"):
        build_augmented_batch("blur")  # type: ignore[arg-type]


def test_legacy_script_entry_points_still_import() -> None:
    import config_loader
    import data_handling
    import Generator
    import reflectivity

    assert reflectivity.multilayer_reflectivity is multilayer_reflectivity
    assert callable(data_handling.make_reflectivity_curves)
    assert callable(config_loader.config)
    assert callable(Generator.main)
