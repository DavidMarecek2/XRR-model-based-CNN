"""Integration tests on the experimental DIP data with the published CNNs and with refnx."""

from __future__ import annotations

import numpy as np
import pytest

from xrr_cnn.constants import NOISE_MODEL_LOG_SPAN
from xrr_cnn.metrics import evaluate_against_manual_fit
from xrr_cnn.paths import BASELINE_CNN_PATH, NOISE_CNN_PATH, SPARSE_CNN_PATH
from xrr_cnn.preprocessing import (
    ExperimentalDIPDataset,
    apply_poisson_noise,
    apply_sparse_dropout,
    load_experimental_dip_dataset,
)


@pytest.fixture(scope="module")
def dataset() -> ExperimentalDIPDataset:
    return load_experimental_dip_dataset()


def test_experimental_dataset_matches_reference_fits(dataset: ExperimentalDIPDataset) -> None:
    assert dataset.q_inv_a.shape == (109,)
    assert dataset.reflectivity_rqt.shape == (80, 109)
    assert dataset.reflectivity_norm.shape == (80, 109)
    assert dataset.ref_thickness_angstrom[-1] == pytest.approx(271.6)
    assert dataset.ref_roughness_angstrom[-1] == pytest.approx(22.1)


def test_published_cnns_reconstruct_dip_growth(dataset: ExperimentalDIPDataset) -> None:
    pytest.importorskip("tensorflow")
    from xrr_cnn.models import load_pretrained_cnn, predict_growth_ensemble, predict_growth_from_rqt

    full = predict_growth_from_rqt(load_pretrained_cnn(BASELINE_CNN_PATH), dataset.reflectivity_norm)
    metrics = evaluate_against_manual_fit(full, dataset)
    assert 260.0 < full.trajectory.thickness_angstrom[-1] < 300.0
    assert metrics.thickness_mae_angstrom < 20.0
    assert np.isfinite(metrics.log_chi_squared)

    sparse_maps = [apply_sparse_dropout(dataset.reflectivity_norm, 0.8, seed=seed) for seed in (42, 43)]
    sparse = predict_growth_ensemble(load_pretrained_cnn(SPARSE_CNN_PATH), sparse_maps)
    assert len(sparse) == 2
    assert all(250.0 < fit.trajectory.thickness_angstrom[-1] < 310.0 for fit in sparse)

    noisy_map = apply_poisson_noise(dataset.reflectivity_rqt, max_counts_cps=5e4, seed=42)
    noisy = predict_growth_from_rqt(
        load_pretrained_cnn(NOISE_CNN_PATH), noisy_map, preset="noise", log_span=NOISE_MODEL_LOG_SPAN
    )
    assert 245.0 < noisy.trajectory.thickness_angstrom[-1] < 295.0


def test_training_schedule_concatenates_stage_histories() -> None:
    pytest.importorskip("tensorflow")
    from xrr_cnn.models import TrainingStage, build_vgg_xrr_cnn, train_cnn_model

    rng = np.random.default_rng(0)
    result = train_cnn_model(
        build_vgg_xrr_cnn(),
        rng.random((4, 80, 109)),
        rng.random((4, 10)),
        stages=[TrainingStage("adam", 2), TrainingStage("adagrad", 1)],
        batch_size=4,
        validation_split=0.0,
    )

    assert len(result.history["loss"]) == 3
    assert [stage.optimizer for stage in result.stages] == ["adam", "adagrad"]
    assert np.isfinite(result.final.mse)


def test_corefinement_slaves_every_scan_to_the_growth_model(dataset: ExperimentalDIPDataset) -> None:
    pytest.importorskip("refnx")
    from xrr_cnn.corefinement import (
        INITIAL_GROWTH_PARAMETERS,
        build_dip_corefinement_setup,
        current_growth_parameters,
        make_corefinement_cost_function,
        simulate_current_growth,
    )

    setup = build_dip_corefinement_setup(dataset)
    assert len(setup.objectives) == 80
    assert len(setup.bounds) == 10
    np.testing.assert_allclose(
        current_growth_parameters(setup).to_vector(), INITIAL_GROWTH_PARAMETERS.to_vector(), rtol=1e-12
    )

    start = np.array([float(p.value) for p in setup.global_objective.varying_parameters()])
    assert np.isfinite(make_corefinement_cost_function(setup)(start))
    np.testing.assert_allclose(
        [float(p.value) for p in setup.thicknesses], simulate_current_growth(setup).thickness_angstrom
    )
