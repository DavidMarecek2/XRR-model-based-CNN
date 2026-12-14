"""Integration tests for experimental DIP (403 K) CNN inference and ``refnx`` co-refinement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from xrr_cnn.metrics import evaluate_against_manual_fit
from xrr_cnn.preprocessing import (
    apply_poisson_noise,
    apply_sparse_dropout,
    load_experimental_dip_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_experimental_dip_403k_dataset() -> None:
    ds = load_experimental_dip_dataset(REPO_ROOT / "ExperimentalData")
    assert ds.q_inv_a.shape == (109,)
    assert ds.reflectivity_rqt.shape == (80, 109)
    assert ds.reflectivity_norm.shape == (80, 109)
    assert np.isclose(ds.ref_thickness_angstrom[-1], 271.6)
    assert np.isclose(ds.ref_roughness_angstrom[-1], 22.1)


def test_pretrained_cnn_full_sparse_and_noisy_predictions() -> None:
    pytest.importorskip("tensorflow")
    from xrr_cnn.models import (
        build_vgg_xrr_cnn,
        load_pretrained_cnn,
        predict_growth_from_rqt,
    )

    ds = load_experimental_dip_dataset(REPO_ROOT / "ExperimentalData")

    # 1. Full experimental R(q, t) prediction
    full_model = load_pretrained_cnn(REPO_ROOT / "conv_models" / "20211021_exp_adagrad")
    full_pred = predict_growth_from_rqt(
        full_model,
        ds.reflectivity_norm,
        preset="standard",
        q_inv_a=ds.q_inv_a,
    )
    full_metrics = evaluate_against_manual_fit(
        full_pred.trajectory,
        full_pred.film_sld_1e6_inv_a2,
        full_pred.simulated_rqt,
        ds,
    )
    assert 260.0 < full_pred.trajectory.thickness_angstrom[-1] < 300.0
    assert full_metrics.thickness_mae_angstrom < 20.0
    assert np.isfinite(full_metrics.log_chi_squared)

    # 2. Sparsely sampled R(q, t) prediction (80% of q-t points dropped)
    sparse_input = apply_sparse_dropout(ds.reflectivity_norm, dropout_rate=0.8, rescale=True, seed=42)
    drop_model = load_pretrained_cnn(REPO_ROOT / "conv_models" / "20211109_drop_adam2.h5")
    drop_pred = predict_growth_from_rqt(drop_model, sparse_input, preset="standard", q_inv_a=ds.q_inv_a)
    assert 255.0 < drop_pred.trajectory.thickness_angstrom[-1] < 305.0

    # 3. Photon shot-noise R(q, t) prediction (C = 5e4 counts at critical edge)
    noisy_input = apply_poisson_noise(ds.reflectivity_rqt, max_counts_cps=5e4, seed=42)
    noise_model = load_pretrained_cnn(REPO_ROOT / "conv_models" / "20220123_Noise_adagrad10")
    noise_pred = predict_growth_from_rqt(
        noise_model,
        noisy_input,
        preset="noise",
        q_inv_a=ds.q_inv_a,
        log_span=18.420680743952367,
    )
    assert 245.0 < noise_pred.trajectory.thickness_angstrom[-1] < 295.0

    # 4. Verify fresh VGG CNN builder output shape
    fresh_cnn = build_vgg_xrr_cnn()
    dummy_out = fresh_cnn(np.zeros((2, 80, 109, 1), dtype=np.float32))
    assert dummy_out.shape == (2, 10)


def test_refnx_global_corefinement_objective() -> None:
    pytest.importorskip("refnx")
    from xrr_cnn.corefinement import build_dip_corefinement_setup, make_corefinement_cost_function

    ds = load_experimental_dip_dataset(REPO_ROOT / "ExperimentalData")
    setup = build_dip_corefinement_setup(ds)
    assert len(setup.objectives) == 80
    assert len(setup.bounds) == 10

    cost_fn = make_corefinement_cost_function(setup)
    nll = cost_fn(setup.global_objective.varying_parameters())
    assert np.isfinite(nll)
