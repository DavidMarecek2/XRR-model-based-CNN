"""2D CNN mapping ``R(q, t)`` maps to growth parameters: architecture, training, and inference.

TensorFlow is imported lazily so that the physics modules can be used without it.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from xrr_cnn.constants import (
    DIP_403K_SUBSTRATE,
    LOG_NORMALIZATION_SPAN,
    N_Q_POINTS,
    N_TIME_STEPS,
    PARAMETER_NAMES,
    SubstrateConfig,
)
from xrr_cnn.growth_model import GrowthParameters, GrowthTrajectory, simulate_growth
from xrr_cnn.preprocessing import ScalingPreset, denormalize_growth_labels, normalize_reflectivity_log
from xrr_cnn.reflectivity import simulate_rqt_map

if TYPE_CHECKING:
    import tensorflow as tf


@dataclass(frozen=True)
class TrainingStage:
    """One optimizer phase of a training schedule."""

    optimizer: str
    epochs: int


# Fine-tuning schedule of the sparse-sampling and shot-noise models (paper Steps 3 and 5)
FINETUNE_SCHEDULE: tuple[TrainingStage, ...] = (TrainingStage("adam", 20), TrainingStage("adagrad", 20))


@dataclass(frozen=True)
class StageMetrics:
    """Training-set MSE and MAE after one stage."""

    optimizer: str
    epochs: int
    mse: float
    mae: float


@dataclass(frozen=True)
class TrainingResult:
    """Per-epoch Keras metrics concatenated over all stages, plus the metrics after each stage."""

    history: dict[str, list[float]]
    stages: tuple[StageMetrics, ...]

    @property
    def final(self) -> StageMetrics:
        return self.stages[-1]


@dataclass(frozen=True)
class CNNPredictionResult:
    """A CNN prediction decoded through the growth model and the XRR forward model."""

    normalized_prediction: NDArray[np.float64]
    parameters: GrowthParameters
    trajectory: GrowthTrajectory
    simulated_rqt: NDArray[np.float64]
    simulated_rqt_norm: NDArray[np.float64]


def _import_tensorflow() -> ModuleType:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide C++ INFO/WARNING start-up messages
    import tensorflow as tf

    return tf


def _as_cnn_batch(rqt: ArrayLike) -> NDArray[np.float32]:
    """Bring one map ``(T, Q)`` or a stack ``(N, T, Q)`` / ``(N, T, Q, 1)`` into the CNN layout."""
    arr = np.asarray(rqt, dtype=np.float32)
    if arr.ndim == 2:
        return arr[None, :, :, None]
    if arr.ndim == 3:
        return arr[..., None]
    if arr.ndim == 4 and arr.shape[-1] == 1:
        return arr
    raise ValueError(f"Expected shape (T, Q), (N, T, Q) or (N, T, Q, 1); got {arr.shape}.")


def build_vgg_xrr_cnn(
    input_shape: tuple[int, int, int] = (N_TIME_STEPS, N_Q_POINTS, 1),
    n_outputs: int = len(PARAMETER_NAMES),
) -> tf.keras.Model:
    """Reduced VGG16-style network of the paper (Fig. 1): four conv blocks and a dense head."""
    keras = _import_tensorflow().keras
    layers = keras.layers

    def conv_block(
        filters: int, n_convs: int, normalize_output: bool = True
    ) -> list[tf.keras.layers.Layer]:
        block: list[tf.keras.layers.Layer] = []
        for idx in range(n_convs):
            block.append(layers.Conv2D(filters, (2, 2), activation="relu"))
            if idx < n_convs - 1:
                block.append(layers.BatchNormalization())
        block.append(layers.MaxPooling2D((2, 2)))
        if normalize_output:
            block.append(layers.BatchNormalization())
        return block

    dense_head = [layers.Dense(units, activation="relu") for units in (64, 32, 32, 16, 16, n_outputs)]
    return keras.Sequential(
        [
            layers.Input(shape=input_shape),
            *conv_block(32, 2),
            *conv_block(64, 3),
            *conv_block(128, 3),
            *conv_block(256, 2, normalize_output=False),
            layers.Flatten(),
            *dense_head,
        ],
        name="vgg_xrr_growth_cnn",
    )


def load_pretrained_cnn(model_path: Path | str) -> tf.keras.Model:
    """Load a published Keras ``.h5`` or ``SavedModel`` checkpoint without its training state."""
    return _import_tensorflow().keras.models.load_model(Path(model_path), compile=False)


def train_cnn_model(
    model: tf.keras.Model,
    x_train: ArrayLike,
    y_train: ArrayLike,
    stages: Sequence[TrainingStage] = (TrainingStage("adam", 100),),
    batch_size: int = 512,
    validation_split: float = 0.05,
    verbose: int = 0,
) -> TrainingResult:
    """Train with MSE loss through consecutive optimizer stages (the model is recompiled per stage)."""
    if not stages:
        raise ValueError("At least one training stage is required.")

    x = _as_cnn_batch(x_train)
    y = np.asarray(y_train, dtype=np.float32)
    history: dict[str, list[float]] = {}
    stage_metrics: list[StageMetrics] = []

    for stage in stages:
        model.compile(optimizer=stage.optimizer, loss="mean_squared_error", metrics=["mean_absolute_error"])
        fit = model.fit(
            x,
            y,
            epochs=stage.epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=verbose,
        )
        for metric, values in fit.history.items():
            history.setdefault(metric, []).extend(float(value) for value in values)
        mse, mae = model.evaluate(x, y, verbose=0)
        stage_metrics.append(StageMetrics(stage.optimizer, stage.epochs, float(mse), float(mae)))

    return TrainingResult(history=history, stages=tuple(stage_metrics))


def decode_cnn_prediction(
    normalized_prediction: ArrayLike,
    *,
    preset: ScalingPreset = "standard",
    q_inv_a: ArrayLike | None = None,
    substrate: SubstrateConfig = DIP_403K_SUBSTRATE,
    log_span: float = LOG_NORMALIZATION_SPAN,
) -> CNNPredictionResult:
    """Turn a normalized 10-value CNN output into parameters, ``d(t)``, ``sigma(t)`` and ``R(q, t)``."""
    normalized = np.asarray(normalized_prediction, dtype=np.float64).ravel()
    parameters = GrowthParameters.from_vector(denormalize_growth_labels(normalized, preset))
    trajectory = simulate_growth(parameters)
    simulated = simulate_rqt_map(
        trajectory.thickness_angstrom,
        trajectory.roughness_angstrom,
        parameters.sld,
        q_inv_a=q_inv_a,
        substrate=substrate,
    )
    return CNNPredictionResult(
        normalized_prediction=normalized,
        parameters=parameters,
        trajectory=trajectory,
        simulated_rqt=simulated,
        simulated_rqt_norm=normalize_reflectivity_log(simulated, log_span=log_span),
    )


def predict_growth_ensemble(
    model: tf.keras.Model,
    rqt_maps: Iterable[ArrayLike],
    *,
    preset: ScalingPreset = "standard",
    q_inv_a: ArrayLike | None = None,
    substrate: SubstrateConfig = DIP_403K_SUBSTRATE,
    log_span: float = LOG_NORMALIZATION_SPAN,
) -> list[CNNPredictionResult]:
    """Predict several normalized ``R(q, t)`` maps in one batched forward pass and decode each."""
    batch = np.concatenate([_as_cnn_batch(rqt) for rqt in rqt_maps])
    predictions = model.predict(batch, verbose=0)
    return [
        decode_cnn_prediction(p, preset=preset, q_inv_a=q_inv_a, substrate=substrate, log_span=log_span)
        for p in predictions
    ]


def predict_growth_from_rqt(
    model: tf.keras.Model,
    rqt_map: ArrayLike,
    *,
    preset: ScalingPreset = "standard",
    q_inv_a: ArrayLike | None = None,
    substrate: SubstrateConfig = DIP_403K_SUBSTRATE,
    log_span: float = LOG_NORMALIZATION_SPAN,
) -> CNNPredictionResult:
    """Predict and decode the growth scenario of a single normalized ``R(q, t)`` map."""
    (result,) = predict_growth_ensemble(
        model,
        [rqt_map],
        preset=preset,
        q_inv_a=q_inv_a,
        substrate=substrate,
        log_span=log_span,
    )
    return result
