"""VGG-inspired 2D CNN architecture, training schedules, and physics-decoded inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from xrr_cnn.constants import (
    DIP_403K_SUBSTRATE,
    N_Q_POINTS,
    N_TIME_STEPS,
    PARAMETER_NAMES,
    SubstrateConfig,
)
from xrr_cnn.growth_model import GrowthTrajectory, simulate_growth_from_parameters
from xrr_cnn.preprocessing import (
    ScalingPreset,
    denormalize_growth_labels,
    normalize_reflectivity_log,
)
from xrr_cnn.reflectivity import simulate_rqt_map


@dataclass(frozen=True)
class CNNPredictionResult:
    """End-to-end 2D CNN prediction decoded through the kinetic growth and XRR forward models."""

    normalized_prediction: NDArray[np.float64]
    physical_vector: NDArray[np.float64]
    parameters: dict[str, float]
    trajectory: GrowthTrajectory
    film_sld_m_inv2: float
    film_sld_1e6_inv_a2: float
    simulated_rqt: NDArray[np.float64]
    simulated_rqt_norm: NDArray[np.float64]


def build_vgg_xrr_cnn(
    input_shape: tuple[int, int, int] = (N_TIME_STEPS, N_Q_POINTS, 1),
    n_outputs: int = 10,
) -> Any:
    """Build the 4-block VGG-inspired 2D CNN mapping ``R(q, t)`` to 10 kinetic parameters."""
    import tensorflow as tf

    layers = tf.keras.layers
    return tf.keras.Sequential(
        [
            layers.Input(shape=input_shape),
            # Block 1 (32 filters)
            layers.Conv2D(32, (2, 2), activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (2, 2), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            # Block 2 (64 filters)
            layers.Conv2D(64, (2, 2), activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (2, 2), activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (2, 2), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            # Block 3 (128 filters)
            layers.Conv2D(128, (2, 2), activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(128, (2, 2), activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(128, (2, 2), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.BatchNormalization(),
            # Block 4 (256 filters)
            layers.Conv2D(256, (2, 2), activation="relu"),
            layers.BatchNormalization(),
            layers.Conv2D(256, (2, 2), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            # Regression head
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(16, activation="relu"),
            layers.Dense(16, activation="relu"),
            layers.Dense(n_outputs, activation="relu"),
        ],
        name="vgg_xrr_growth_cnn",
    )


def load_pretrained_cnn(model_path: Path | str, compile_model: bool = False) -> Any:
    """Load a pre-trained Keras ``.h5`` or TensorFlow ``SavedModel`` checkpoint."""
    import tensorflow as tf

    return tf.keras.models.load_model(Path(model_path), compile=compile_model)


def train_cnn_model(
    model: Any,
    x_train: NDArray[np.floating],
    y_train: NDArray[np.floating],
    epochs: int = 100,
    batch_size: int = 512,
    validation_split: float = 0.05,
    optimizer: str = "adam",
    verbose: int = 0,
) -> tuple[Any, float, float]:
    """Compile and fit a CNN regression model with MSE loss and MAE tracking."""
    x_arr = np.asarray(x_train, dtype=np.float32)
    y_arr = np.asarray(y_train, dtype=np.float32)

    model.compile(
        optimizer=optimizer,
        loss="mean_squared_error",
        metrics=["mean_absolute_error"],
    )
    history = model.fit(
        x_arr,
        y_arr,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        verbose=verbose,
    )
    loss, mae = model.evaluate(x_arr, y_arr, verbose=0)
    return history, float(loss), float(mae)


def finetune_two_stage_cnn(
    model: Any,
    x_train: NDArray[np.floating],
    y_train: NDArray[np.floating],
    adam_epochs: int = 20,
    adagrad_epochs: int = 20,
    batch_size: int = 512,
    validation_split: float = 0.2,
    verbose: int = 0,
) -> dict[str, tuple[Any, float, float]]:
    """Run the two-stage Adam -> Adagrad fine-tuning schedule for sparse or noisy ``R(q, t)``."""
    adam_res = train_cnn_model(
        model,
        x_train,
        y_train,
        epochs=adam_epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        optimizer="adam",
        verbose=verbose,
    )
    adagrad_res = train_cnn_model(
        model,
        x_train,
        y_train,
        epochs=adagrad_epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        optimizer="adagrad",
        verbose=verbose,
    )
    return {"adam": adam_res, "adagrad": adagrad_res}


def decode_cnn_prediction(
    normalized_pred_1d: NDArray[np.floating],
    preset: ScalingPreset = "standard",
    q_inv_a: NDArray[np.float64] | None = None,
    substrate: SubstrateConfig = DIP_403K_SUBSTRATE,
    log_span: float = 20.0,
) -> CNNPredictionResult:
    """Decode a 10-element normalized CNN output into ``(d(t), sigma(t), R_CNN(q, t))``."""
    norm_vec = np.asarray(normalized_pred_1d, dtype=np.float64).ravel()
    phys_vec = denormalize_growth_labels(norm_vec, preset=preset)
    params_dict = {name: float(val) for name, val in zip(PARAMETER_NAMES, phys_vec, strict=True)}

    trajectory = simulate_growth_from_parameters(
        g1=params_dict["G1"],
        g2=params_dict["G2"],
        g3=params_dict["G3"],
        g4=params_dict["G4"],
        a=params_dict["a"],
        b=params_dict["b"],
        c=params_dict["c"],
        d=params_dict["d"],
        g=params_dict["g"],
    )
    film_sld_m_inv2 = params_dict["sld"]
    simulated_rqt = simulate_rqt_map(
        trajectory.thickness_angstrom,
        trajectory.roughness_angstrom,
        film_sld_m_inv2=film_sld_m_inv2,
        q_inv_a=q_inv_a,
        substrate=substrate,
    )
    simulated_rqt_norm = normalize_reflectivity_log(simulated_rqt, log_span=log_span)

    return CNNPredictionResult(
        normalized_prediction=norm_vec,
        physical_vector=phys_vec,
        parameters=params_dict,
        trajectory=trajectory,
        film_sld_m_inv2=film_sld_m_inv2,
        film_sld_1e6_inv_a2=film_sld_m_inv2 / 1e14,
        simulated_rqt=simulated_rqt,
        simulated_rqt_norm=simulated_rqt_norm,
    )


def predict_growth_from_rqt(
    model: Any,
    rqt_input_norm: NDArray[np.floating],
    preset: ScalingPreset = "standard",
    q_inv_a: NDArray[np.float64] | None = None,
    substrate: SubstrateConfig = DIP_403K_SUBSTRATE,
    log_span: float = 20.0,
) -> CNNPredictionResult:
    """Run 2D CNN inference on a normalized ``R(q, t)`` map and reconstruct the growth scenario."""
    arr = np.asarray(rqt_input_norm, dtype=np.float32)
    if arr.ndim == 2:
        batch_in = arr[None, :, :, None]
    elif arr.ndim == 3:
        batch_in = arr[:, :, :, None] if arr.shape[-1] != 1 else arr[None, :, :, :]
    elif arr.ndim == 4:
        batch_in = arr
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D input tensor, got shape {arr.shape}.")

    preds = np.asarray(model.predict(batch_in, verbose=0), dtype=np.float64)
    return decode_cnn_prediction(
        preds[-1],
        preset=preset,
        q_inv_a=q_inv_a,
        substrate=substrate,
        log_span=log_span,
    )
