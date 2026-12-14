"""INI configuration and min-max label scaling of the original data-generation scripts.

Exposed through the legacy ``config_loader.py`` and ``data_handling.py`` modules. The CNN workflow
itself uses the fixed label scalings in :mod:`xrr_cnn.preprocessing`.
"""

from __future__ import annotations

from pathlib import Path, PurePath

import configobj
import numpy as np
from numpy.typing import ArrayLike, NDArray

_DEFAULT_CONFIG_FILE = Path("../example_data/example.config")
_OXIDE_THICKNESS_COLUMN = 1


def config(config_file_name: str | Path | None = None) -> _ConfigLoader:
    """Return the process-wide configuration, loading ``config_file_name`` on first use."""
    if _ConfigLoader._instance is None:
        _ConfigLoader._instance = _ConfigLoader(config_file_name or _DEFAULT_CONFIG_FILE)
    return _ConfigLoader._instance


def _to_floats(values: str | list[str]) -> list[float]:
    return [float(values)] if isinstance(values, str) else [float(value) for value in values]


class _ConfigLoader:
    _instance: _ConfigLoader | None = None

    def __init__(self, config_file_name: str | Path) -> None:
        self.config_object = configobj.ConfigObj(str(config_file_name))

    @property
    def config_file_path(self) -> PurePath:
        return PurePath(self.config_object.filename).parent

    def _path(self, section: str, key: str) -> PurePath:
        return self.config_file_path.joinpath(self.config_object[section][key])

    def _film_range(self, quantity: str) -> tuple[list[float], list[float]]:
        properties = self.config_object["film-properties"]
        return _to_floats(properties[f"min_{quantity}"]), _to_floats(properties[f"max_{quantity}"])

    def get_q_values_file(self) -> PurePath:
        return self._path("training", "q_values_file")

    def get_log_dir(self) -> PurePath:
        return self._path("training", "log_dir")

    def get_model_file(self) -> PurePath:
        return self._path("training", "model_file")

    def get_training_files(self) -> tuple[PurePath, PurePath, PurePath, PurePath]:
        keys = (
            "training_data_file",
            "training_labels_file",
            "validation_data_file",
            "validation_labels_file",
        )
        data, labels, val_data, val_labels = (self._path("training", key) for key in keys)
        return data, labels, val_data, val_labels

    def get_prediction_files(self) -> tuple[PurePath, PurePath]:
        return self._path("prediction", "prediction_data_file"), self._path(
            "prediction", "prediction_labels_file"
        )

    def get_experimental_data_file(self) -> PurePath:
        return self._path("prediction", "experimental_data_file")

    def get_random_seed(self) -> int:
        return int(self.config_object["training"]["random_seed"])

    def get_number_of_training_samples(self) -> tuple[int, int]:
        training = self.config_object["training"]
        return int(training["number_of_training_samples"]), int(training["number_of_validation_samples"])

    def get_number_of_epochs(self) -> int:
        return int(self.config_object["training"]["number_of_epochs"])

    def get_thickness(self) -> tuple[list[float], list[float]]:
        return self._film_range("thickness")

    def get_roughness(self) -> tuple[list[float], list[float]]:
        return self._film_range("roughness")

    def get_scattering_length_density(self) -> tuple[list[float], list[float]]:
        return self._film_range("scattering_length_density")


def _label_bounds() -> tuple[list[float], list[float]]:
    """Per-column minima and maxima ordered as thicknesses, roughnesses, SLDs."""
    cfg = config()
    ranges = (cfg.get_thickness(), cfg.get_roughness(), cfg.get_scattering_length_density())
    return [v for lower, _ in ranges for v in lower], [v for _, upper in ranges for v in upper]


def normalize_labels(labels: ArrayLike) -> NDArray[np.float64]:
    """Min-max normalize every non-constant label column."""
    normalized = np.array(labels, dtype=np.float64)
    for column, (lower, upper) in enumerate(zip(*_label_bounds(), strict=True)):
        if upper != lower:
            normalized[:, column] = (normalized[:, column] - lower) / (upper - lower)
    return normalized


def restore_labels(labels: ArrayLike) -> NDArray[np.float64]:
    """Undo :func:`normalize_labels`, re-inserting columns removed by :func:`remove_constant_labels`."""
    restored = np.array(labels, dtype=np.float64)
    for column, (lower, upper) in enumerate(zip(*_label_bounds(), strict=True)):
        if lower == upper:
            restored = np.insert(restored, column, upper, axis=1)
        else:
            restored[:, column] = restored[:, column] * (upper - lower) + lower
    return restored


def remove_constant_labels(labels: ArrayLike) -> NDArray[np.float64]:
    """Drop the columns whose configured minimum equals the maximum."""
    values = np.asarray(labels, dtype=np.float64)
    lower, upper = _label_bounds()
    constant = [column for column in range(values.shape[1]) if lower[column] == upper[column]]
    return np.delete(values, constant, axis=1)


def remove_oxide_thickness(labels: ArrayLike) -> NDArray[np.float64]:
    """Drop the native-oxide thickness column."""
    return np.delete(np.asarray(labels, dtype=np.float64), _OXIDE_THICKNESS_COLUMN, axis=1)


def insert_oxide_thickness(path_train_data: str | Path, labels: ArrayLike) -> NDArray[np.float64]:
    """Re-insert the oxide thickness column read from a whitespace-separated table with a header."""
    oxide_thickness = np.loadtxt(path_train_data, skiprows=1)[:, _OXIDE_THICKNESS_COLUMN]
    return np.insert(np.asarray(labels, dtype=np.float64), _OXIDE_THICKNESS_COLUMN, oxide_thickness, axis=1)
