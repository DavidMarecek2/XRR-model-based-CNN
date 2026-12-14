"""Singleton configuration loader for INI-based XRR training workflows."""

from __future__ import annotations

from pathlib import Path, PurePath

import configobj


def config(config_file_name: str | Path | None = None) -> _ConfigLoader:
    """Return the active singleton configuration loader instance."""
    if _ConfigLoader._instance is None:
        target = (
            Path(config_file_name)
            if config_file_name is not None
            else Path("../example_data/example.config")
        )
        _ConfigLoader._instance = _ConfigLoader(str(target))
    return _ConfigLoader._instance


class _ConfigLoader:
    _instance: _ConfigLoader | None = None

    def __init__(self, config_file_name: str) -> None:
        self.config_object = configobj.ConfigObj(config_file_name)

    @property
    def config_file_path(self) -> PurePath:
        return PurePath(self.config_object.filename).parent

    def get_q_values_file(self) -> PurePath:
        return self.config_file_path.joinpath(self.config_object["training"]["q_values_file"])

    def get_log_dir(self) -> PurePath:
        return self.config_file_path.joinpath(self.config_object["training"]["log_dir"])

    def get_training_files(self) -> tuple[PurePath, PurePath, PurePath, PurePath]:
        section = self.config_object["training"]
        return (
            self.config_file_path.joinpath(section["training_data_file"]),
            self.config_file_path.joinpath(section["training_labels_file"]),
            self.config_file_path.joinpath(section["validation_data_file"]),
            self.config_file_path.joinpath(section["validation_labels_file"]),
        )

    def get_random_seed(self) -> int:
        return int(self.config_object["training"]["random_seed"])

    def get_number_of_training_samples(self) -> tuple[int, int]:
        section = self.config_object["training"]
        return (
            int(section["number_of_training_samples"]),
            int(section["number_of_validation_samples"]),
        )

    def get_model_file(self) -> PurePath:
        return self.config_file_path.joinpath(self.config_object["training"]["model_file"])

    def get_number_of_epochs(self) -> int:
        return int(self.config_object["training"]["number_of_epochs"])

    def get_thickness(self) -> tuple[list[float], list[float]]:
        props = self.config_object["film-properties"]
        return (
            self._convert_to_list_of_floats(props["min_thickness"]),
            self._convert_to_list_of_floats(props["max_thickness"]),
        )

    def get_roughness(self) -> tuple[list[float], list[float]]:
        props = self.config_object["film-properties"]
        return (
            self._convert_to_list_of_floats(props["min_roughness"]),
            self._convert_to_list_of_floats(props["max_roughness"]),
        )

    def get_scattering_length_density(self) -> tuple[list[float], list[float]]:
        props = self.config_object["film-properties"]
        return (
            self._convert_to_list_of_floats(props["min_scattering_length_density"]),
            self._convert_to_list_of_floats(props["max_scattering_length_density"]),
        )

    @staticmethod
    def _convert_to_list_of_floats(items: str | list[str]) -> list[float]:
        if isinstance(items, str):
            return [float(items)]
        return [float(item) for item in items]

    def get_prediction_files(self) -> tuple[PurePath, PurePath]:
        pred = self.config_object["prediction"]
        return (
            self.config_file_path.joinpath(pred["prediction_data_file"]),
            self.config_file_path.joinpath(pred["prediction_labels_file"]),
        )

    def get_experimental_data_file(self) -> PurePath:
        return self.config_file_path.joinpath(
            self.config_object["prediction"]["experimental_data_file"]
        )
