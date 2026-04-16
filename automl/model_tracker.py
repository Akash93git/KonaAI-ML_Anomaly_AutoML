# # Copyright (C) KonaAI - All Rights Reserved
"""This module is used to create the model tracker class"""
import shutil
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Dict
from typing import List
from typing import Optional
from uuid import UUID
from uuid import uuid4

import joblib
import pandas as pd
import yaml
from intelligence_base.tools.dask_tools import is_numeric
from intelligence_base.utils.conf import Setup
from intelligence_base.utils.status import Status
from pydantic import BaseModel
from pydantic import ConfigDict

from automl.model import Model
from automl.submodule import Submodule


class Experiment(BaseModel):
    """Class to represent an experiment in the AutoML framework."""

    experiment_id: UUID = uuid4()
    name: str = None
    model_names: List[str] = []
    created_at: datetime = datetime.now(timezone.utc)

    model_config = ConfigDict(
        json_encoders={
            datetime: lambda v: (
                v.isoformat() if isinstance(v, datetime) else v
            ),  # pylint: disable=unnecessary-lambda
            UUID: lambda v: str(v),  # pylint: disable=unnecessary-lambda
        }
    )

    def to_dict(self):
        """Converts the Experiment instance to a dictionary representation."""
        return {
            "experiment_id": str(self.experiment_id),
            "name": self.name,
            "model_names": self.model_names,
            "created_at": (
                self.created_at.isoformat()
                if isinstance(self.created_at, datetime)
                else self.created_at
            ),
        }


class ModelTracker(BaseModel):
    """Class to track and manage ML models within the AutoML framework."""

    submodule_obj: Submodule = None
    experiments: List[Experiment] = []

    model_config = ConfigDict(
        json_encoders={
            datetime: lambda v: (
                v.isoformat() if isinstance(v, datetime) else v
            ),  # pylint: disable=unnecessary-lambda
            UUID: lambda v: str(v),  # pylint: disable=unnecessary-lambda
        }
    )

    def to_dict(self):
        """Converts the ModelTracker instance to a dictionary representation."""
        return {
            "experiments": [exp.to_dict() for exp in self.experiments],
        }

    def __init__(self, submodule_obj: Submodule, **data) -> None:
        super().__init__(**data)
        self.submodule_obj = submodule_obj
        index_data: Dict = self.load_index()
        for k, v in index_data.items():
            if k == "experiments":
                self.experiments = [Experiment.model_validate(exp) for exp in v]

    @property
    def base_dir(self) -> Path:
        """Returns the base directory for the automl models."""
        _dir = (
            Path(Setup().db_path)
            .joinpath(self.submodule_obj.instance_id)
            .joinpath("automl")
            .resolve()
        )
        _dir.mkdir(parents=True, exist_ok=True)
        return _dir

    @property
    def module_path(self) -> Path:
        """Returns the path to the module directory."""
        _dir = self.base_dir.joinpath(self.submodule_obj.module)
        _dir.mkdir(parents=True, exist_ok=True)
        return _dir

    @property
    def submodule_path(self) -> Path:
        """Returns the path to the submodule directory."""
        _dir = self.module_path.joinpath(self.submodule_obj.submodule)
        _dir.mkdir(parents=True, exist_ok=True)
        return _dir

    def get_index_file(self) -> Path:
        """Returns the path to the model index file."""
        return self.submodule_path.joinpath("index.yaml")

    def load_index(self) -> Dict:
        """Loads the model index from the index file."""
        index_path: Path = self.get_index_file()
        if index_path.exists():
            with open(index_path, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def save_index(self) -> None:
        """Saves the model index to the index file."""
        index_path: Path = self.get_index_file()
        with open(index_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f)

    def register(self, model: Model, experiment: Experiment) -> None:
        """
        Registers a machine learning model with the specified experiment.

        This method attempts to initiate the registration process for the given model and experiment.
        On successful registration, it logs a success status message. If an exception occurs during
        registration, it logs a failure status message along with the error details and traceback.

        Args:
            model (Model): The machine learning model to be registered.
            experiment (Experiment): The experiment associated with the model.

        Returns:
            None

        Raises:
            Exception: Propagates any exception encountered during registration after logging the failure.
        """
        try:
            self.__initiate_registration(model, experiment)
            Status.SUCCESS(
                f"Model registration completed for {model.name}",
                self.submodule_obj,
            )
        except Exception as e:
            Status.FAILED(
                f"Registration failed for model {model.name}",
                self.submodule_obj,
                error=str(e),
                traceback=True,
            )

    def get_model_path(self, experiment_name: str, model_name: str) -> Path:
        """Returns the path to the model directory for a given model and experiment."""
        experiment_path: Path = self.submodule_path.joinpath(experiment_name)
        experiment_path.mkdir(parents=True, exist_ok=True)

        model_path: Path = experiment_path.joinpath(model_name)
        model_path.mkdir(parents=True, exist_ok=True)

        return model_path

    def get_model_meta_file_path(self, experiment_name: str, model_name: str) -> Path:
        """Returns the path to the model meta file for a given model and experiment."""
        return self.get_model_path(experiment_name, model_name).joinpath(
            f"{model_name}.json"
        )

    def get_model_object_file_path(self, experiment_name: str, model_name: str) -> Path:
        """Returns the path to the model object file for a given model and experiment."""
        return self.get_model_path(experiment_name, model_name).joinpath(
            f"{model_name}.joblib"
        )

    def get_missing_summary_path(self, experiment_name: str, model_name: str) -> Path:
        """Returns the path to the missing summary file for a given model and experiment."""
        return self.get_model_path(experiment_name, model_name).joinpath(
            "missing_summary.parquet"
        )

    def get_encoders_path(self, experiment_name: str, model_name: str) -> Path:
        """Returns the path to the encoders file for a given model and experiment."""
        return self.get_model_path(experiment_name, model_name).joinpath("encoders.gz")

    def get_training_data_path(self, experiment_name: str, model_name: str) -> Path:
        """Returns the path to the training data file for a given model and experiment."""
        return self.get_model_path(experiment_name, model_name).joinpath(
            "training_data.parquet"
        )

    def __initiate_registration(self, model: Model, experiment: Experiment):
        """Initiates the registration process for a given model under a specified experiment name."""
        Status.INFO("Creating experiment", self.submodule_obj)

        # save model meta
        meta_path: Path = self.get_model_meta_file_path(experiment.name, model.name)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            f.write(model.model_dump_json(indent=2))

        # save model object
        object_path: Path = self.get_model_object_file_path(experiment.name, model.name)
        joblib.dump(model.model, object_path, compress=3)

        # save missing summary
        summary_path: Path = self.get_missing_summary_path(experiment.name, model.name)
        if model.missing_summary is not None and len(model.missing_summary.index) > 0:
            model.missing_summary.to_parquet(summary_path)

        # save encoders
        encoders_path: Path = self.get_encoders_path(experiment.name, model.name)
        joblib.dump(model.encoders, encoders_path, compress=3)

        # save training data
        training_data_path: Path = self.get_training_data_path(
            experiment.name, model.name
        )
        if model.training_data is not None and len(model.training_data.index) > 0:
            model.training_data.to_parquet(training_data_path)

        # save index
        if model.name not in experiment.model_names:
            experiment.model_names.append(model.name)
        if experiment.name not in [exp.name for exp in self.experiments]:
            self.experiments.append(experiment)
        self.save_index()

    @property
    def ml_experiments(self) -> List[Experiment]:
        """Retrieves all ML experiments available in the submodule path."""
        Status.INFO(
            "Fetching ML experiments",
            self.submodule_obj,
        )
        try:
            return self.experiments
        except BaseException as _e:
            Status.FAILED(
                "Error while fetching ML experiments",
                self.submodule_obj,
                error=_e,
            )
            return []

    def get_ml_models(self, experiment: List[Experiment]) -> List[Model]:
        """
        Fetches and returns a list of ML models associated with the provided experiments.
        Args:
            experiments (List[Experiment]): A list of Experiment objects from which to retrieve associated models.
        Returns:
            List[Model]: A list of Model objects aggregated from all provided experiments.
        Notes:
            - If `experiments` is provided as a string, it will be converted to a list of characters (which may not be intended).
            - Logs an informational status message before fetching models.
        """
        Status.INFO("Fetching ML models", self.submodule_obj)

        if isinstance(experiment, str):
            experiment = list(experiment)

        all_models: List[Model] = []
        for exp in experiment:
            for name in exp.model_names:
                model = self.get_model_by_name(name)

                if model:
                    all_models.append(model)

        return all_models

    def all_model_metrics(self, models: List[Model]) -> pd.DataFrame:
        """
        Displays the metrics of a list of models in a formatted pandas DataFrame.
        For each model in the provided list, this function extracts its metrics, formats the metric names for readability,
        and multiplies all numeric metric values by 100 (except for the 'Seconds To Train' column).
        The resulting DataFrame presents each model's metrics as rows with human-friendly column names.

        Args:
            models (List[Model]): A list of Model objects, each containing a 'name' and a 'metrics' attribute.

        Returns:
            pd.DataFrame: A DataFrame where each row corresponds to a model and each column to a formatted metric.
        """
        metrics = {model.name: model.metrics.model_dump() for model in models}
        # create a dataframe
        metrics_df = pd.DataFrame(metrics).T
        metrics_df.columns = [
            col.replace("_", " ").title() for col in metrics_df.columns
        ]
        # Specify the column to exclude from multiplication
        exclude_col = "Seconds To Train"

        # Select numeric columns (excluding the one to exclude)
        numeric_cols = [
            col
            for col in metrics_df.columns
            if col not in exclude_col and is_numeric(metrics_df[col])
        ]

        # Multiply numeric columns by 100
        metrics_df[numeric_cols] = metrics_df[numeric_cols] * 100
        return metrics_df

    def get_experiment_by_model_name(self, model_name: str) -> Optional[str]:
        """
        Retrieve the name of the experiment that contains the specified model name.
        Args:
            model_name (str): The name of the model to search for within experiments.
        Returns:
            Optional[str]: The name of the experiment containing the model, or None if not found or if there are no experiments.
        """
        if not self.experiments:
            return None
        return next(
            (exp.name for exp in self.experiments if model_name in exp.model_names),
            None,
        )

    def get_model_by_name(self, model_name: str) -> Optional[Model]:
        """
        Retrieve a model and its associated metadata, object, encoders, missing summary, and training data by model name.
        Args:
            model_name (str): The name of the model to retrieve.
        Returns:
            Optional[Model]: The loaded Model object with all associated data populated, or None if loading fails.
        Raises:
            NameError: If no experiment is found for the given model name.
            Exception: For any other errors encountered during loading, logs the error and returns None.
        Side Effects:
            Logs failure status using Status.FAILED if an exception occurs.
        """
        try:
            experiment_name = self.get_experiment_by_model_name(model_name)
            if not experiment_name:
                raise NameError("No experiment found for model")

            model: Model = None

            # save model meta
            meta_path: Path = self.get_model_meta_file_path(experiment_name, model_name)

            with open(meta_path, encoding="utf-8") as f:
                model = Model.model_validate_json(f.read())

            # save model object
            object_path: Path = self.get_model_object_file_path(
                experiment_name, model.name
            )
            with open(object_path, "rb") as f:
                model.model = joblib.load(f)

            # save missing summary
            summary_path: Path = self.get_missing_summary_path(
                experiment_name, model.name
            )
            if summary_path.exists():
                model.missing_summary = pd.read_parquet(summary_path)

            # save encoders
            encoders_path: Path = self.get_encoders_path(experiment_name, model.name)
            with open(encoders_path, "rb") as f:
                model.encoders = joblib.load(f)

            # save training data
            training_data_path: Path = self.get_training_data_path(
                experiment_name, model.name
            )
            if training_data_path.exists():
                model.training_data = pd.read_parquet(training_data_path)

            return model
        except Exception as e:
            Status.FAILED(
                "Can not load model", self.submodule_obj, error=str(e), traceback=True
            )
            return None

    def delete_experiment(self, experiment_id: UUID) -> bool:
        """
        Permanently deletes an experiment and its associated files by experiment ID.
        Args:
            experiment_id (UUID): The unique identifier of the experiment to delete.
        Returns:
            bool: True if the experiment was successfully deleted, False otherwise.
        Raises:
            NameError: If the experiment with the given ID is not found or its path does not exist.
        Side Effects:
            - Removes the experiment directory and its contents from the filesystem.
            - Updates the internal experiment index and persists the changes.
            - Logs the status of the operation using the Status class.
        """
        try:
            experiment_id = UUID(str(experiment_id))

            experiment_name = next(
                (
                    exp.name
                    for exp in self.experiments
                    if exp.experiment_id == experiment_id
                ),
                None,
            )
            if not experiment_name:
                raise NameError("Experiment not found")

            experiment_path: Path = self.submodule_path.joinpath(
                experiment_name
            ).resolve()
            if not experiment_path.exists():
                raise NameError("Experiment not found")

            shutil.rmtree(experiment_path, ignore_errors=True)

            # Update index
            self.experiments = [
                exp for exp in self.experiments if exp.name != experiment_name
            ]
            self.save_index()

            Status.SUCCESS(
                "Experiment deleted permanently.",
                self.submodule_obj,
                experiment_name=experiment_name,
            )
            return True
        except BaseException as e:
            Status.FAILED(
                "Error deleting experiment",
                self.submodule_obj,
                experiment_name=experiment_name,
                error=e,
            )
            return False
