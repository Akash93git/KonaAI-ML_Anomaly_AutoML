# # Copyright (C) KonaAI - All Rights Reserved
"""This module is used to create the model class"""
from datetime import datetime
from datetime import timezone
from typing import Any
from typing import ClassVar
from typing import Dict
from typing import List
from typing import Optional

import pandas as pd
from intelligence_base.utils.column_mapping import ColumnMapping
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from automl.feature_builder import FeatureBuilder
from automl.ml_params import MLParameters
from automl.numeric_encoder import NumericEncoder
from automl.submodule import Submodule
from automl.text_encoder import TextEncoder

# Commented out to avoid OpenAPI schema issues - using Any instead
# from mlflow.entities.model_registry import RegisteredModel


class ModelMetrics(BaseModel):
    """
    ModelMetrics is a Pydantic model that encapsulates various evaluation metrics for a machine learning model.
    Attributes:
    ----------
        accuracy (float): The accuracy of the model, ranging from 0 to 1.
        balanced_accuracy (float): The balanced accuracy of the model, ranging from 0 to 1.
        roc_auc (float): The ROC AUC (Receiver Operating Characteristic Area Under Curve) of the model, ranging from 0 to 1.
        f1 (float): The F1 score of the model, ranging from 0 to 1.
        precision (float): The precision of the model, ranging from 0 to 1.
        recall (float): The recall of the model, ranging from 0 to 1.
        seconds_to_train (float): The time taken to train the model, in seconds (must be >= 0).
        decision_threshold (float): The decision threshold used by the model, ranging from 0 to 1.
    """

    # define the metrics
    accuracy: float = Field(
        None, title="Accuracy", description="The accuracy of the model", ge=0, le=1
    )
    balanced_accuracy: float = Field(
        None,
        title="Balanced Accuracy",
        description="The balanced accuracy of the model",
        ge=0,
        le=1,
    )
    roc_auc: float = Field(
        None, title="ROC AUC", description="The ROC AUC of the model", ge=0, le=1
    )
    f1: float = Field(
        None, title="F1 Score", description="The F1 score of the model", ge=0, le=1
    )
    precision: float = Field(
        None, title="Precision", description="The precision of the model", ge=0, le=1
    )
    recall: float = Field(
        None, title="Recall", description="The recall of the model", ge=0, le=1
    )
    seconds_to_train: float = Field(
        None,
        title="Time to Train",
        description="The time taken to train the model",
        ge=0,
    )
    decision_threshold: float = Field(
        None,
        title="Decision Threshold",
        description="The decision threshold of the model",
        ge=0,
        le=1,
    )

    def to_dict(self):
        """
        Converts the current object instance into a dictionary representation.

        Returns:
            dict: A dictionary containing all the fields and their values from the object.
        """
        # convert to dynamic dictionary
        return self.model_dump()

    def __str__(self):
        return f"[{', '.join(f'{str(k).upper()}: {float(v)}' for k, v in self.model_dump().items())}]"


class FeatureImportance(BaseModel):
    """
    Represents the importance of a feature in a machine learning model.

    Attributes:
    ----------
        feature_name (str): The name of the feature.
        importance (float): The importance score of the feature. Must be greater than or equal to 0.
        description (Optional[str]): A brief description of the feature.
        type (Optional[str]): The type of the feature. Defaults to "Other".
    """

    model_config = ConfigDict(extra="allow")

    feature_name: str = Field(
        title="Feature Name", description="The name of the feature"
    )
    importance: float = Field(
        title="Feature Importance",
        description="The importance score of the feature",
        ge=0,
    )
    description: Optional[str] = Field(
        None,
        title="Feature Description",
        description="A brief description of the feature",
    )
    type: Optional[str] = Field(
        "Other", title="Feature Type", description="The type of the feature"
    )

    display_name: Optional[str] = Field(
        None, title="Display Name", description="The display name of the feature"
    )
    concern_counts: int = Field(
        0,
        title="Number of Concerns",
        description="The number of concerns associated with the feature",
    )

    no_concern_counts: int = Field(
        0,
        title="Number of No Concerns",
        description="The number of no concerns associated with the feature",
    )
    submodule: Optional[Submodule] = None

    _display_mapping: ClassVar[Dict[str, str]] = (
        None  # Class variable to hold the mapping
    )
    _submodule: ClassVar[Optional[Submodule]] = None

    def __init__(self, submodule: Submodule = None, **data):

        super().__init__(**data)
        if submodule:
            self.display_name = self.get_display_name(submodule)

    def get_display_name(self, sub: Submodule):
        """
        Automatically assigns display name using ColumnMapping.
        """
        if sub != FeatureImportance._submodule:
            FeatureImportance._submodule = sub
            FeatureImportance._display_mapping = (
                None  # Reset mapping if submodule changes
            )

        if not FeatureImportance._display_mapping:
            mapper = ColumnMapping(sub)
            FeatureImportance._display_mapping = (
                mapper.get_col_mappings()
            )  # {display_name: actual_column_name}

        cat_separator = FeatureBuilder.prefix_separator
        current_name, _ = (
            self.feature_name.split(cat_separator, 1)
            if cat_separator in self.feature_name
            else (self.feature_name, "")
        )
        range_separator = NumericEncoder.range_suffix
        current_name, _ = (
            current_name.split(range_separator, 1)
            if range_separator in current_name
            else (current_name, "")
        )
        power_separator = NumericEncoder.power_sign
        current_name, _ = (
            current_name.split(power_separator, 1)
            if power_separator in current_name
            else (current_name, "")
        )

        text_separator = TextEncoder.keyword_separator

        current_name, _ = (
            current_name.split(text_separator, 1)
            if text_separator in current_name
            else (current_name, "")
        )
        if display_name := self._display_mapping.get(
            current_name.lower(), current_name
        ):
            return self.feature_name.replace(current_name, display_name, 1)
        return self.feature_name


class ConfusionMatrix(BaseModel):
    """
    Represents the percentage breakdown of a confusion matrix.

    Attributes:
    ---------
        true_negative_percent (float): The percentage of true negatives (correctly predicted negatives) in the confusion matrix. Must be between 0 and 100.
        false_positive_percent (float): The percentage of false positives (incorrectly predicted positives) in the confusion matrix. Must be between 0 and 100.
        false_negative_percent (float): The percentage of false negatives (incorrectly predicted negatives) in the confusion matrix. Must be between 0 and 100.
        true_positive_percent (float): The percentage of true positives (correctly predicted positives) in the confusion matrix. Must be between 0 and 100.
    """

    true_negative_percent: float = Field(
        title="True Negative Percent",
        description="The percentage of true negatives in the confusion matrix",
        ge=0,
        le=100,
    )
    false_positive_percent: float = Field(
        title="False Positive Percent",
        description="The percentage of false positives in the confusion matrix",
        ge=0,
        le=100,
    )
    false_negative_percent: float = Field(
        title="False Negative Percent",
        description="The percentage of false negatives in the confusion matrix",
        ge=0,
        le=100,
    )
    true_positive_percent: float = Field(
        title="True Positive Percent",
        description="The percentage of true positives in the confusion matrix",
        ge=0,
        le=100,
    )


class Model(BaseModel):
    """
    This class represents a machine learning model and its associated metadata, configuration, and artifacts.
    It is designed to be compatible with Pydantic for data validation and serialization, supporting arbitrary types
    such as numpy arrays and pandas DataFrames.
    Attributes:
    ---------
        name (str): The name of the model.
        created_on (datetime): The date and time when the model was created.
        category (str): The category/type of the model (e.g., classifier, regressor).
        model (Any): The actual model object, which can be any type (MLflow RegisteredModel, sklearn model, etc.).
        metrics (ModelMetrics): The evaluation metrics associated with the model.
        base_shap_value (Optional[float]): The base SHAP value for the model, if available.
        algo_type (Optional[str]): The algorithm type used by the model.
        params (MLParameters): The parameters used to train the model.
        confusion_matrix (np.ndarray): The confusion matrix for the model (not serialized to JSON).
        missing_summary (pd.DataFrame): Summary of missing values in the training data (not serialized to JSON).
        encoders (Dict): Encoders used in the model (not serialized to JSON).
        training_data (pd.DataFrame): The training data used for the model (not serialized to JSON).
    """

    # define model configuration. This is pydantic internal configuration to allow arbitrary types such as numpy arrays
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    # mandatory fields
    name: str = Field(title="Model Name", description="The name of the model")
    created_on: datetime = Field(
        title="Created On",
        description="The date the model was created in UTC",
        default_factory=lambda: datetime.now(timezone.utc),
    )
    model: Optional[Any] = Field(
        default=None, title="Model", description="The model object", exclude=True
    )
    metrics: Optional[ModelMetrics] = Field(
        None, title="Model Metrics", description="The metrics of the model"
    )
    base_shap_value: Optional[float] = Field(
        None,
        title="Base SHAP Value",
        description="The base SHAP value of the model",
    )
    algo_type: Optional[str] = Field(
        None,
        title="Algorithm Type",
        description="The algorithm type of the model",
    )
    params: Optional[MLParameters] = Field(
        None, title="Model Parameters", description="The parameters of the model"
    )
    confusion_matrix: Optional[ConfusionMatrix] = Field(
        None,
        title="Confusion Matrix",
        description="The confusion matrix of the model",
    )
    missing_summary: Optional[pd.DataFrame] = Field(
        None,
        title="Missing Summary",
        description="The missing summary of the model",
        exclude=True,
    )
    encoders: Optional[Dict] = Field(
        None,
        title="Encoders",
        description="The encoders used in the model",
        exclude=True,
    )
    training_data: Optional[pd.DataFrame] = Field(
        None,
        title="Training Data",
        description="The training data used in the model",
        exclude=True,
    )
    feature_importance: Optional[List[FeatureImportance]] = Field(
        None, title="Feature Importance", description="Feature importance objects"
    )
    submodule: Optional[Submodule] = Field(
        None,
        title="Submodule",
        description="The submodule associated with the model",
        exclude=True,
    )

    def __init__(self, name: str, **data):
        super().__init__(name=name, **data)
        self.name = name

    def set_encoders(self, encoder: Dict):
        """
        Sets the encoders for the model.

        Args:
            encoder (Dict): A dictionary containing encoder objects or mappings to be used by the model.

        Returns:
            None
        """
        self.encoders = encoder
