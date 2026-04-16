# # Copyright (C) KonaAI - All Rights Reserved
"""This module is used to explain the prediction for a given transaction ID"""
import json
from datetime import datetime
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import pandas as pd
import shap
from intelligence_base.tools.dask_tools import validate_column
from intelligence_base.utils.global_config import GlobalSettings
from intelligence_base.utils.status import Status
from pandas import Timestamp
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

from automl.classifiers import AlgoType
from automl.feature_encoder import CustomFeatureEncoder
from automl.model import FeatureImportance
from automl.model import Model
from automl.model_tracker import ModelTracker
from automl.prediction_pipeline import PredictionPipeline
from automl.submodule import Submodule
from automl.utils import config

# --- SHAP XGBoost base_score hotfix monkey patch ---
import shap.explainers._tree as shap_tree

try:
    import shap.explainers.other._ubjson as _shap_ubjson
    _orig_decode_ubjson = _shap_ubjson.decode_ubjson_buffer

    def _patched_decode_ubjson_buffer(fp):
        jmodel = _orig_decode_ubjson(fp)
        try:
            learner = jmodel.get("learner")
            if learner and isinstance(learner, dict):
                lmp = learner.get("learner_model_param")
                if lmp and isinstance(lmp, dict):
                    bs = lmp.get("base_score")
                    if isinstance(bs, str) and bs.startswith("[") and bs.endswith("]"):
                        cleaned = bs.strip("[]").strip()
                        try:
                            lmp["base_score"] = float(cleaned)
                        except Exception:
                            pass
                    nc = lmp.get("num_class")
                    if isinstance(nc, str) and nc.startswith("[") and nc.endswith("]"):
                        try:
                            lmp["num_class"] = int(nc.strip("[]").strip())
                        except Exception:
                            pass
        except Exception:
            pass
        return jmodel

    _shap_ubjson.decode_ubjson_buffer = _patched_decode_ubjson_buffer
except Exception:
    pass
else:
    # Also ensure the symbol imported into shap.explainers._tree is replaced
    try:
        shap_tree.decode_ubjson_buffer = _patched_decode_ubjson_buffer
    except Exception:
        pass

_orig_xgb_loader_init = shap_tree.XGBTreeModelLoader.__init__

def _patched_xgb_loader_init(self, model):
    # Fix the model configuration before the original __init__ processes it
    try:
        # If the model is a string (JSON config), fix the base_score and num_class
        if isinstance(model, str):
            import json
            config = json.loads(model)
            # Navigate to the learner_model_param
            if "learner" in config and "learner_model_param" in config["learner"]:
                lmp = config["learner"]["learner_model_param"]
                
                # Fix base_score
                bs = lmp.get("base_score")
                if isinstance(bs, str) and bs.startswith("["):
                    cleaned = bs.strip("[]").strip()
                    try:
                        # Convert to float (handles scientific notation automatically)
                        lmp["base_score"] = float(cleaned)
                    except (ValueError, TypeError):
                        pass
                
                # Fix num_class
                nc = lmp.get("num_class")
                if isinstance(nc, str) and nc.startswith("["):
                    cleaned = nc.strip("[]").strip()
                    try:
                        lmp["num_class"] = int(cleaned)
                    except (ValueError, TypeError):
                        pass
                
                model = json.dumps(config)
    except Exception:
        pass
    
    # Now call the original __init__ with the potentially fixed model
    # Now call the original __init__ with the potentially fixed model
    try:
        _orig_xgb_loader_init(self, model)
    except ValueError as e:
        # Handle cases where SHAP failed converting base_score (e.g. "[9.650924E-2]")
        msg = str(e)
        if "could not convert string to float" in msg or "base_score" in msg:
            try:
                import xgboost as xgb

                # Try to rebuild a Booster from the model's JSON config with corrected types
                if hasattr(model, "save_config"):
                    try:
                        cfg = json.loads(model.save_config())
                    except Exception:
                        cfg = None
                    if cfg and "learner" in cfg and "learner_model_param" in cfg["learner"]:
                        lmp = cfg["learner"]["learner_model_param"]
                        bs = lmp.get("base_score")
                        if isinstance(bs, str) and bs.startswith("["):
                            cleaned = bs.strip("[]").strip()
                            try:
                                lmp["base_score"] = float(cleaned)
                            except Exception:
                                pass
                        nc = lmp.get("num_class")
                        if isinstance(nc, str) and nc.startswith("["):
                            cleaned = nc.strip("[]").strip()
                            try:
                                lmp["num_class"] = int(cleaned)
                            except Exception:
                                pass

                        # create a fresh Booster and load corrected config
                        try:
                            tmp = xgb.Booster()
                            tmp.load_config(json.dumps(cfg))
                            _orig_xgb_loader_init(self, tmp)
                            return
                        except Exception:
                            pass
            except Exception:
                pass
        # re-raise original error if recovery failed
        raise

    # After original init, ensure base_score is a float
    try:
        if hasattr(self, 'base_score') and isinstance(self.base_score, str):
            if self.base_score.startswith("["):
                self.base_score = self.base_score.strip("[]").strip()
            self.base_score = float(self.base_score)
    except Exception:
        pass

shap_tree.XGBTreeModelLoader.__init__ = _patched_xgb_loader_init
# --- end monkey patch ---



class ExplainedFeature(BaseModel):
    """
    Feature is a class that represents a feature in the model.
    Attributes:
    ----------
        name (str): The name of the feature (display name for UI/API).
        description (str): The description of the feature.
    """

    name: str = Field(None, description="Name of the feature")
    description: str = Field(None, description="Description of the feature")
    contribution_percent: float = Field(None, description="Importance of the feature")
    value: Union[str, float, bool] = Field(None, description="Value of the feature")
    concern_counts: int = Field(None, description="Number of concern predictions")
    no_concern_counts: int = Field(None, description="Number of no-concern predictions")


class ExplainationOutput(BaseModel):
    """
    ExplainationOutput
    This class represents the output of an explanation process for a machine learning model's prediction.
    It contains detailed information about the prediction, the model, and the features used in the explanation.      Attributes:
    -----------
        transaction_id (str): Transaction ID for which the prediction is to be explained.
        transaction_id_field_name (str): Name of the field used as the transaction ID in the database.
        model_name (str): Name of the model used for prediction.
        experiment_name (str): Name of the experiment associated with the model.
        is_model_active (bool): Indicates if the predictor model is currently active.
        amount_value (float): Amount associated with the transaction.
        amount_field_name (str): Name of the field used for the amount in the database.
        prediction_date (datetime): Date of the prediction in ISO format.
        predicted_concern (bool): Indicates if the prediction is a concern.
        prediction_probability (float): Probability of the prediction.
        decision_threshold (float): Decision threshold of the model.
        features (List[ExplainedFeature]): List of features and their explanations.
        error (str): Error message if any issue occurs during the process.
    Config:
        model_config (ConfigDict): Custom configuration for JSON encoding, particularly for datetime objects.
    """

    # custom config
    model_config = ConfigDict(
        json_encoders={
            datetime: lambda v: v.isoformat() if isinstance(v, datetime) else None,
        },
    )

    transaction_id: str = Field(
        None, description="Transaction ID for which the prediction is to be explained"
    )
    transaction_id_field_name: str = Field(
        None, description="Name of the field used as the transaction ID in the database"
    )
    model_name: str = Field(None, description="Name of the model used for prediction")
    experiment_name: str = Field(
        None, description="Name of the experiment associated with the model"
    )
    is_model_active: bool = Field(
        None, description="Indicates if the predictor model is currently active"
    )
    amount_value: float = Field(
        None, description="Amount associated with the transaction"
    )
    amount_field_name: str = Field(
        None, description="Name of the field used for the amount in the database"
    )
    prediction_date: datetime = Field(
        None, description="Date of the prediction in ISO format"
    )
    predicted_concern: bool = Field(
        None, description="Indicates if the prediction is a concern"
    )
    prediction_probability: float = Field(
        None, description="Probability of the prediction"
    )
    decision_threshold: float = Field(
        None, description="Decision threshold of the model"
    )
    features: List[ExplainedFeature] = Field(
        None, description="List of features and their explanations"
    )
    error: str = Field(
        None, description="Error message if any issue occurs during the process"
    )


class PredictionExplainer:
    """
    PredictionExplainer is a class that provides explanations for predictions made by a machine learning model.
    Attributes:
    ---------
        submodule_obj (Submodule): An object representing the submodule.
        transaction_id (str): The transaction ID for which the prediction explanation is to be generated.
    """

    def __init__(self, submodule_obj: Submodule, transaction_id: str) -> None:
        """This function initializes the class"""
        self.submodule_obj = submodule_obj
        self.transaction_id = transaction_id

    def explain(self) -> Optional[ExplainationOutput]:
        """
        Provides an explanation for the prediction using the explainer data.

        Returns:
            Optional[ExplainationOutput]: The explanation output if successful,
            otherwise None in case of an error.

        Raises:
            Exception: Captures and logs any exception that occurs during the
            explanation process, marking the status as FAILED.
        """
        try:
            return self._get_explainer_data()
        except Exception as e:
            Status.FAILED(
                "Failed to explain the prediction",
                self.submodule_obj,
                transaction_id=self.transaction_id,
                error=str(e),
                traceback=True,
            )
            return None

    def _sanitize_xgb_booster(self, estimator):
        """
        Fix malformed XGBoost booster config (base_score like "[0.1]")
        so SHAP can load it.
        """
        try:
            if not hasattr(estimator, "get_booster"):
                return estimator

            booster = estimator.get_booster()
            cfg = json.loads(booster.save_config())

            # Fix base_score in the config
            bs = cfg.get("learner", {}).get("learner_model_param", {}).get("base_score")
            if isinstance(bs, str):
                if bs.startswith("[") and bs.endswith("]"):
                    cleaned = bs.strip("[]").strip()
                    try:
                        # Convert to float (handles scientific notation automatically)
                        bs_float = float(cleaned)
                        cfg["learner"]["learner_model_param"]["base_score"] = bs_float
                        
                        # Also fix num_class if it exists and has brackets
                        num_class = cfg.get("learner", {}).get("learner_model_param", {}).get("num_class")
                        if isinstance(num_class, str) and num_class.startswith("[") and num_class.endswith("]"):
                            nc_cleaned = num_class.strip("[]").strip()
                            try:
                                cfg["learner"]["learner_model_param"]["num_class"] = int(nc_cleaned)
                            except (ValueError, TypeError):
                                pass
                        
                        booster.load_config(json.dumps(cfg))

                        Status.INFO(
                            f"Sanitized XGB base_score from {bs} → {bs_float}",
                            self.submodule_obj,
                            transaction_id=self.transaction_id,
                        )
                    except (ValueError, TypeError) as e:
                        Status.WARNING(
                            f"Failed to convert base_score: {e}",
                            self.submodule_obj,
                            transaction_id=self.transaction_id,
                        )

        except Exception as e:
            Status.WARNING(
                f"Booster sanitize failed: {e}",
                self.submodule_obj,
                transaction_id=self.transaction_id,
            )
        return estimator
    
    def _get_explainer_data(self) -> ExplainationOutput:
        output = ExplainationOutput()
        output.transaction_id = self.transaction_id
        output.transaction_id_field_name = config.get("DATA", "INDEX")

        data = self._get_transaction_data()
        # read only 1 row of data from parquet file that matches the transaction ID
        if data is None or len(data) == 0:
            return self._handle_explanation_error(
                "No data found for the given transaction ID.", output
            )

        if len(data) > 1:
            return self._handle_explanation_error(
                "Multiple transactions for given transaction id found.", output
            )
        Status.INFO(
            "Features data loaded for AutoML explaination",
            self.submodule_obj,
            transaction_id=self.transaction_id,
        )

        # get the transaction ID field name
        transaction_id_field = config.get("DATA", "INDEX")
        transaction_id_field = validate_column(transaction_id_field, data)

        # now its safe to convert to a single row of data
        data_series: pd.Series = data.iloc[0]
        # get the transaction ID
        output.transaction_id = int(data_series[transaction_id_field])
        output.transaction_id_field_name = transaction_id_field
        # get the model
        model_col = config.get("OUTPUT", "Model_Column")
        model_name = data_series[model_col]
        output.model_name = model_name
        output.is_model_active = self.submodule_obj.active_model == model_name

        mt = ModelTracker(submodule_obj=self.submodule_obj)
        model: Model = mt.get_model_by_name(model_name)
        # can compute display names correctly
        if getattr(model, "submodule", None) is None:
            model.submodule = self.submodule_obj
            Status.INFO(
                f"PredictionExplainer: model.submodule set to {self.submodule_obj} "
                f"for model {model_name}"
            )
        # Trigger feature_importance (this will populate display_name internally)
        _ = model.feature_importance

        fi_count_map = {
            fi.feature_name: {
                "concern": fi.concern_counts,
                "no_concern": fi.no_concern_counts,
            }
            for fi in model.feature_importance
        }

        if model.training_data is None or len(model.training_data) == 0:
            return self._handle_explanation_error(
                "Older models do not support explanations. Train a new model to get explanations.",
                output,
            )
        # get the metadata
        experiment_col = config.get("OUTPUT", "EXPERIMENT_NAME_COLUMN")
        date_col = config.get("OUTPUT", "Date_Column")
        prediction_col = config.get("OUTPUT", "Prediction_Column")
        prediction_prob_col = config.get("OUTPUT", "Prediction_Probability_Column")

        output.experiment_name = data_series[experiment_col]
        # get the prediction conclusion
        output.predicted_concern = bool(data_series[prediction_col])

        predicted_date: Timestamp = pd.to_datetime(data_series[date_col])
        output.prediction_date = (
            predicted_date.to_pydatetime() if predicted_date else None
        )
        # get the amount value
        amount_column, amount_value = self._get_amount_info()
        output.amount_value = amount_value or None
        output.amount_field_name = amount_column
        Status.INFO(
            "Model loaded for AutoML explaination",
            self.submodule_obj,
            transaction_id=self.transaction_id,
        )
        output.decision_threshold = float(model.metrics.decision_threshold)

        # get prediction probability
        output.prediction_probability = float(data_series[prediction_prob_col])
        if output.prediction_probability == 0 or output.prediction_probability is None:
            return self._handle_explanation_error(
                "No contributing features because the prediction probability is 0",
                output,
            )
        # get the feature explanations
        features_explaination = self._explain_transaction(
            model, data, output.prediction_probability, model.training_data
        )
        if features_explaination is None or len(features_explaination) == 0:
            return self._handle_explanation_error(
                "No contributing features found.", output
            )
        # generate values for features explaination
        features_explaination = self._generate_values(
            features_explaination, data, model, amount_value
        )
        Status.INFO(
            "Explaination ready for AutoML explaination",
            self.submodule_obj,
            transaction_id=self.transaction_id,
        )
        # create features list (use Display_Name when present)
        features: List[ExplainedFeature] = []
        for feature in features_explaination.to_dict(orient="records"):
            feature_name = feature["Feature"]
            display_name = feature.get("Display_Name") or feature_name
            counts = fi_count_map.get(
                feature_name, {"concern": 0, "no_concern": 0}
            )

            features.append(
                ExplainedFeature(
                    name=display_name,
                    description=feature.get("Description"),
                    contribution_percent=float(feature["Contribution_Percent"]),
                    value=feature.get("Value"),
                    concern_counts=counts["concern"],
                    no_concern_counts=counts["no_concern"],
                )
            )

        output.features = features
        return output

    def _handle_explanation_error(self, error: str, output: ExplainationOutput):
        output.error = error
        Status.WARNING(error, self.submodule_obj, transaction_id=self.transaction_id)
        return output

    def _explain_transaction(
        self,
        model: Model,
        data: pd.DataFrame,
        prediction_prob_value: float,
        training_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate SHAP (SHapley Additive exPlanations) values to explain the predictions of a given model on a transaction.
        Parameters:
        -----------
        model : Model
            The trained model object containing the estimator and feature importance.
        data : pd.DataFrame
            The input data for which predictions are made.
        prediction_prob_value : float
            The predicted probability value for the transaction.
        training_data : pd.DataFrame
            The training data used to fit the model, required for certain types of SHAP explainers.
        Returns:
        --------
        pd.DataFrame
            A DataFrame containing the feature contributions with their respective percentages and descriptions.
        Raises:
        -------
        RuntimeError
            If the explainer cannot be created for the given model type.
        Notes:
        ------
        - Supports TREE, LINEAR, and KERNEL algorithm types for SHAP explainers.
        - Filters out features with zero contribution.
        - Logs the creation of the explainer and feature contributions.
        """

        if model.algo_type == AlgoType.NEURAL_NETWORK.value:
            base_estimator = model.model
        else:
            base_estimator = model.model.estimator_

        features: List[FeatureImportance] = model.feature_importance
        feature_names = [feature.feature_name for feature in features]

        explainer = None
        shap_values = None
        if model.algo_type == AlgoType.TREE.value:
            
            # detect XGBoost specifically
            if hasattr(base_estimator, "get_booster"):
                self._sanitize_xgb_booster(base_estimator)
                booster = base_estimator.get_booster()

                Status.INFO(
                    "Using XGBoost Booster directly for SHAP",
                    self.submodule_obj,
                    transaction_id=self.transaction_id,
                )

                explainer = shap.TreeExplainer(booster)

            else:
                # other models
                explainer = shap.TreeExplainer(base_estimator)
            shap_values = explainer.shap_values(
                data[feature_names], check_additivity=False
            )
        elif model.algo_type == AlgoType.LINEAR.value:
            explainer = shap.LinearExplainer(
                base_estimator, training_data[feature_names]
            )
            shap_values = explainer.shap_values(data[feature_names])
        elif model.algo_type == AlgoType.KERNEL.value:
            # reduce the number of background data points to 100 or the number of training data points
            bg_data = shap.kmeans(
                training_data[feature_names], min(100, len(training_data))
            )
            explainer = shap.KernelExplainer(base_estimator.predict, bg_data)
            shap_values = explainer.shap_values(data[feature_names])
        elif model.algo_type == AlgoType.NEURAL_NETWORK.value:
            
            import torch
            nn_clf = base_estimator
            bg_size = min(100, len(training_data))
            bg_scaled = nn_clf.scaler.transform(
                training_data[feature_names].head(bg_size).values
            )
            background = torch.tensor(bg_scaled, dtype=torch.float32)
            input_scaled = nn_clf.scaler.transform(data[feature_names].values)
            input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
            nn_clf.model.eval()
            explainer = shap.DeepExplainer(nn_clf.model, background)
            shap_values_list = explainer.shap_values(input_tensor, check_additivity=False)
            # shap_values_list may be [class_0_values, class_1_values] or a single array
            # (when the model has a single sigmoid output). Use class 1 if available, else class 0.
            if isinstance(shap_values_list, list) and len(shap_values_list) > 1:
                shap_values = np.array(shap_values_list[1])
            elif isinstance(shap_values_list, list):
                shap_values = np.array(shap_values_list[0])
            else:
                shap_values = np.array(shap_values_list)
            if shap_values.ndim == 1:
                shap_values = shap_values[np.newaxis, :]

        if explainer is None:
            raise RuntimeError("Can not create explainer")
        Status.INFO(
            "Explainer created for AutoML explaination",
            self.submodule_obj,
            transaction_id=self.transaction_id,
        )

        # if shap values are of shape (1, len(feature_names), 2) then we need to convert it to (1, len(feature_names))
        if shap_values.shape == (1, len(feature_names), 2):
            shap_values = shap_values[0, :, 1]
            shap_values = shap_values[np.newaxis, :]

        # create feature contributions
        total_shap_value = np.sum(abs(shap_values[0]))
        if total_shap_value == 0:
            raise RuntimeError("No contributing features found.")

        contributions = {}
        for i, feature_name in enumerate(feature_names):
            cont_value = (
                shap_values[0][i] * prediction_prob_value * 100 / total_shap_value
            )
            contributions[feature_name] = round(cont_value, 2)

        con_df = (
            pd.Series(contributions)
            .reset_index(drop=False, name="Contribution_Percent")
            .sort_values(ascending=True, by="Contribution_Percent")
        )

        con_df = con_df.rename(columns={"index": "Feature"})

        # remove all zero contributions
        con_df = con_df[con_df["Contribution_Percent"] != 0]
        # assign description to features
        con_df["Description"] = con_df["Feature"].apply(
            lambda x: next(
                (
                    feature.description
                    for feature in features
                    if feature.feature_name == x
                ),
                None,
            )
        )
        # map display names
        fi_display_map = {
            f.feature_name: (getattr(f, "display_name", None) or f.feature_name)
            for f in features
        }
        con_df["Display_Name"] = (
            con_df["Feature"].map(fi_display_map).fillna(con_df["Feature"])
        )

        Status.INFO(
            "Feature contributions created for AutoML explaination",
            self.submodule_obj,
            transaction_id=self.transaction_id,
        )
        return con_df

    def _generate_values(
        self,
        features_explaination: pd.DataFrame,
        data: pd.DataFrame,
        model: Model,
        amount: float,
    ) -> pd.DataFrame:
        """
        Generate a DataFrame with feature explanations and their corresponding values.
        This method captures the actual values of features from the provided data,
        merges them with the feature explanations, and processes the values based on
        whether they are categorical, or numeric.
        Args:
            features_explaination (pd.DataFrame): DataFrame containing feature explanations.
            data (pd.DataFrame): DataFrame containing the actual data.
            model (Model): The model object containing encoders and transformers.
            amount (float): The amount value to be used for updating numeric feature values.
        Returns:
            pd.DataFrame: DataFrame with updated feature explanations and their corresponding values.
        """
        # capture actual values of features
        actual_values: pd.Series = data[features_explaination["Feature"]].iloc[0]
        actual_values.index.name = "Feature"
        actual_values = actual_values.reset_index(drop=False, name="Value")

        # merge features_explaination with actual values
        features_explaination = features_explaination.merge(
            actual_values, on="Feature", how="left"
        )
        # categorical columns
        encoders: CustomFeatureEncoder = model.encoders
        categorical_columns = (
            {col.lower() for col in encoders.onehot_encoder.get_feature_names_out()}
            if encoders.onehot_encoder is not None
            else set()
        )
        # assign boolean value for categorical columns
        features_explaination["Value"] = features_explaination[
            ["Feature", "Value"]
        ].apply(
            lambda x: (
                bool(x["Value"])
                if x["Feature"].lower() in categorical_columns
                else x["Value"]
            ),
            axis=1,
        )

        # update actual value for amount column
        numeric_encoder = encoders.numeric_encoder
        if numeric_encoder is not None:
            features_explaination["Value"] = features_explaination[
                ["Feature", "Value"]
            ].apply(
                lambda x: numeric_encoder.get_polynomial_value(amount, x["Feature"])
                or x["Value"],
                axis=1,
            )

        return features_explaination

    def _get_transaction_data(self) -> pd.DataFrame:
        """
        Retrieves transaction data from the database based on the transaction ID.
        This method constructs a table name using the module and submodule information,
        retrieves the transaction ID field from the configuration, and then downloads
        the corresponding data from the database. The data is read from a parquet file
        and returned as a pandas DataFrame.
        Returns:
            pd.DataFrame: The transaction data as a pandas DataFrame.
        """
        # read explainer data
        table_name = PredictionPipeline(self.submodule_obj).prediction_table
        transaction_id_field = config.get("DATA", "INDEX")

        # download predictions data
        instance = GlobalSettings().instance_by_id(self.submodule_obj.instance_id)
        if not instance:
            Status.FAILED("Instance not found", self.submodule_obj)
            return pd.DataFrame()
        instance_db = instance.settings.projectdb

        # read only 1 row of data from table to validate the transaction ID field
        query = f"SELECT * FROM {table_name} WHERE {transaction_id_field} = {self.transaction_id}"
        dff = instance_db.download_table_or_query(query=query)
        if dff is None or len(dff) == 0:
            Status.FAILED(
                "Error in downloading data or no data found for the given transaction ID",
                self.submodule_obj,
            )
            return pd.DataFrame()

        return dff.compute()

    def _get_amount_info(self) -> Tuple[str, float]:
        # sourcery skip: extract-method
        """
        Retrieves the amount information for a specific transaction.
        This method fetches the amount column and its value from the database
        based on the transaction ID. It uses the configuration settings to
        determine the transaction ID field and establishes a connection to
        the database using the DBHandler class.
        Returns:
            Tuple[str, float]: A tuple containing the name of the amount column
            and the amount value. If the amount column or table name is not found,
            or if the query does not return any data, it returns (None, None).
        """
        transaction_id_field = config.get("DATA", "INDEX")

        instance_db = GlobalSettings.instance_by_id(
            self.submodule_obj.instance_id
        ).settings.projectdb

        if amount_column := self.submodule_obj.get_amount_column():
            if table_name := self.submodule_obj.get_data_table_name():
                query = f"SELECT {amount_column} FROM {table_name} WHERE {transaction_id_field} = {self.transaction_id}"
                dff = instance_db.download_table_or_query(query=query)
                if dff is None or len(dff) == 0:
                    return None, None

                amount_data = dff.compute()
                raw_value = amount_data[amount_column].iloc[0]
                if raw_value is None:
                    return None, None
                amount_value = float(raw_value)

                return amount_column, amount_value

        return None, None
