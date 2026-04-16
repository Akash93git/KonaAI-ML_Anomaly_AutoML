# # Copyright (C) KonaAI - All Rights Reserved
"""This module contains the code for classifiers."""
import copy
import logging
import secrets
import sys
import time
import warnings
from enum import Enum
from typing import Any
from typing import Dict
from typing import List
from typing import Self
from typing import Tuple

import dask.dataframe as dd
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from intelligence_base.utils.status import Status
from sklearn.base import BaseEstimator
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import make_scorer
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm
from xgboost import XGBClassifier
from captum.attr import ShapleyValueSampling
import torch
from automl.model import ConfusionMatrix
from automl.model import FeatureImportance
from automl.model import Model
from automl.model import ModelMetrics
from automl.splitter import split_train_test
from automl.submodule import Submodule
from automl.nureal_network import NeuralNetworkClassifier

# import classifiers

# change lightgbm logging to error only
lgb_logger = logging.getLogger("lightgbm")
lgb_logger.setLevel(logging.CRITICAL)

# change optuna logging to error only
optuna_logger = logging.getLogger("optuna")
optuna_logger.setLevel(logging.ERROR)


# ignore lightgbm warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


class AlgoType(Enum):
    """
    Enumeration of supported classifier algorithm types.
    Attributes:
    ----------
        TREE (str): Represents tree-based algorithms (e.g., decision trees, random forests).
        LINEAR (str): Represents linear algorithms (e.g., logistic regression, linear SVM).
        KERNEL (str): Represents kernel-based algorithms (e.g., SVM with RBF kernel).
        NEURAL_NETWORK (str): Represents neural network algorithms.
    """

    TREE = "tree"
    LINEAR = "linear"
    KERNEL = "kernel"
    NEURAL_NETWORK = "neural_network"


class CustomClassifier(BaseEstimator):
    """
    Custom classifier class.
    Attributes:
    ----------
        name (str): The name of the classifier.
        model: The classifier model.
        feature_importance_property (str): The property for feature importance.
    """

    name: str
    model: None
    feature_importance_property: str
    params: Dict = {}  # hyperparameters
    n_trials: int = 150  # number of trials for hyperparameter tuning
    algo_type: AlgoType = None

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        name,
        model,
        feature_importance_property,
        params=None,
        n_trials=150,
        algo_type=None,
    ):
        if params is None:
            params = {}
        self.name = name
        self.model = model
        self.feature_importance_property = feature_importance_property
        self.params = params
        self.n_trials = n_trials
        self.algo_type = algo_type
        
    @staticmethod
    def compute_nn_feature_importance(nn_classifier, X_sample, feature_names):
        """
        Compute feature importances for a NeuralNetworkClassifier using Shapley Value Sampling.
        Args:
            nn_classifier (NeuralNetworkClassifier): The trained NN classifier (with scaler).
            X_sample (np.ndarray or pd.DataFrame): Raw (unscaled) input features.
            feature_names (list): List of feature names.
        Returns:
            dict: Mapping of feature name -> mean absolute SHAP importance.
        """
        # Scale input using the classifier's fitted scaler
        X_scaled = nn_classifier.scaler.transform(X_sample)

        nn_classifier.model.eval()

        inputs = torch.tensor(X_scaled, dtype=torch.float32)

        # SHAP using Shapley Value Sampling
        shap_explainer = ShapleyValueSampling(nn_classifier.model)

        shap_values = shap_explainer.attribute(inputs, target=1)

        importance = torch.mean(torch.abs(shap_values), dim=0).detach().numpy()

        return dict(zip(feature_names, importance))

    def get_feature_importance(
        self, X_train: dd.DataFrame, submodule: Submodule
    ) -> List[FeatureImportance]:
        """
        Extract feature importances from the trained model and convert them to FeatureImportance objects.
        This method retrieves feature importance values from the model if available (either from
        'coef_' for linear models or 'feature_importances_' for tree-based models), takes their
        absolute values, and maps them to feature names from the input DataFrame.
        Args:
            X_train (dd.DataFrame): The training feature DataFrame whose columns are used to map
                                    importance values to feature names.
            submodule (Submodule): The submodule object associated with these features, used for
                                   tracking and organization purposes.
        Returns:
            List[FeatureImportance]: A list of FeatureImportance objects, each containing:
                                     - feature_name: The name of the feature
                                     - importance: The absolute importance value (rounded to 4 decimals)
                                     - description: Empty string (placeholder)
                                     - type: Empty string (placeholder)
                                     - submodule: The provided submodule
                                     - display_name: Empty string (placeholder)
                                     Returns an empty list if the model lacks importance attributes
                                     or if feature/importance length mismatch occurs.
        Note:
            Feature importances are NOT sorted to preserve the original feature order,
            as changes in order can cause errors during prediction pipeline execution.
        """
        importances = []

        # -----------------------------
        # NEURAL NETWORK SHAP
        # -----------------------------
        if isinstance(self.model, NeuralNetworkClassifier):
            try:
                # convert dask -> pandas if needed
                X_sample = X_train.compute() if hasattr(X_train, "compute") else X_train

                feature_map = CustomClassifier.compute_nn_feature_importance(
                    self.model,
                    X_sample.values,
                    list(X_sample.columns),
                )

                for name, importance in feature_map.items():
                    importances.append(
                        FeatureImportance(
                            feature_name=name,
                            importance=round(float(importance), 4),
                            description="",
                            type="",
                            submodule=submodule,
                            display_name="",
                        )
                    )

            except Exception as e:
                Status.WARNING("Failed to compute NN feature importance", error=e)

            return importances

        # -----------------------------
        # SKLEARN MODELS
        # -----------------------------
        if self.feature_importance_property and hasattr(self.model, self.feature_importance_property):

            if self.feature_importance_property == "coef_":
                __importances = [abs(item) for item in self.model.coef_[0]]
            elif self.feature_importance_property == "feature_importances_":
                __importances = [abs(item) for item in self.model.feature_importances_]
            else:
                __importances = []

            if len(X_train.columns) != len(__importances):
                Status.INVALID_INPUT("Length of features and importances is not same")
                return []

            # NOTE: Do not sort the importances as it will change the order of features,
            # when we are using the feature_importance in the prediction pipeline,
            # if the order of features is changed, it will cause an error.
            _importances = {f: round(float(i), 4) for f, i in zip(X_train.columns, __importances)}

            for name, importance in _importances.items():
                importances.append(
                    FeatureImportance(
                        feature_name=name,
                        importance=importance,
                        description="",
                        type="",
                        submodule=submodule,
                        display_name="",
                    )
                )

        return importances

    def fit(self, X: dd.DataFrame, y: dd.Series) -> Self:
        """This function fits the model"""
        # tune the decision threshold
        self.model = self.model.fit(X, y)
        return self


class BinaryRiskClassifier:
    """
    This class provides an automated framework for training, tuning, and evaluating multiple binary classification models. It supports hyperparameter optimization, decision threshold tuning, and model selection based on cross-validation metrics.
    Attributes:
    ----------
        name_prefix (str): Prefix for naming trained models.
        random_state (int): Random seed for reproducibility.
        test_size (float): Proportion of the dataset to include in the test split.
        n_splits (int): Number of cross-validation splits.
        synthentic_data (bool): Whether to use synthetic data for training.
        verbose (bool): Verbosity flag for logging.
    Properties:
        _classifiers (List[CustomClassifier]): List of supported classifiers with their configurations.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        name_prefix: str,
        submodule: Submodule,
        random_state=42,
        test_size=0.2,
        n_splits=5,
        synthentic_data=False,
        verbose=True,
    ):
        self.name_prefix = name_prefix
        self.verbose = verbose
        self.random_state = random_state
        self.test_size = test_size
        self.n_splits = n_splits
        self.synthentic_data = synthentic_data
        self.submodule = submodule

    @property
    def _classifiers(self) -> List[CustomClassifier]:
        return [
            CustomClassifier(
                name="Logistic Regression",
                model=LogisticRegression(random_state=self.random_state),
                feature_importance_property="coef_",
                params={
                    "C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
                    "penalty": [
                        "l1",
                        "l2",
                    ],
                    "solver": ["liblinear"],
                },
                n_trials=50,
                algo_type=AlgoType.LINEAR,
            ),
            CustomClassifier(
                name="Decision Tree",
                model=DecisionTreeClassifier(random_state=self.random_state),
                feature_importance_property="feature_importances_",
                params={
                    "max_depth": [3, 5, 7, 9, 11, 13],
                    "min_samples_split": [2, 4, 6, 8, 10],
                    "min_samples_leaf": [1, 2, 4, 6, 8],
                },
                n_trials=100,
                algo_type=AlgoType.TREE,
            ),
            CustomClassifier(
                name="Random Forest",
                model=RandomForestClassifier(random_state=self.random_state),
                feature_importance_property="feature_importances_",
                params={
                    "n_estimators": [50, 100, 200, 300, 400, 500],
                    "max_depth": [3, 5, 7, 9, 11, 13],
                    "min_samples_split": [2, 4, 6, 8, 10],
                    "min_samples_leaf": [1, 2, 4, 6, 8],
                },
                n_trials=150,
                algo_type=AlgoType.TREE,
            ),
            CustomClassifier(
                name="XGBoost",
                model=XGBClassifier(random_state=self.random_state),
                feature_importance_property="feature_importances_",
                params={
                    "n_estimators": [50, 100, 200, 300, 400, 500],
                    "max_depth": [3, 5, 7, 9, 11, 13],
                    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
                    "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bylevel": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bynode": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                },
                n_trials=150,
                algo_type=AlgoType.TREE,
            ),
            CustomClassifier(
                name="LightGBM",
                model=lgb.LGBMClassifier(random_state=self.random_state, verbose=-1),
                feature_importance_property="feature_importances_",
                params={
                    "n_estimators": [50, 100, 200, 300, 400, 500],
                    "max_depth": [3, 5, 7, 9, 11, 13],
                    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
                    "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bylevel": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bynode": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                },
                n_trials=150,
                algo_type=AlgoType.TREE,
            ),
            CustomClassifier(
                name="AdaBoost",
                model=AdaBoostClassifier(random_state=self.random_state),
                feature_importance_property="feature_importances_",
                params={
                    "n_estimators": [50, 100, 200, 300, 400, 500],
                    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
                },
                n_trials=100,
                algo_type=AlgoType.KERNEL,
            ),
            CustomClassifier(
                name="Gradient Boosting",
                model=GradientBoostingClassifier(random_state=self.random_state),
                feature_importance_property="feature_importances_",
                params={
                    "n_estimators": [50, 100, 200, 300, 400, 500],
                    "max_depth": [3, 5, 7, 9, 11, 13],
                    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
                    "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bylevel": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                    "colsample_bynode": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                },
                n_trials=150,
                algo_type=AlgoType.TREE,
            ),
            CustomClassifier(
                name = "Neural Network",
                model = NeuralNetworkClassifier(),
                feature_importance_property = None,
                params={
                    "num_layers": [1,2,3,4],
                    "hidden_dim": [32,64,128],
                    "activation": ["relu","tanh","leaky_relu"],
                    "normalization": ["none","batch","layer"],
                    "dropout": [True, False],
                    "dropout_rate": [0.1,0.2,0.3,0.4],
                    "lr": [0.0001,0.001,0.01],
                    "batch_size": [16,32,64],
                    "epochs": [10,20,30],
                    },
                    n_trials=50,
                    algo_type=AlgoType.NEURAL_NETWORK,
                            )
        ]

    def tune_hyperparameters(  # pylint: disable=too-many-positional-arguments
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        classifier: CustomClassifier,
    ) -> Tuple[CustomClassifier, float]:
        """
        Tunes the hyperparameters of the given classifier using Optuna and returns the classifier with the best hyperparameters and the tuned decision threshold.
        Args:
        ----
            X_train (pd.DataFrame): Training feature data.
            y_train (pd.Series): Training target data.
            X_test (pd.DataFrame): Testing feature data.
            y_test (pd.Series): Testing target data.
            classifier (CustomClassifier): The classifier to be tuned.
        Returns:
            Tuple[CustomClassifier, float]: The classifier with the best hyperparameters and the tuned decision threshold.
        """
        Status.INFO(f"Tuning hyperparameters for {classifier.name}")

        def objective(trial):
            # set the hyperparameters
            for key, value in classifier.params.items():
                setattr(classifier.model, key, trial.suggest_categorical(key, value))

            # fit the model
            classifier.fit(X_train, y_train)

            # predict
            y_pred = classifier.model.predict(X_test)

            # calculate f1 score
            f1 = f1_score(y_test, y_pred)

            return f1

        # create a study
        study = optuna.create_study(
            direction="maximize", pruner=optuna.pruners.MedianPruner()
        )

        # optimize the study
        study.optimize(
            objective,
            timeout=10 * 60,  # 10 minutes
            n_trials=classifier.n_trials,
            show_progress_bar=False,
            # n_jobs=-1,
        )

        # get the best hyperparameters
        best_params = study.best_params

        # print best f1 score
        Status.INFO(f"F1 score: {study.best_value}")

        # set the hyperparameters
        for key, value in best_params.items():
            setattr(classifier.model, key, value)

        # tune the decision threshold
        # NeuralNetworkClassifier is not compatible with TunedThresholdClassifierCV
        if isinstance(classifier.model, NeuralNetworkClassifier):
            classifier.fit(X_train, y_train)
            threshold = 0.7
        else:
            tuned_clf, threshold = self.tune_decision_threshold(
                classifier.model, X_train, y_train
            )
            classifier.model = tuned_clf

        Status.INFO(f"Decision Threshold: {threshold}")

        return classifier, threshold

    def tune_decision_threshold(
        self, model: Any, X_train: pd.DataFrame, y_train: pd.Series
    ) -> Tuple[Any, float]:
        """
        Tunes the decision threshold of a given model to maximize the precision score.
        Parameters:
        -----------
        model : Any
            The machine learning model to be tuned.
        X_train : pd.DataFrame
            The training data features.
        y_train : pd.Series
            The training data labels.
        Returns:
        --------
        Tuple[Any, float]
            A tuple containing the tuned classifier and the best decision threshold rounded to 3 decimal places.
        """
        Status.INFO("Tuning decision threshold")
        # Create a scorer
        # Our objective is to maximize precision score
        # Originally tried with f1 score, but it decision threshold were very low
        _scorer = make_scorer(precision_score, pos_label=1, zero_division=np.nan)

        # TunedThresholdClassifierCV defaults to cv=5 (StratifiedKFold).
        # Cap cv to the minority class count in the training set so it doesn't
        # raise "n_splits cannot be greater than number of members in each class"
        # when the dataset is small.
        min_class_count = int(pd.Series(y_train).value_counts().min())
        cv = max(2, min(5, min_class_count))

        # Wrap the classifier with TunedThresholdClassifierCV to optimize the threshold for precision
        try:
            tuned_clf = TunedThresholdClassifierCV(model, scoring=_scorer, cv=cv).fit(
                X_train, y_train
            )
            return tuned_clf, round(tuned_clf.best_threshold_, 3)
        except ValueError as e:
            # Happens when the model makes constant predictions (e.g. tiny datasets).
            # Fall back to the plain model with a default threshold of 0.5.
            Status.WARNING(
                f"Threshold tuning skipped — using default threshold 0.5. Reason: {e}"
            )
            return model, 0.5

    def calculate_metrics(self, y_pred: dd.Series, y_test: dd.Series) -> ModelMetrics:
        """This function calculates the metrics"""
        metrics = ModelMetrics()
        metrics.accuracy = round(accuracy_score(y_test, y_pred), 3)
        metrics.balanced_accuracy = round(balanced_accuracy_score(y_test, y_pred), 3)
        metrics.roc_auc = round(roc_auc_score(y_test, y_pred), 3)
        metrics.f1 = round(f1_score(y_test, y_pred), 3)
        metrics.precision = round(precision_score(y_test, y_pred), 3)
        metrics.recall = round(recall_score(y_test, y_pred), 3)
        return metrics

    def train_with_iterations(
        self, X: dd.DataFrame, y: dd.Series, classifier: CustomClassifier
    ) -> Model:
        """
        Train a classifier with multiple iterations using cross-validation.
        Parameters:
        -----------
        X : dd.DataFrame
            The input features for training.
        y : dd.Series
            The target labels for training.
        classifier : CustomClassifier
            The classifier to be trained.
        Returns:
        --------
        Model
            The best model obtained after training with cross-validation.
        Raises:
        -------
        ValueError
            If all the predictions are 0 or if the precision of the current model is less than the best model.
        BaseException
            If any other exception occurs during training, the iteration is skipped.
        """
        start_time = time.perf_counter()
        best_model: Model = None
        for i, split in enumerate(
            split_train_test(
                X,
                y,
                test_size=self.test_size,
                n_splits=self.n_splits,
                synthentic_data=self.synthentic_data,
            )
        ):
            X_train, X_test, y_train, y_test = split

            try:
                Status.INFO(
                    f"Training {classifier.name}", iteration=f"{i+1}/{self.n_splits}"
                )

                # create a copy of the classifier
                clf = copy.deepcopy(classifier)

                # train the model
                trained_clf = clf.fit(X_train, y_train)

                # get feature importance
                feature_importances: List[FeatureImportance] = (
                    trained_clf.get_feature_importance(X_train, self.submodule)
                )

                # hyperparameter tuning
                tuned_clf, decision_threshold = self.tune_hyperparameters(
                    X_train, y_train, X_test, y_test, trained_clf
                )

                # if decision threshold is None or 0, then skip this iteration
                if not decision_threshold:
                    Status.WARNING(f"Invalid decision threshold: {decision_threshold}")
                    continue

                # predict
                y_pred = tuned_clf.model.predict(X_test)

                # check if all the predictions are 0
                if y_pred.sum() == 0:
                    Status.WARNING("All the predictions are 0")
                    continue

                # check if all the predictions are 1
                if y_pred.sum() == len(y_pred):
                    Status.WARNING("All the predictions are 1")
                    continue

                # calculate metrics
                metrics = self.calculate_metrics(y_pred, y_test)

                # check if f1 score is 0, underfitting
                if metrics.f1 in [0, 1]:
                    Status.WARNING(f"Unacceptable F1 score: {metrics.f1}")
                    continue

                metrics.decision_threshold = decision_threshold

                # if previous model is not None, then compare the metrics
                best_precision = best_model.metrics.precision if best_model else 0
                if (
                    best_model
                    and best_precision > metrics.precision
                    and best_precision != 1.0
                ):
                    Status.WARNING(
                        f"Precision {metrics.precision} is less than the best model: {best_precision}"
                    )
                    continue

                # if previous model is not None, then compare the metrics
                best_f1 = best_model.metrics.f1 if best_model else 0
                if (
                    best_model
                    and best_precision == metrics.precision
                    and best_f1 > metrics.f1
                    and best_f1 != 1.0
                ):
                    Status.WARNING(
                        f"Precision is same as best model. F1 score {metrics.f1} is less than the best model: {best_f1}"
                    )
                    continue

                # store model
                unique_name = f"{tuned_clf.name}_{secrets.randbelow(100000):05d}"
                model = Model(
                    name=unique_name,
                    category="classifier",
                    model=tuned_clf.model,
                    metrics=metrics,
                    submodule=self.submodule,
                )

                # get feature importance
                model.feature_importance = feature_importances

                cm = confusion_matrix(y_test, y_pred, normalize="all")
                tn, fp, fn, tp = cm.ravel()

                model.confusion_matrix = ConfusionMatrix(
                    true_negative_percent=round(tn, 3) or 0,
                    false_positive_percent=round(fp, 3) or 0,
                    false_negative_percent=round(fn, 3) or 0,
                    true_positive_percent=round(tp, 3) or 0,
                )

                # calculate base shap value as the mean of the predicted probabilities
                model.base_shap_value = tuned_clf.model.predict_proba(X_test)[
                    :, 1
                ].mean()

                # assign params
                model.params = self.submodule.ml_params

                # store the best model
                best_model = model

            except BaseException as _e:
                Status.WARNING("Skipping this iteration.", error=_e)
                continue

        # assign time to train
        if best_model:
            best_model.metrics.seconds_to_train = round(
                time.perf_counter() - start_time, 3
            )
            Status.SUCCESS(
                f"Training completed for {classifier.name}",
                metrics=best_model.metrics,
            )
        else:
            Status.FAILED(f"No model trained for {classifier.name}")

        return best_model

    def train_per_classifier(self, X: dd.DataFrame, y: dd.Series) -> List[Model]:
        """
        Trains multiple classifiers on the provided feature set and target, returning a list of trained models.
        Args
        ----
            X (dd.DataFrame): The input features as a Dask DataFrame.
            y (dd.Series): The target variable as a Dask Series.
        Returns:
            List[Model]: A list of successfully trained Model instances.

        Notes:

            - Each classifier in `self._classifiers` is trained using `train_with_iterations`.
            - The trained model's name and algorithm type are updated.
            - Training data (features and target) is stored in each model for later use (e.g., SHAP explainers).
            - Any errors during training are logged, and failed classifiers are skipped.
            - Only successfully trained models (not None) are included in the returned list.
        """

        # Fail fast if either class has too few samples to train meaningfully.
        y_computed = y.compute()
        concern_count = int((y_computed == 1).sum())
        no_concern_count = int((y_computed == 0).sum())
        min_samples_required = 2  # need at least 1 train + 1 test per class
        if concern_count < min_samples_required or no_concern_count < min_samples_required:
            Status.FAILED(
                f"Insufficient training data: concern={concern_count}, "
                f"no_concern={no_concern_count}. "
                f"Each class needs at least {min_samples_required} samples.",
                submodule=self.submodule,
            )
            return []

        Status.INFO(
            "Training data class distribution",
            concern=concern_count,
            no_concern=no_concern_count,
        )

        models = []
        for classifier in tqdm(
            self._classifiers, desc="Training classifiers", file=sys.stdout
        ):
            try:
                Status.INFO(f"Training {classifier.name}")
                if model := self.train_with_iterations(X, y, classifier):
                    model.name = f"{self.name_prefix}_{model.name}"
                    model.algo_type = classifier.algo_type.value

                    # Save training data to be used for shap explainer
                    X_copy = X.copy()
                    X_copy["target"] = y
                    model.training_data = X_copy
                    del X_copy

                    models.append(model)
            except BaseException as _e:
                Status.FAILED(f"Error while training {classifier.name}", error=_e)

        # remove None models
        models = [model for model in models if model is not None]
        Status.INFO(
            f"Training completed. Total {len(models)} models trained",
            # models=", ".join([model.name for model in models]),
        )

        return models

    def fit(self, X: dd.DataFrame, y: dd.Series) -> List[Model]:
        """This function fits the model and returns the metrics"""
        return self.train_per_classifier(X, y)
