# # Copyright (C) KonaAI - All Rights Reserved
# Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on expense data"""
from datetime import date
from datetime import timedelta

import dask.dataframe as dd
import pandas as pd
from intelligence_base.tools.anomaly import detect_anomaly_lof
from intelligence_base.tools.dask_tools import compute
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.tools.outlier import detect_outliers_iqr
from intelligence_base.utils.feature_base import BaseFeature
from intelligence_base.utils.status import Status

from features.utils import config


class ExpPay_EmpTransDtLineType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions."""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1031"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            # Missing dates to be future date for easy identification
            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the missing date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_outliers_iqr,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__} for pattern {self.pattern_id}",
                error=str(_e),
            )
        return None


class ExpPay_EmpTransDtLineType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions."""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1032"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            # Missing dates to be future date for easy identification
            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the missing date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_anomaly_lof,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )
            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__} for pattern {self.pattern_id}",
                error=str(_e),
            )
        return None


class ExpPay_EmpTransDtLineTypePayType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1033"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Payment Date",
            "Payment Type",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            # Missing dates to be future date for easy identification
            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Payment Type",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_outliers_iqr,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__} for pattern {self.pattern_id}",
                error=str(_e),
            )
        return None


class ExpPay_EmpTransDtLineTypePayType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1034"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Payment Date",
            "Payment Type",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            # Missing dates to be future date for easy identification
            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Payment Type",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_outliers_iqr,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__} for pattern {self.pattern_id}",
                error=str(_e),
            )
        return None


class ExpPay_EmpTransDtLineTypeCountry_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1035"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Expense Country",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Expense Country",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_outliers_iqr,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class ExpPay_EmpTransDtLineTypeCountry_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1036"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Expense Country",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Expense Country",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_anomaly_lof,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class ExpPay_EmpTransDtLineTypeLocation_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1037"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Expense Location",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Expense Location",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_outliers_iqr,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class ExpPay_EmpTransDtLineTypeLocation_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1038"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Expense Location",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Expense Location",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_anomaly_lof,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class ExpPay_EmpTransDtLineTypeTransType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1039"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "TransactionType",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "TransactionType",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_outliers_iqr,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class ExpPay_EmpTransDtLineTypeTransType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1040"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expenses payment duration."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "TransactionType",
            "Payment Date",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            missing_date = pd.to_datetime(date.today() + timedelta(days=1))

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )

            # Process Payment Date
            X["Payment Date"] = dd.to_datetime(X["Payment Date"], errors="coerce")
            X["Payment Date"] = fill_na(X["Payment Date"], missing_date)

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            X["TransactionDate"] = fill_na(X["TransactionDate"], missing_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "TransactionType",
            ]
            base_agg_col = "Payment Duration Days"

            # Creating Payment Duration in days
            X[base_agg_col] = (X["Payment Date"] - X["TransactionDate"]).dt.days
            X = compute(X)

            # calculate Outliers and Anomalies
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_anomaly_lof,
                with_confidence=True,
            )
            # Replace anomaly scores for missing dates to 0
            X = X.map_partitions(
                lambda df: df.assign(
                    **{
                        self.pattern_id: df[self.pattern_id].where(
                            (df["Payment Date"] != missing_date)
                            & (df["TransactionDate"] != missing_date),
                            0,
                        )
                    }
                ),
                meta=X._meta,
            )
            X = compute(X)
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None
