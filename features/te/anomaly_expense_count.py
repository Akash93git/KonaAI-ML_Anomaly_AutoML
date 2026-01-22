# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on expense data"""
import dask.dataframe as dd
from intelligence_base.tools.anomaly import detect_anomaly_lof
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.tools.outlier import detect_outliers_iqr
from intelligence_base.utils.feature_base import BaseFeature
from intelligence_base.utils.status import Status

from features.utils import config


class ExpCount_EmpTransDtLineType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expenses counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1021"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "TransactionReferenceNumber",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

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
            base_agg_col = "base count"

            # Count of unique expenses at employee
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
            ]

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


class ExpCount_EmpTransDtLineType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expenses counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1022"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense counts."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "TransactionReferenceNumber",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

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
            base_agg_col = "base count"

            # Count of unique expenses at employee
            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
            ]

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


class ExpCount_EmpTransDtLineTypePayType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1023"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Payment Type",
            "TransactionReferenceNumber",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")
            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns for payment type
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Payment Type",
            ]
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "Payment Type",
            ]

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


class ExpCount_EmpTransDtLineTypePayType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1024"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense Count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Payment Type",
            "TransactionReferenceNumber",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")
            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns for payment type
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Payment Type",
            ]
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "Payment Type",
            ]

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


class ExpCount_EmpTransDtLineTypeCountry_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expenses counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1025"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense Count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Expense Country",
            "TransactionReferenceNumber",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )

            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns for Expense Country
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Expense Country",
            ]
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "Expense Country",
            ]

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_outliers_iqr,
                with_confidence=True,
            )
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


class ExpCount_EmpTransDtLineTypeCountry_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expenses counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1026"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense Count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "Transaction Line Type",
            "Expense Country",
            "TransactionReferenceNumber",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )

            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns for Expense Country
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "Expense Country",
            ]
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "Expense Country",
            ]

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                base_agg_col,
                self.pattern_id,
                float,
                detect_anomaly_lof,
                with_confidence=True,
            )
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


class ExpCount_EmpTransDtLineTypeLocation_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1027"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense Count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionReferenceNumber",
            "Transaction Line Type",
            "Expense Location",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")

            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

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
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "Expense Location",
            ]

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


class ExpCount_EmpTransDtLineTypeLocation_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1028"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense Count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionReferenceNumber",
            "Transaction Line Type",
            "Expense Location",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")

            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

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
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "Expense Location",
            ]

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


class ExpCount_EmpTransDtLineTypeTransType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1029"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionReferenceNumber",
            "Transaction Line Type",
            "TransactionType",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )

            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns for Transaction Type
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "TransactionType",
            ]
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "TransactionType",
            ]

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


class ExpCount_EmpTransDtLineTypeTransType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense counts"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1030"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense count."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionReferenceNumber",
            "Transaction Line Type",
            "TransactionType",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )

            X["TransactionReferenceNumber"] = fill_na(
                X["TransactionReferenceNumber"], missing_string
            ).astype("string[pyarrow]")

            # Ideally transaction date should never be null, but if it is, we will fill it with the max date
            # This is an assumption that the execution date is the latest date
            X["TransactionDate"] = dd.to_datetime(X["TransactionDate"], errors="coerce")

            max_date = X["TransactionDate"].max().compute()

            X["TransactionDate"] = fill_na(X["TransactionDate"], max_date)

            # Anomaly is assessed for each month
            X["TransactionDate_YYYYMM"] = X["TransactionDate"].dt.year.astype(
                str
            ).str.zfill(4) + X["TransactionDate"].dt.month.astype(str).str.zfill(2)

            # Declare the base columns for Transaction Type
            base_gby_cols = [
                "EmployeeID",
                "TransactionDate_YYYYMM",
                "Transaction Line Type",
                "TransactionType",
            ]
            base_agg_col = "base_count"

            X = shuffle_and_transform(
                X,
                base_gby_cols,
                "TransactionReferenceNumber",
                base_agg_col,
                int,
                "nunique",
            )

            base_gby_cols = [
                "EmployeeID",
                "Transaction Line Type",
                "TransactionType",
            ]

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
