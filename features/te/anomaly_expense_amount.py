# # Copyright (C) KonaAI - All Rights Reserved
# Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on expense data"""
import dask.dataframe as dd
from intelligence_base.tools.anomaly import detect_anomaly_lof
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.tools.outlier import detect_outliers_iqr
from intelligence_base.utils.feature_base import BaseFeature
from intelligence_base.utils.status import Status

from features.utils import config


class EmpTransDtLineType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1001"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
            "Transaction Line Type",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineType_LOF(BaseFeature):
    """Anomalies identified in the expense submissions using LOF"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1002"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Anomalies identified in the Expense amount Submissions using LOF."
        )
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
            "Transaction Line Type",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
            base_agg_col = "TransactionAmount"

            # calculate Anomalies using LOF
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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypePayType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1003"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
            "Transaction Line Type",
            "Payment Type",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
                "Payment Type",
            ]
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypePayType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1004"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
            "Transaction Line Type",
            "Payment Type",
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
            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
                "Payment Type",
            ]
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypeCountry_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1005"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
            "Transaction Line Type",
            "Expense Country",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
                "Expense Country",
            ]
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypeCountry_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1006"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
            "Transaction Line Type",
            "Expense Country",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
                "Expense Country",
            ]
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypeLocation_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1007"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypeLocation_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1008"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypeTransType_IQR(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1009"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
                "TransactionType",
            ]
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class EmpTransDtLineTypeTransType_LOF(BaseFeature):
    """Outliers and Anomalies identified in the expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1010"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = "Outliers identified in the Expense amount Submissions."
        self.input_cols = [
            "EmployeeID",
            "TransactionDate",
            "TransactionAmount",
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

            X["TransactionAmount"] = fill_na(X["TransactionAmount"], 0).astype(float)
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
                "TransactionType",
            ]
            base_agg_col = "TransactionAmount"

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
                f"Error while building feature {self.__class__.__name__}", error=str(_e)
            )
        return None
