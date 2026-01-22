# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on expense data for Benford's Law-based anomaly detection."""
import dask.dataframe as dd
from intelligence_base.tools.benford_anomaly import calc_benford_anomaly
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.utils.feature_base import BaseFeature
from intelligence_base.utils.status import Status

from features.utils import config


class Benford_Emp(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1041"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "EmployeeID",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["EmployeeID"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_TransLineType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1042"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Transaction Line Type",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Transaction Line Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_ExpCntry(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1043"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Expense Country",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Expense Country"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_ExpLoc(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1044"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Expense Location",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Expense Location"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_TransType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1045"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "TransactionType",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["TransactionType"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_PayType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1046"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Payment Type",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Payment Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_EmpTransLineType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1047"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "EmployeeID",
            "Transaction Line Type",
            "TransactionBillingAmount",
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
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["EmployeeID", "Transaction Line Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_EmpExpCntry(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1048"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "EmployeeID",
            "Expense Country",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["EmployeeID", "Expense Country"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_EmpExpLoc(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1049"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "EmployeeID",
            "Expense Location",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["EmployeeID", "Expense Location"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_EmpTransType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1050"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "EmployeeID",
            "TransactionType",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["EmployeeID", "TransactionType"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_EmpPayType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1051"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "EmployeeID",
            "Payment Type",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["EmployeeID"] = fill_na(X["EmployeeID"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["EmployeeID", "Payment Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_TransLineTypeExpCntry(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1052"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Transaction Line Type",
            "Expense Country",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Transaction Line Type", "Expense Country"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_TransLineTypeExpLoc(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1053"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Transaction Line Type",
            "Expense Location",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Transaction Line Type", "Expense Location"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_TransLineTypeTransType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1054"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Transaction Line Type",
            "TransactionType",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Transaction Line Type", "TransactionType"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_TransLineTypePayType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1055"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Transaction Line Type",
            "Payment Type",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Transaction Line Type"] = fill_na(
                X["Transaction Line Type"], missing_string
            ).astype("string[pyarrow]")
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Transaction Line Type", "Payment Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_ExpCntryExpLoc(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1056"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Expense Country",
            "Expense Location",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Expense Country", "Expense Location"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_ExpCntryTransType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1057"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Expense Country",
            "TransactionType",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Expense Country", "TransactionType"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_ExpCntryPayType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1058"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Expense Country",
            "Payment Type",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Expense Country"] = fill_na(X["Expense Country"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Expense Country", "Payment Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_ExpLocTransType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1059"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Expense Location",
            "TransactionType",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Expense Location", "TransactionType"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class Benford_ExpLocPayType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1060"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "Expense Location",
            "Payment Type",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["Expense Location"] = fill_na(
                X["Expense Location"], missing_string
            ).astype("string[pyarrow]")
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["Expense Location", "Payment Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
            return None


class Benford_TransTypePayType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "FMTE1061"
        self.module_name = "T&E"
        self.submodule_name = "Expenses"
        self.description = (
            "Benford's Law anomalies identified in the expense amount submissions"
        )
        self.input_cols = [
            "TransactionType",
            "Payment Type",
            "TransactionBillingAmount",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["TransactionType"] = fill_na(X["TransactionType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["Payment Type"] = fill_na(X["Payment Type"], missing_string).astype(
                "string[pyarrow]"
            )
            X["TransactionBillingAmount"] = fill_na(
                X["TransactionBillingAmount"], 0.0
            ).astype(float)

            gby_cols = ["TransactionType", "Payment Type"]
            X = shuffle_and_transform(
                X,
                gby_cols,
                "TransactionBillingAmount",
                self.pattern_id,
                float,
                calc_benford_anomaly,
                test_digits=2,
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
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
            return None
