# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on expense data for Benford's Law-based anomaly detection."""
import dask.dataframe as dd
from intelligence_base.tools.benford_anomaly import (
    calc_benford_anomaly,
)  # Assume this module exists
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import retain_top_percent
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.utils.feature_base import BaseFeature
from intelligence_base.utils.status import Status

from features.utils import config


class BenfordInv_Vndr(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN922"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates Benford anomaly on vendor currency amount by Vendor. "
        )
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "AmountExcl_VC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["CompanyCode", "VendorNumber"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold

            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )
            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)

            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_InvType(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN923"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates Benford anomaly on vendor currency amount by Invoice Type. "
        )
        self.input_cols = [
            "InvoiceType",
            "AmountExcl_VC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["InvoiceType"] = fill_na(X["InvoiceType"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["InvoiceType"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold

            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_VndrCat(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN924"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates Benford anomaly on vendor currency amount by Vendor Category. "
        )
        self.input_cols = [
            "VendorCategory",
            "AmountExcl_VC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["VendorCategory"] = fill_na(X["VendorCategory"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["VendorCategory"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_VndrCntry(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN925"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates Benford anomaly on vendor currency amount by Vendor Country. "
        )
        self.input_cols = [
            "VendorCountry",
            "AmountExcl_VC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["VendorCountry"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )
            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_VndrInvType(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN926"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = "Calculates Benford anomaly on vendor currency amount by Vendor and Invoice Type. "
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "InvoiceType",
            "AmountExcl_VC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            X["InvoiceType"] = fill_na(X["InvoiceType"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["CompanyCode", "VendorNumber", "InvoiceType"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )

            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_VndrVndrCat(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN927"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = "Calculates Benford anomaly on vendor currency amount by Vendor and Vendor Category. "
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "VendorCategory",
            "AmountExcl_VC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorCategory"] = fill_na(X["VendorCategory"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["CompanyCode", "VendorNumber", "VendorCategory"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )

            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_VndrVndrCntry(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN928"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = "Calculates Benford anomaly on vendor currency amount by Vendor and Vendor Country. "
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "VendorCountry",
            "AmountExcl_VC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["CompanyCode", "VendorNumber", "VendorCountry"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )

            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_InvTypeVndrCat(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN929"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = "Calculates Benford anomaly on vendor currency amount by Invoice Type and Vendor Category. "
        self.input_cols = [
            "InvoiceType",
            "VendorCategory",
            "AmountExcl_VC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["InvoiceType"] = fill_na(X["InvoiceType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorCategory"] = fill_na(X["VendorCategory"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["InvoiceType", "VendorCategory"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )

            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_InvTypeVndrCntry(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN930"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = "Calculates Benford anomaly on vendor currency amount by Invoice Type and Vendor Country. "
        self.input_cols = [
            "InvoiceType",
            "VendorCountry",
            "AmountExcl_VC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["InvoiceType"] = fill_na(X["InvoiceType"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["InvoiceType", "VendorCountry"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )
            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordInv_VndrCatVndrCntry(BaseFeature):
    """
    Calculates Benford's Law-based anomaly scores in expense submissions.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN931"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = "Calculates Benford anomaly on vendor currency amount by Vendor Category and Vendor Country. "
        self.input_cols = [
            "VendorCategory",
            "VendorCountry",
            "AmountExcl_VC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        try:
            # Handle missing values
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["VendorCategory"] = fill_na(X["VendorCategory"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
                "string[pyarrow]"
            )
            # Ensure AmountExcl_VC is float
            X["AmountExcl_VC"] = fill_na(X["AmountExcl_VC"], 0.0).astype(float)

            # Calculate Benford's Law anomaly scores
            gby_cols = ["VendorCategory", "VendorCountry"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountExcl_VC",
                output_column=self.pattern_id,
                output_dtype=float,
                transform_func=calc_benford_anomaly,
                test_digits=2,
            )
            threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
            # set all pattern_id values to 0 if less than threshold
            X[self.pattern_id] = X[self.pattern_id].map_partitions(
                lambda s: s.mask(s < threshold, 0).round(2),
                meta=X[self.pattern_id]._meta,
            )
            X[self.pattern_id] = X[self.pattern_id].fillna(0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None
