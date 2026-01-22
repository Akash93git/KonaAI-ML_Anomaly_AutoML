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


class BenfordPO_Vndr(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO950"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Benford anomaly on vendor currency amount by Vendor."
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["CompanyCode", "VendorNumber"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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
            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_POType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO951"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Benford anomaly on vendor currency amount by PO Type."
        self.input_cols = [
            "POType",
            "CompanyCode",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["POType"] = fill_na(X["POType"], missing_string).astype("string[pyarrow]")
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["CompanyCode", "POType"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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
            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_MtrlCd(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO952"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Benford anomaly on vendor currency amount by Material Code."
        self.input_cols = [
            "MaterialCode",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["MaterialCode"] = fill_na(X["MaterialCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["MaterialCode"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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
            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_PymntTerm(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO953"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Benford anomaly on vendor currency amount by Payment Terms."
        self.input_cols = [
            "PaymentTerm",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["PaymentTerm"] = fill_na(X["PaymentTerm"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["PaymentTerm"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_VndrPOType(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO954"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = (
            "Benford anomaly on vendor currency amount by Vendor and PO Type."
        )
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "POType",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            X["POType"] = fill_na(X["POType"], missing_string).astype("string[pyarrow]")
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["CompanyCode", "VendorNumber", "POType"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_VndrMtrlCd(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO955"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = (
            "Benford anomaly on vendor currency amount by Vendor and Material Code."
        )
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "MaterialCode",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            X["MaterialCode"] = fill_na(X["MaterialCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["CompanyCode", "VendorNumber", "MaterialCode"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_VndrPymntTerm(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO956"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = (
            "Benford anomaly on vendor currency amount by Vendor and Payment Term."
        )
        self.input_cols = [
            "CompanyCode",
            "VendorNumber",
            "PaymentTerm",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")

            X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
                "string[pyarrow]"
            )
            X["PaymentTerm"] = fill_na(X["PaymentTerm"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["CompanyCode", "VendorNumber", "PaymentTerm"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_POTypeMtrlCd(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO957"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = (
            "Benford anomaly on vendor currency amount by PO Type and Material Code."
        )
        self.input_cols = [
            "POType",
            "MaterialCode",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["POType"] = fill_na(X["POType"], missing_string).astype("string[pyarrow]")
            X["MaterialCode"] = fill_na(X["MaterialCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["POType", "MaterialCode"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_POTypePymntTerm(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO958"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = (
            "Benford anomaly on vendor currency amount by PO Type and Payment Term."
        )
        self.input_cols = [
            "POType",
            "PaymentTerm",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["POType"] = fill_na(X["POType"], missing_string).astype("string[pyarrow]")
            X["PaymentTerm"] = fill_na(X["PaymentTerm"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["POType", "PaymentTerm"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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
            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None


class BenfordPO_MtrlCdPymntTerm(BaseFeature):
    """Benford's Law-based anomaly detection in expense submissions"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO959"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Benford anomaly on vendor currency amount by Material Code and Payment Term."
        self.input_cols = [
            "MaterialCode",
            "PaymentTerm",
            "AmountVC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        try:
            missing_string = config.get("MISSING", "DEFAULT_STRING")
            X["MaterialCode"] = fill_na(X["MaterialCode"], missing_string).astype(
                "string[pyarrow]"
            )
            X["PaymentTerm"] = fill_na(X["PaymentTerm"], missing_string).astype(
                "string[pyarrow]"
            )
            X["AmountVC"] = fill_na(X["AmountVC"], 0.0).astype(float)

            gby_cols = ["MaterialCode", "PaymentTerm"]
            X = shuffle_and_transform(
                X,
                group_columns=gby_cols,
                transform_column="AmountVC",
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

            X[self.pattern_id] = X[self.pattern_id].fillna(0.0).astype(float)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)
            return X
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None
