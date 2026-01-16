# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on Purchase Order data"""
import dask.dataframe as dd
from intelligence_base.tools.anomaly import detect_anomaly_lof
from intelligence_base.tools.dask_tools import compute
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import retain_top_percent
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.tools.outlier import detect_outliers_iqr
from intelligence_base.tools.p2p_entity_reduction import reduce_po_level
from intelligence_base.utils.feature_base import BaseFeature

from features.utils import config


class VndrPODtYr_IQR(BaseFeature):
    """Outliers identified using inter quartile range for purchase order amount yearly.
    Uses vendor and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO932"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using inter quartile range for purchase order amount by year. Uses Vendor and PoDate."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

        # Detect outliers using IQR
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_outliers_iqr,
            with_confidence=True,
        )
        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df


class VndrPODtYr_LOF(BaseFeature):
    """Outliers identified using local outlier factor for purchase order amount yearly.
    Uses vendor and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO933"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using local outlier factor for purchase order amount by year. Uses Vendor and PoDate."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)
        # Detect outliers using LOF
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_anomaly_lof,
            with_confidence=True,
        )
        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df


class VndrPODtYrPOType_IQR(BaseFeature):
    """Outliers identified using inter quartile range for purchase order amount yearly.
    Uses vendor, po type and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO934"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using inter quartile range for purchase order amount by year. Uses Vendor, PoDate and PoType."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "POType",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["POType"] = fill_na(X["POType"], missing_string).astype("string[pyarrow]")
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY", "POType"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

        # Detect outliers using IQR
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_outliers_iqr,
            with_confidence=True,
        )
        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df


class VndrPODtYrPOType_LOF(BaseFeature):
    """Outliers identified using local outlier factor for purchase order amount yearly.
    Uses vendor, po type and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO935"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using local outlier factor for  purchase order amount by year. Uses Vendor, PODate and PoType."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "POType",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["POType"] = fill_na(X["POType"], missing_string).astype("string[pyarrow]")
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY", "POType"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)
        # Detect outliers using LOF
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_anomaly_lof,
            with_confidence=True,
        )
        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df


class VndrPODtYrMtrlCd_IQR(BaseFeature):
    """Outliers identified using inter quartile range for purchase order amount yearly.
    Uses vendor, material code and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO936"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using inter quartile range for  purchase order amount by year. Uses Vendor, PoDate and MaterialCode."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "MaterialCode",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["MaterialCode"] = fill_na(X["MaterialCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to po and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY", "MaterialCode"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

        # Detect outliers using IQR
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_outliers_iqr,
            with_confidence=True,
        )
        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df


class VndrPODtYrMtrlCd_LOF(BaseFeature):
    """Outliers identified using local outlier factor for purchase order amount yearly.
    Uses vendor, material code and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO937"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using local outlier factor for purchase order amount by year. Uses Vendor, PoDate and MaterialCode."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "MaterialCode",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["MaterialCode"] = fill_na(X["MaterialCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY", "MaterialCode"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)
        # Detect outliers using LOF
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_anomaly_lof,
            with_confidence=True,
        )

        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df


class VndrPODtYrPayTerm_IQR(BaseFeature):
    """Outliers identified using inter quartile range for purchase order amount yearly.
    Uses vendor, payment term and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO938"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using inter quartile range for purchase order amount by year. Uses Vendor, PoDate and PaymentTerm."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "PaymentTerm",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PaymentTerm"] = fill_na(X["PaymentTerm"], missing_string).astype(
            "string[pyarrow]"
        )
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to po and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY", "PaymentTerm"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

        # Detect outliers using IQR
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_outliers_iqr,
            with_confidence=True,
        )

        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df


class VndrPODtYrPayTerm_LOF(BaseFeature):
    """Outliers identified using local outlier factor for purchase order amount yearly.
    Uses vendor, payment term and purchase order date year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO939"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = "Calculates outlier using local outlier factor for purchase order amount by year. Uses Vendor, PoDate and PaymentTerm."
        self.input_cols = [
            "CompanyCode",
            "PONumber",
            "VendorNumber",
            "PODate",
            "PaymentTerm",
            "AmountRC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""

        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PONumber"] = fill_na(X["PONumber"], missing_string).astype("string[pyarrow]")
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["PaymentTerm"] = fill_na(X["PaymentTerm"], missing_string).astype(
            "string[pyarrow]"
        )
        X["AmountRC"] = fill_na(X["AmountRC"], 0).astype(float)

        X = compute(X)

        # Ideally PODate should never be null, but if it is, we will fill it with the max date
        # This is an assumption that the execution date is the latest date

        X["PODate"] = dd.to_datetime(X["PODate"], errors="coerce")

        max_date = X["PODate"].max().compute()

        X["PODate"] = fill_na(X["PODate"], max_date)

        X["PO_Date_YYYY"] = X["PODate"].dt.year.astype(str).str.zfill(4)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_po_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PO_Date_YYYY", "PaymentTerm"]
        base_agg_col = "Total_AmountRC"

        # Updated PO amounts
        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)
        # Detect outliers using LOF
        reduced_df = shuffle_and_transform(
            reduced_df,
            base_gby_cols,
            base_agg_col,
            self.pattern_id,
            float,
            detect_anomaly_lof,
            with_confidence=True,
        )

        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge back with original dataframe
        original_df = original_df.shuffle(on=["vendor_level", "po_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "po_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "po_level"],
            how="left",
            suffixes=("", "_y"),
        )
        mer_df = mer_df.drop(
            columns=[
                col
                for col in mer_df.columns
                if col not in [self.index, self.pattern_id]
            ]
        )
        mer_df[self.index] = mer_df[self.index].astype(int)
        mer_df[self.pattern_id] = mer_df[self.pattern_id].fillna(0)

        # retain only top 1% of records based on pattern_id score (after merge)
        mer_df = retain_top_percent(dff=mer_df, value_col=self.pattern_id, percent=1.0)
        return mer_df
