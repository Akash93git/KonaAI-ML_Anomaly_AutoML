# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on payment data"""
import dask.dataframe as dd
from intelligence_base.tools.anomaly import detect_anomaly_lof
from intelligence_base.tools.dask_tools import compute
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import retain_top_percent
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.tools.outlier import detect_outliers_iqr
from intelligence_base.tools.p2p_entity_reduction import reduce_payment_level
from intelligence_base.utils.feature_base import BaseFeature

from features.utils import config


class PymntAmt_Vndr_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount over the entire date range.
    Uses vendor.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8501"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount over the entire date range. "
            "Uses vendor."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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


class PymntAmt_Vndr_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for payment amount over the entire date range.
    Uses vendor.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8511"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount over the entire date range. "
            "Uses vendor"
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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


class PymntAmt_VndrPayeeCntry_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount over the entire date range.
    Uses Vendor and PayeeCountry. In case payee country is missing, uses vendor country.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8521"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount over the entire date range. "
            "Uses Vendor and PayeeCountry. In case payee country is missing, uses vendor country."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PayeeCountry",
            "VendorCountry",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["PayeeCountry"] = fill_na(X["PayeeCountry"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        # Fill na in payee country with vendor country
        X["PayeeCountry"] = X["PayeeCountry"].where(
            ~X["PayeeCountry"].isna(), X["VendorCountry"]
        )
        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "PayeeCountry"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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


class PymntAmt_VndrPayeeCntry_LOF(BaseFeature):
    """
    Calculates outlier using Local Outlier Factor for payment amount over the entire date range.
    Uses vendor and payee bank country.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8531"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount on entire date range. "
            "Uses vendor and payee bank country. In case payee country is missing, uses vendor country."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PayeeCountry",
            "VendorCountry",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["PayeeCountry"] = fill_na(X["PayeeCountry"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        # Fill na in payee country with vendor country
        X["PayeeCountry"] = X["PayeeCountry"].where(
            ~X["PayeeCountry"].isna(), X["VendorCountry"]
        )
        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "PayeeCountry"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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


class PymntAmt_VndrInvType_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount over the entire date range.
    Uses vendor and invoice type.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8541"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount over the entire date range."
            "Uses Vendor and InvoiceType"
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "InvoiceType",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["InvoiceType"] = fill_na(X["InvoiceType"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "InvoiceType"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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


class PymntAmt_VndrInvType_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for payment amount over the entire date range.
    Uses vendor and InvoiceType.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8551"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount on entire date range. "
            "Uses vendor and InvoiceType."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "InvoiceType",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["InvoiceType"] = fill_na(X["InvoiceType"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "InvoiceType"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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


class PymntAmt_VndrVndrCat_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount over the entire date range.
    Uses vendor and vendor category.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8561"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount over the entire date range."
            "Uses vendor and VendorCategory."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "VendorCategory",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["VendorCategory"] = fill_na(X["VendorCategory"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)
        # Group by the required columns
        base_gby_cols = ["vendor_level", "VendorCategory"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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


class PymntAmt_VndrVndrCat_LOF(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount over the entire date range.
    Uses vendor and vendor category.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY8571"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount over the entire date range."
            "Uses vendor and VendorCategory."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "VendorCategory",
            "AmountExcl_RC",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""

        # Handle missing values
        missing_string = config.get("MISSING", "DEFAULT_STRING")
        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["VendorCategory"] = fill_na(X["VendorCategory"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X = compute(X)

        original_df, reduced_df = reduce_payment_level(X)
        # Group by the required columns
        base_gby_cols = ["vendor_level", "VendorCategory"]
        base_agg_col = "Total_AmountExcl_RC"

        reduced_df[base_agg_col] = reduced_df[base_agg_col].astype(float)
        reduced_df = compute(reduced_df)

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

        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            how="left",
            on=["vendor_level", "payment_level"],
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
