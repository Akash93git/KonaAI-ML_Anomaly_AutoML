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


class VndrPayDtYr_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount by year.
    Uses Vendor and PaymentDate year."
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY850"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount by year."
            "Uses Vendor and PaymentDate year."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY"]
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


class VndrPayDtYr_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for payment amount by year.
    Uses Vendor and PaymentDate year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY851"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount by year. "
            "Uses Vendor and PaymentDate year."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY"]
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


class VndrPayDtYrPayeeCntry_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount by year.
    Uses Vendor, PaymentDate year and PayeeCountry. In case payee country is missing, uses vendor country."
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY852"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount by year. "
            "Uses Vendor, PaymentDate year and PayeeCountry. In case payee country is missing, uses vendor country."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X["PayeeCountry"] = fill_na(X["PayeeCountry"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
            "string[pyarrow]"
        )
        # Fill na in payee country with vendor country
        X["PayeeCountry"] = X["PayeeCountry"].where(
            ~X["PayeeCountry"].isna(), X["VendorCountry"]
        )
        X = compute(X)

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY", "PayeeCountry"]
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


class VndrPayDtYrPayeeCntry_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for payment amount by year.
    Uses Vendor, PaymentDate and PayeeCountry. In case payee country is missing, uses vendor country.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY853"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount by year. "
            "Uses Vendor, PaymentDate and PayeeCountry. In case payee country is missing, uses vendor country."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X["PayeeCountry"] = fill_na(X["PayeeCountry"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
            "string[pyarrow]"
        )
        # Fill na in payee country with vendor country
        X["PayeeCountry"] = X["PayeeCountry"].where(
            ~X["PayeeCountry"].isna(), X["VendorCountry"]
        )
        X = compute(X)

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY", "PayeeCountry"]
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


class VndrPayDtYrInvType_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount by year.
    Uses Vendor, PaymentDate and InvoiceType.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY854"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount by year. "
            "Uses Vendor, PaymentDate and InvoiceType."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY", "InvoiceType"]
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


class VndrPayDtYrInvType_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for payment amount by year.
    Uses Vendor, PaymentDate and InvoiceType.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY855"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount by year. "
            "Uses Vendor, PaymentDate and InvoiceType."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)

        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY", "InvoiceType"]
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


class VndrPayDtYrVndrCat_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for payment amount by year.
    Uses Vendor, PaymentDate and VendorCategory."
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY856"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using inter quartile range for payment amount by year."
            "Uses Vendor, PaymentDate and VendorCategory."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)
        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY", "VendorCategory"]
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


class VndrPayDtYrVndrCat_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for payment amount by year.
    Uses Vendor, PaymentDate and VendorCategory.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPY857"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = (
            "Calculates outlier using local outlier factor for payment amount by year."
            "Uses Vendor, PaymentDate and VendorCategory."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PaymentOrClearingDate",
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

        X["PaymentOrClearingDate"] = dd.to_datetime(
            X["PaymentOrClearingDate"], errors="coerce"
        )
        max_date = X["PaymentOrClearingDate"].max().compute()

        X["PaymentOrClearingDate"] = fill_na(X["PaymentOrClearingDate"], max_date)

        X["DatePay_YYYY"] = X["PaymentOrClearingDate"].dt.year.astype(str).str.zfill(4)

        original_df, reduced_df = reduce_payment_level(X)
        # Group by the required columns
        base_gby_cols = ["vendor_level", "DatePay_YYYY", "VendorCategory"]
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
