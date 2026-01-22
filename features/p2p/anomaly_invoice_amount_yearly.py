# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on invoice data based on yearly posting date"""
import dask.dataframe as dd
from intelligence_base.tools.anomaly import detect_anomaly_lof
from intelligence_base.tools.dask_tools import compute
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import retain_top_percent
from intelligence_base.tools.dask_tools import shuffle_and_transform
from intelligence_base.tools.outlier import detect_outliers_iqr
from intelligence_base.tools.p2p_entity_reduction import reduce_invoice_level
from intelligence_base.utils.feature_base import BaseFeature

from features.utils import config


class VndrPostDtYr_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for invoice amount by year.
    Uses Vendor and PostingDate Year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN904"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using inter quartile range for invoice amount by year."
            "Uses Vendor and PostingDate Year.",
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])

        mer_df: dd.DataFrame = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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


class VndrPostDtYr_LOF(BaseFeature):
    """Calculates outlier using local outlier factor for invoice amount by year.
    Uses Vendor and PostingDate Year.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN905"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using local outlier factor for invoice amount by year."
            " Uses Vendor and PostingDate Year."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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


class VndrPostDtYrVndrCntry_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for invoice amount by year.
    Uses Vendor, PostingDate Year and VendorCountry.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN906"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using inter quartile range for invoice amount by year."
            "Uses Vendor, PostingDate Year and VendorCountry."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY", "VendorCountry"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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


class VndrPostDtYrVndrCntry_LOF(BaseFeature):
    """Calculates outlier using local outlier factor for invoice amount by year.
    Uses Vendor, PostingDate Year and VendorCountry.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN907"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using local outlier factor for invoice amount by year."
            "Uses Vendor, PostingDate Year and VendorCountry."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
            "string[pyarrow]"
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY", "VendorCountry"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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


class VndrPostDtYrInvType_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for invoice amount by year.
    Uses Vendor, PostingDate Year and InvoiceType.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN908"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using inter quartile range for invoice amount by year."
            "Uses Vendor, PostingDate Year and InvoiceType."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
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

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY", "InvoiceType"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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


class VndrPostDtYrInvType_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for invoice amount by year.
    Uses Vendor, PostingDate Year and InvoiceType.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN909"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using local outlier factor for invoice amount by year."
            "Uses Vendor, PostingDate Year and InvoiceType."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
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

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY", "InvoiceType"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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


class VndrPostDtYrVndrCat_IQR(BaseFeature):
    """
    Calculates outlier using inter quartile range for invoice amount by year.
    Uses Vendor, PostingDate Year and VendorCategory.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN910"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using inter quartile range for invoice amount by year."
            "Uses Vendor, PostingDate Year and VendorCategory."
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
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

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY", "VendorCategory"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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


class VndrPostDtYrVndrCat_LOF(BaseFeature):
    """
    Calculates outlier using local outlier factor for invoice amount by year.
    Uses Vendor, PostingDate Year and VendorCategory.
    """

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANIN911"
        self.module_name = "P2P"
        self.submodule_name = "Invoices"
        self.description = (
            "Calculates outlier using local outlier factor for invoice amount by year."
            "Uses Vendor, PostingDate Year and VendorCategory.",
        )
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemInvoiceNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "PostingDate",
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
        X["SystemInvoiceNo"] = fill_na(X["SystemInvoiceNo"], missing_string).astype(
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

        X["PostingDate"] = dd.to_datetime(X["PostingDate"], errors="coerce")

        max_date = X["PostingDate"].max().compute()

        X["PostingDate"] = fill_na(X["PostingDate"], max_date)

        X["PostingDate_YYYY"] = X["PostingDate"].dt.year.astype(str).str.zfill(4)

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_invoice_level(X)

        # Declare the base columns
        base_gby_cols = ["vendor_level", "PostingDate_YYYY", "VendorCategory"]
        base_agg_col = "Total_AmountExcl_RC"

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

        original_df = original_df.shuffle(on=["vendor_level", "invoice_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "invoice_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "invoice_level"],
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
