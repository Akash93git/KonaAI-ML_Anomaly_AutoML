# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides features on invoice data"""
import dask.dataframe as dd
import numpy as np
from intelligence_base.tools.dask_tools import compute
from intelligence_base.tools.dask_tools import fill_na
from intelligence_base.tools.dask_tools import retain_top_percent
from intelligence_base.tools.p2p_entity_reduction import reduce_payment_level
from intelligence_base.utils.feature_base import BaseFeature

from features.utils import config


class PymntCntry(BaseFeature):
    """Outliers and Anomalies identified in the Payment Location"""

    def __init__(self, submodule) -> None:
        super().__init__(submodule)
        self.pattern_id = "P2PANPY869"
        self.module_name = "P2P"
        self.submodule_name = "Payments"
        self.description = "Calculates outlier by payment count and country for each vendor.  Outlier are countries where payments are less than 1%  for the vendor."
        self.input_cols = [
            "CompanyCode",
            "FiscalYear",
            "SystemPaymentNo",
            "VendorNumber",
            "DebitCreditIndicator",
            "AmountExcl_RC",
            "PayeeCountry",
            "VendorCountry",
        ]

    def calculate(self, X: dd.DataFrame) -> dd.DataFrame:
        """Calculate the feature for the given DataFrame."""
        missing_string = config.get("MISSING", "DEFAULT_STRING")

        X["VendorCountry"] = fill_na(X["VendorCountry"], missing_string).astype(
            "string[pyarrow]"
        )
        X["VendorNumber"] = fill_na(X["VendorNumber"], missing_string).astype(
            "string[pyarrow]"
        )
        X["SystemPaymentNo"] = fill_na(X["SystemPaymentNo"], missing_string).astype(
            "string[pyarrow]"
        )

        X["CompanyCode"] = fill_na(X["CompanyCode"], missing_string).astype(
            "string[pyarrow]"
        )
        X["FiscalYear"] = fill_na(X["FiscalYear"], missing_string).astype(
            "string[pyarrow]"
        )

        X["PayeeCountry"] = fill_na(X["PayeeCountry"], missing_string).astype(
            "string[pyarrow]"
        )

        # Fill na in payee country with vendor country
        X["PayeeCountry"] = X["PayeeCountry"].where(
            ~X["PayeeCountry"].isna(), X["VendorCountry"]
        )

        X["AmountExcl_RC"] = fill_na(X["AmountExcl_RC"], 0).astype(float)

        X["DebitCreditIndicator"] = fill_na(
            X["DebitCreditIndicator"], missing_string
        ).astype("string[pyarrow]")

        X = compute(X)

        # Reducing data to invoice and vendor level
        original_df, reduced_df = reduce_payment_level(X)

        # Grouping vendor_level and country for country count per vendor
        grouped = reduced_df.groupby(["vendor_level", "VendorCountry"]).size().compute()
        vendor_total = reduced_df.groupby(["vendor_level"]).size().compute()

        # Finding percentage weightage of country per vendor
        percents = (grouped / vendor_total).reset_index(name="percent")

        # Those weightage  percentages less then and equal to 1 consider as anomaly assign 1 other 0
        percents[self.pattern_id] = np.where(percents["percent"] <= 0.01, 1, 0).astype(
            float
        )
        reduced_df = compute(reduced_df)

        # Merge to reduced_df
        reduced_df = reduced_df.merge(
            percents, on=["vendor_level", "VendorCountry"], how="left"
        )
        reduced_df = compute(reduced_df)

        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map(
            lambda x: x, meta=(self.pattern_id, float)
        )
        reduced_df = compute(reduced_df)

        threshold = float(config.get("RULES", "ANOMALY_THRESHOLD"))
        # set all pattern_id values to 0 if less than threshold
        reduced_df[self.pattern_id] = reduced_df[self.pattern_id].map_partitions(
            lambda s: s.mask(s < threshold, 0).round(2),
            meta=reduced_df[self.pattern_id]._meta,
        )

        # Merge orginal_df
        original_df = original_df.shuffle(on=["vendor_level", "payment_level"])
        reduced_df = reduced_df.shuffle(on=["vendor_level", "payment_level"])
        mer_df = dd.merge(
            original_df,
            reduced_df,
            on=["vendor_level", "payment_level"],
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
