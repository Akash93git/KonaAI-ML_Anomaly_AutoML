# # Copyright (C) KonaAI - All Rights Reserved
"""This module contains functions for handling missing information of po data"""
from intelligence_base.tools.dask_tools import compute
from intelligence_base.tools.dask_tools import retain_top_percent
from intelligence_base.utils.feature_base import BaseFeature
from intelligence_base.utils.status import Status


class MissingPOinfo(BaseFeature):
    """Outlier and anomalies due to missing VendorName, PONumber, or PO_amount"""

    def __init__(self, submodule):
        super().__init__(submodule)
        self.pattern_id = "P2PANPO948"
        self.module_name = "P2P"
        self.submodule_name = "Purchase Order"
        self.description = (
            "Identify those vendor, PO number, Amount that are missing in columns"
        )
        self.input_cols = [
            "VendorName",
            "PONumber",
            "AmountVC",
        ]

    def calculate(self, X):
        """Calculate the feature for the given DataFrame."""
        try:
            # Ensure the DataFrame is not None and has columns (since checking rows is expensive in Dask)
            if X is None or len(X.columns) == 0:
                raise ValueError("Input DataFrame is None or has no columns")

            # Check if the input columns are present in the DataFrame
            X[self.pattern_id] = X[self.input_cols].isnull().any(axis=1).astype(float)

            # retain only top 1% of records based on pattern_id score
            total_records = len(X.index)
            top_n = int(total_records * 0.01)
            thresh = X[self.pattern_id].nlargest(top_n).min().compute()
            X[self.pattern_id] = X[self.pattern_id].mask(X[self.pattern_id] < thresh, 0)

            # retain only top 1% of records based on pattern_id score (after merge)
            X = retain_top_percent(dff=X, value_col=self.pattern_id, percent=1.0)

            return compute(X)
        except BaseException as _e:
            Status.FAILED(
                f"Cannot build feature {self.__class__.__name__}", error=str(_e)
            )
        return None
