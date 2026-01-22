# # Copyright (C) KonaAI - All Rights Reserved
"""Test feature pipeline"""
import dask.dataframe as dd
import pytest
from data_generators.payments_data_generation import generate_payment_dataframe
from data_generators.PO_data_generation import generate_po_dataframe
from intelligence_base.utils.file_mgmt import file_handler
from intelligence_base.utils.global_config import GlobalSettings

from automl.submodule import Submodule
from features.run_feature import execute_feature
from features.run_feature import get_features_to_run
from features.UI.feature_management import get_pattern_ids


TEST_SETS = [
    ("P2P", "Payments", 28, generate_payment_dataframe(100)),
    ("P2P", "Purchase order", 27, generate_po_dataframe(100)),
]


@pytest.mark.parametrize("module, dataset, no_features, data_func", TEST_SETS)
def test_data_for_feature(module, dataset, no_features, data_func):
    """Test data for feature"""
    # generate temporary file name
    _, input_path = file_handler.get_new_file_name("parquet")
    # get the pattern ids for the module from the feature mapping registry
    pattern_ids = get_pattern_ids(module, dataset)

    features = get_features_to_run(module, dataset, pattern_ids)

    assert len(features) == no_features, "Mismatch no of features to run"

    _df: dd.DataFrame = data_func
    _df.to_parquet(input_path)

    dff = dd.read_parquet(input_path)
    sub = Submodule(
        module=module,
        submodule=dataset,
        instance_id=GlobalSettings().active_instance_id,
    )
    feature_results, output_path = execute_feature(
        features_to_run=features,
        sub=sub,
        ddf=dff,
        instance_id=GlobalSettings().active_instance_id,
    )
    dff = dd.read_parquet(output_path)
    assert isinstance(output_path, str), "Feature execution failed"

    assert len(dff) == 100, "Output data length mismatch"

    actual_no_features = len(dff.columns)
    assert actual_no_features == no_features, "Mismatch no of generated columns"

    feature_results_keys = list(feature_results.keys())
    assert len(feature_results_keys) == no_features, "Mismatch no of feature results"

    for pattern_id in pattern_ids:
        assert (
            pattern_id in feature_results_keys
        ), f"Pattern ID {pattern_id} not found in feature results"

        assert (
            "Status" in feature_results[pattern_id]
        ), f"Status not found for Pattern ID {pattern_id}"

        assert (
            feature_results[pattern_id]["Status"] == "Success"
        ), f"Feature execution failed for Pattern ID {pattern_id}"
