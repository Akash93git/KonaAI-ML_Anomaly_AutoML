# # Copyright (C) KonaAI - All Rights Reserved
"""This module is used to run the feature pipeline."""
from datetime import datetime
from datetime import timezone
from typing import Dict
from typing import List
from typing import Optional
from typing import Type

import dask.dataframe as dd
from intelligence_base.tools.dask_tools import compute
from intelligence_base.tools.dask_tools import validate_column
from intelligence_base.utils.feature_base import BaseFeature
from intelligence_base.utils.file_mgmt import file_handler
from intelligence_base.utils.global_config import GlobalSettings
from intelligence_base.utils.status import Status

from automl.submodule import Submodule
from features.feature_mapping_registry import FEATURE_REGISTRY
from features.utils import config


def run_feature_pipeline(
    instance_id: str, module: str, submodule: str, pattern_ids: list, demo: bool = False
) -> Dict[str, Dict]:
    """Run the feature pipeline for a given module and submodule.
    This function retrieves the relevant data for the specified module and submodule,
    executes the selected detection features based on the provided pattern IDs,
    and uploads the results back to the database. It returns a summary of the feature
    execution results.
    Args:
        instance_id (str): Unique identifier for the instance
        module (str): Name of the module to process
        submodule (str): Name of the submodule to process
        pattern_ids (list): List of pattern IDs to process
        demo (bool, optional): Flag to indicate if running in demo mode. Defaults to False.
    Returns:
        Dict[str, Dict]: A dictionary summarizing the execution results for each pattern ID.
    """
    instance = GlobalSettings.instance_by_id(instance_id)
    if not instance:
        raise ValueError(
            f"Instance with ID '{instance}' not found. Cannot proceed with {module} - {submodule} feature execution."
        )
    sub = Submodule(module=module, submodule=submodule, instance_id=instance_id)
    table_name = sub.get_data_table_name()
    instance_db = instance.settings.projectdb
    ddf = instance_db.download_table_or_query(table_name=table_name, demo=demo)

    if ddf is None or len(ddf) == 0:
        raise ValueError(
            f"No data found in table '{table_name}' for instance '{instance_id}'. Cannot proceed with  {module} - {submodule}  feature execution."
        )

    # Remove intercompany transactions
    intercompany_col = "IntercompanyFlag"
    if intercompany_col in ddf.columns:
        ddf = ddf[ddf[intercompany_col] != "True"]
    ddf = compute(ddf)

    features_to_run = get_features_to_run(module, submodule, pattern_ids)

    if not features_to_run:
        raise ValueError(
            f"No valid features found to run for module '{module}' and submodule '{submodule}' with the provided pattern IDs."
        )

    Status.INFO(
        f"Executing features for module '{module}' and submodule '{submodule}'",
        instance_id=instance_id,
        demo_data=demo,
    )
    feature_results, output_path = execute_feature(
        features_to_run, sub, ddf, instance_id
    )

    if not feature_results:
        raise ValueError("No feature execution results generated.")

    if not output_path:
        Status.INFO("No output file path generated. Skipping database upload.")
        return feature_results

    # get feature table name
    feature_table = (
        config.get("OUTPUT", "FEATURE_TABLE")
        .format(Module=sub.module, SubModule=sub.submodule)
        .replace("&", "")
        .replace(" ", "")
    )

    # Check if feature table exists and merge if necessary
    if instance_db.does_table_exist(feature_table):
        Status.INFO(
            f"Feature table '{feature_table}' exists. Merging new results with existing data."
        )
        existing_ddf = instance_db.download_table_or_query(table_name=feature_table)

        if existing_ddf is not None:

            new_ddf: dd.DataFrame = dd.read_parquet(output_path)

            # Get index column from config
            index_col = config.get("data", "INDEX")
            index_col = validate_column(column_name=index_col, df=new_ddf)

            existing_ddf = existing_ddf.set_index(index_col)

            if existing_ddf.index.name and new_ddf.index.name == index_col:
                # Merge existing and new dataframes by droping overlapping columns
                common_cols = [
                    col for col in new_ddf.columns if col in existing_ddf.columns
                ]
                if common_cols:
                    existing_ddf = existing_ddf.drop(columns=common_cols)

                merged_ddf = dd.merge(existing_ddf, new_ddf, on=index_col, how="outer")

                # Write merged dataframe to a new temporary file
                _, new_output_path = file_handler.get_new_file_name(
                    file_extension="parquet"
                )
                merged_ddf.to_parquet(new_output_path, engine="pyarrow")
                output_path = new_output_path
                Status.INFO(f"Merged feature scores saved to {output_path}")
            else:
                Status.WARNING(
                    f"Index column '{index_col}' not found. Skipping merge, overwriting table."
                )
        else:
            Status.WARNING(
                "Could not download existing feature scores table. Overwriting table."
            )

    # upload feature score to database
    if instance_db.upload_table(output_path, feature_table):
        Status.SUCCESS(f"Feature score uploaded successfully in {feature_table} table.")
    else:
        Status.FAILED(f"Feature score upload failed for {feature_table} table.")

    return feature_results


def execute_feature(
    features_to_run: Dict[str, Type[BaseFeature]],
    sub: Submodule,
    ddf: dd.DataFrame,
    instance_id: str,
) -> tuple[Dict[str, Dict], str]:
    """
    Execute a set of feature transformations against a Dask DataFrame, consolidate outputs,
    and persist the combined result to a parquet file.
    This function iterates over a mapping of pattern IDs to feature classes, instantiates
    each feature with the provided submodule and input Dask DataFrame, runs the feature's
    transform, and collects per-feature execution results. Feature execution status is
    reported via Status.* logging calls and each feature's update_execution_status method.
    All successfully produced Dask DataFrames are merged via combine_output_dfs and written
    to disk as a parquet file (pyarrow engine). The function returns a summary of per-feature
    results and the path to the written parquet file.
    Args:
        features_to_run (Dict[str, Type[BaseFeature]]): Mapping of pattern IDs to feature classes.
        sub (Submodule): The submodule context for feature execution.
        ddf (dd.DataFrame): Input Dask DataFrame to process.
        instance_id (str): The instance identifier for logging context.
    Returns:
        tuple[Dict[str, Dict], str]: A tuple containing:
            - A dictionary summarizing execution results per pattern ID.
            - The file path to the consolidated output parquet file.
    """

    feature_results: Dict[str, Dict] = {}
    output_dfs: List[dd.DataFrame] = []
    result: str = ""

    for pattern_id, feature_cls in features_to_run.items():
        Status.INFO(f"Starting feature execution for pattern ID '{pattern_id}'")
        feat_start = datetime.now(timezone.utc)
        feature: BaseFeature = feature_cls(sub)
        try:
            feature.update_execution_status("In Progress")
            output_ddf = feature.transform(ddf)
            if output_ddf is None or len(output_ddf) == 0:
                Status.WARNING(
                    f"Feature '{feature.__class__.__name__}' is Skipped",
                )
                feature.update_execution_status("Failed")
                feature_results[pattern_id] = {
                    "Skipped": "Reason: Disabled or no output generated"
                }
            else:
                output_dfs.append(output_ddf)
                feature_results[pattern_id] = {"Success"}

                feat_end = datetime.now(timezone.utc)
                feat_duration = (feat_end - feat_start).total_seconds()
                Status.SUCCESS(
                    f"Feature '{pattern_id}' executed successfully",
                    instance_id=instance_id,
                    feature_duration_seconds=feat_duration,
                )
                feature.update_execution_status("Completed")

        except Exception as fe:
            Status.FAILED(
                f"Feature execution failed for '{pattern_id}'",
                error=str(fe),
                instance_id=instance_id,
                traceback=True,
            )
            feature.update_execution_status("Failed")
            feature_results[pattern_id] = {"Failed": f"Reason: {str(fe)}"}

    # Merge outputs into a single Dask DataFrame
    consolidated_df: Optional[dd.DataFrame] = None
    consolidated_df = combine_output_dfs(output_dfs)

    if consolidated_df is not None:
        _, output_path = file_handler.get_new_file_name(file_extension="parquet")
        consolidated_df.to_parquet(output_path, engine="pyarrow")
        Status.INFO(f"Consolidated output feature dataframe available at {output_path}")
    else:
        Status.WARNING("No consolidated feature output DataFrame generated.")
        return feature_results, None

    result = output_path

    return feature_results, result


def get_features_to_run(
    module: str, submodule: str, pattern_ids: list
) -> Dict[str, Type[BaseFeature]]:
    """Get features to run based on module, submodule, and pattern IDs."""
    # Available patterns for the module and submodule
    Status.INFO(f"Patterns list:{pattern_ids}")

    feature_dict = FEATURE_REGISTRY.get(module, {}).get(submodule, {})
    # Filter features to run
    features_to_run = {}
    unreg = []

    for pid in pattern_ids:
        if pid not in feature_dict:
            unreg.append(pid)
            continue
        features_to_run[pid] = feature_dict[pid]

    if unreg:
        Status.WARNING(
            f"Pattern IDs {unreg} are not registered in the feature registry for module '{module}' and submodule '{submodule}'.Skipping."
        )

    return features_to_run


def combine_output_dfs(dfs: List[dd.DataFrame]) -> dd.DataFrame:
    """
    Combines a list of Dask DataFrames into a single DataFrame by merging on common columns.
    Returns:
        dd.DataFrame: The combined Dask DataFrame.
    """
    index: str = config.get("data", "INDEX")

    if not dfs:
        return None

    Status.INFO(f"Consolidating {len(dfs)} feature output DataFrames.")

    index = validate_column(column_name=index, df=dfs[0])

    combined_df: dd.DataFrame = dfs[0]
    for df in dfs[1:]:
        combined_df = dd.merge(
            combined_df,
            df,
            how="outer",
            on=index,
        )

    return combined_df
