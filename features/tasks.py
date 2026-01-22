# # Copyright (C) KonaAI - All Rights Reserved
"""Feature Detection Tasks"""
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from typing import Dict

from intelligence_base.tools.application_callback import APPLICATION_STATUS
from intelligence_base.tools.application_callback import call_etl_update_endpoint
from intelligence_base.utils.global_config import GlobalSettings
from intelligence_base.utils.notification import EmailNotification
from intelligence_base.utils.status import Status

from automl.submodule import Submodule
from features.run_feature import run_feature_pipeline
from worker import celery

# Soft time limit for task in seconds (36 hours)
SOFT_TIME_LIMIT_SECONDS = int(timedelta(hours=36).total_seconds())


def calculate_duration_hours(start_time, end_time=None):
    """
    Utility function to calculate duration in hours between two datetime objects.
    If end_time is not provided, uses current UTC time.
    """
    if end_time is None:
        end_time = datetime.now(timezone.utc)
    return (end_time - start_time).total_seconds() / (60 * 60)


@celery.task(
    name="Feature - Execution",
    soft_time_limit=SOFT_TIME_LIMIT_SECONDS,
    bind=True,
)
def run_feature_task(
    self,
    instance_id: str,
    module: str,
    submodule: str,
    pattern_ids: list,
    demo: bool = False,
):  # pylint: disable = too-many-positional-arguments
    """Execute feature calculation tasks for detection.
    This function manages the execution of feature calculations for specified module and submodule,
    handles notifications, and tracks execution status.
    Args:
        instance_id (str): Unique identifier for the instance
        module (str): Name of the module to process
        submodule (str): Name of the submodule to process
        pattern_ids (list): List of pattern IDs to process
        demo (bool, optional): Flag to indicate if running in demo mode. Defaults to False.
    Returns:
        dict: Status dictionary containing:
            - Task status (success/failed)
            - Task ID
            - Instance ID
            - Execution timestamps
            - Duration (for successful runs)
            - Feature calculation results
            - Error details (if failed)
    Raises:
        Exception: Any exception during feature calculation is caught, logged and notified
    Notes:
        - Uses EmailNotification for status updates
        - Tracks execution time and calculates duration
        - Handles both successful and failed scenarios
        - Returns detailed status information in dictionary format
    """

    task_id = getattr(getattr(self, "request", None), "id", None)
    start_time = datetime.now(timezone.utc)

    instance = GlobalSettings.instance_by_id(instance_id)
    if not instance:
        raise ValueError(
            f"Instance with ID {instance_id} not found. Cannot execute feature task."
        )

    submodule_obj = Submodule(module, submodule, instance_id)

    notifier = EmailNotification(instance_id=instance_id)
    s = Status.INFO(
        f"Starting Features Execution for {module} - {submodule}",
        task_id=task_id,
        instance_id=instance_id,
        start_time=start_time,
    )
    notifier.add_content(
        f"Starting Features Execution for {module} - {submodule}", s.to_dict()
    )
    notifier.send(f"Features Execution Started for {module} - {submodule}")
    try:
        # update etl endpoint
        call_etl_update_endpoint(
            endpoint=instance.settings.feature_callback_endpoint,
            instance=instance,
            submodule=submodule_obj,
            task_id=task_id,
            status=APPLICATION_STATUS.IN_PROGRESS,
            description="feature",
        )
        feature_results: Dict[str, Dict] = run_feature_pipeline(
            instance_id=instance_id,
            module=module,
            submodule=submodule,
            pattern_ids=pattern_ids,
            demo=demo,
        )

        if any(("Failed" in v) for v in feature_results.values()):
            call_etl_update_endpoint(
                endpoint=instance.settings.feature_callback_endpoint,
                instance=instance,
                submodule=submodule_obj,
                task_id=task_id,
                status=APPLICATION_STATUS.FAILED,
                description="feature",
            )
            s = Status.FAILED(
                f"Features Execution Completed with Failures for {module} - {submodule}",
                task_id=task_id,
                instance_id=instance_id,
                feature_results=feature_results,
            )
            notifier.add_content(
                f"Features Execution Completed with Failures for {module} - {submodule}",
                s.to_dict(),
            )
            if s.log_file_path:
                notifier.attach(s.log_file_path)
            notifier.send(
                f"Features Execution Completed with Failures for {module} - {submodule}"
            )
        else:
            call_etl_update_endpoint(
                endpoint=instance.settings.feature_callback_endpoint,
                instance=instance,
                submodule=submodule_obj,
                task_id=task_id,
                status=APPLICATION_STATUS.SUCCESS,
                description="feature",
            )
            s = Status.SUCCESS(
                f"Features execution completed for {module} - {submodule}",
                task_id=task_id,
                instance_id=instance_id,
                start_time=start_time,
                end_time=datetime.now(timezone.utc),
                duration_hours=calculate_duration_hours(start_time),
                feature_results=feature_results,
            )
            notifier.add_content(
                f"Features Execution Successful for {module} - {submodule}",
                s.to_dict(),
            )
            notifier.send(
                f"Features Execution Completed Successfully for {module} - {submodule}"
            )

        return s.task_status()

    except Exception as e:
        call_etl_update_endpoint(
            endpoint=instance.settings.feature_callback_endpoint,
            instance=instance,
            submodule=submodule_obj,
            task_id=task_id,
            status=APPLICATION_STATUS.FAILED,
            description="feature",
        )
        s = Status.FAILED(
            f"Features Execution failed for {module}-{submodule}",
            task_id=task_id,
            module=module,
            submodule=submodule,
            instance_id=instance_id,
            start_time=start_time,
            end_time=datetime.now(timezone.utc),
            error=str(e),
            traceback=True,
        )
        notifier.add_content(
            f"Features Execution Failed for {module} - {submodule}", s.to_dict()
        )
        if s.log_file_path:
            notifier.attach(s.log_file_path)
        notifier.send(f"Features Execution Failed for {module} - {submodule}")

        return s.task_status()
