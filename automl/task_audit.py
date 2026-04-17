# # Copyright (C) KonaAI - All Rights Reserved
"""Helpers for updating training and ETL workflow audit tables."""
from datetime import datetime

from intelligence_base.utils.global_config import GlobalSettings
from intelligence_base.utils.status import Status

_TRAIN_AUDIT_TABLE = "[App].[AutoMLTrainAudit]"
_ETL_WORKFLOW_TABLE = "[App].[ETLWorkflowStages]"

TASK_STATUS_INPROGRESS = 3
TASK_STATUS_COMPLETED = 4
TASK_STATUS_FAILED = 5


def update_train_audit(
    instance_id: str,
    task_id: str,
    task_status: int,
    status_message: str = "",
    experiment_id: str = None,
    experiment_name: str = None,
    training_start_time: datetime = None,
    training_end_time: datetime = None,
) -> None:
    """Update the AutoMLTrainAudit table with the current training task status."""
    try:
        instance = GlobalSettings.instance_by_id(instance_id)
        if not instance:
            return

        safe_message = status_message.replace("'", "''") if status_message else ""
        fields = [
            f"TaskStatus = {task_status}",
            f"StatusMessage = '{safe_message}'",
        ]
        if experiment_id is not None:
            fields.append(f"ExperimentID = '{experiment_id}'")
        if experiment_name is not None:
            safe_name = str(experiment_name).replace("'", "''")
            fields.append(f"ExperimentName = '{safe_name}'")
        if training_start_time is not None:
            fields.append(f"TrainingStartTime = '{training_start_time.isoformat()}'")
        if training_end_time is not None:
            fields.append(f"TrainingEndTime = '{training_end_time.isoformat()}'")

        query = (
            f"UPDATE {_TRAIN_AUDIT_TABLE} "
            f"SET {', '.join(fields)} "
            f"WHERE TaskId = '{task_id}'"
        )
        instance.settings.masterdb.execute_query(query)
    except Exception as _e:
        Status.FAILED(
            "Failed to update train audit status",
            error=_e,
            task_id=task_id,
            task_status=task_status,
        )


def update_etl_workflow_stage(
    instance_id: str,
    task_id: str,
    task_status: int,
) -> None:
    """Update ETLWorkflowStages status for the prediction pipeline task."""
    if not task_id:
        return
    try:
        instance = GlobalSettings.instance_by_id(instance_id)
        if not instance:
            return

        query = (
            f"UPDATE {_ETL_WORKFLOW_TABLE} "
            f"SET Status = {task_status} "
            f"WHERE TaskId = '{task_id}'"
        )
        instance.settings.masterdb.execute_query(query)
    except Exception as _e:
        Status.FAILED(
            "Failed to update ETL workflow stage status",
            error=_e,
            task_id=task_id,
            task_status=task_status,
        )
