# # Copyright (C) KonaAI - All Rights Reserved
"""Feature Detection API Endpoints"""
from typing import Optional

from fastapi import APIRouter
from fastapi import Body
from fastapi import Depends
from fastapi import Header
from fastapi import HTTPException
from intelligence_base.butler.api_setup import validate_token
from intelligence_base.tools.common_tools import is_uuid4
from intelligence_base.utils.api_response import APIResponse
from intelligence_base.utils.global_config import GlobalSettings
from intelligence_base.utils.status import Status

from features.tasks import run_feature_task
from features.UI.feature_management import get_pattern_ids

feature_router = APIRouter(tags=["Features"])


# Response Models
class TaskResponse(APIResponse):
    """Response class to handle features."""

    client_id: str = None
    project_id: str = None
    module: str = None
    submodule: str = None
    task_id: Optional[str] = None


@feature_router.post(
    "/execute_one",
    response_model=TaskResponse,
    dependencies=[Depends(validate_token)],
)
async def execute_single_feature(
    module: str = Header(..., alias="Module"),
    submodule: str = Header(..., alias="Submodule"),
    client_id: str = Header(..., alias="clientId"),
    project_id: str = Header(..., alias="projectId"),
    pattern_id: str = Body(..., embed=True),
):
    """
    Run a single feature by pattern_id asynchronously using celery.
    """
    try:
        if not all([is_uuid4(client_id), is_uuid4(project_id)]):
            raise HTTPException(
                status_code=400, detail="Invalid client or project ID format"
            )
        instance = GlobalSettings.instance_by_client_project(client_id, project_id)
        if not instance:
            return APIResponse().assign_status(
                status=Status.NOT_FOUND(
                    "Instance not found", client_id=client_id, project_id=project_id
                )
            )
        response = TaskResponse(
            client_id=client_id,
            project_id=project_id,
            module=module,
            submodule=submodule,
        )
        task = run_feature_task.delay(
            instance_id=instance.instance_id,
            module=module,
            submodule=submodule,
            pattern_ids=[pattern_id],
        )
        s = Status.INFO("Created Feature Execution Task", task_id=task.task_id)
        return response.assign_status(status=s, task_id=task.task_id)
    except Exception as e:
        s = Status.FAILED("Can not create Feature execution Task", error=str(e))
        return APIResponse().assign_status(
            status=s,
            task_id=None,
        )


@feature_router.post(
    "/execute_all",
    response_model=TaskResponse,
    dependencies=[Depends(validate_token)],
)
async def execute_all_features(
    module: str = Header(..., alias="Module"),
    submodule: str = Header(..., alias="Submodule"),
    client_id: str = Header(..., alias="clientId"),
    project_id: str = Header(..., alias="projectId"),
):
    """
    Run all registered features/tests for the given client/project.
    """
    try:
        if not all([is_uuid4(client_id), is_uuid4(project_id)]):
            raise HTTPException(
                status_code=400, detail="Invalid client or project ID format"
            )
        instance = GlobalSettings.instance_by_client_project(client_id, project_id)
        if not instance:
            return APIResponse().assign_status(
                status=Status.NOT_FOUND(
                    "Instance not found", client_id=client_id, project_id=project_id
                )
            )
        response = TaskResponse(
            client_id=client_id,
            project_id=project_id,
            module=module,
            submodule=submodule,
        )
        pattern_ids = get_pattern_ids(module, submodule)
        if not pattern_ids:
            return APIResponse().assign_status(
                status=Status.NOT_FOUND(
                    f"No features found for module '{module}' and submodule '{submodule}'",
                    client_id=client_id,
                    project_id=project_id,
                ),
                task_id=None,
            )
        task = run_feature_task.delay(
            instance_id=instance.instance_id,
            module=module,
            submodule=submodule,
            pattern_ids=pattern_ids,
        )
        s = Status.INFO("Created Features Execution Task", task_id=task.task_id)
        return response.assign_status(status=s, task_id=task.task_id)
    except Exception as e:
        s = Status.FAILED("Can not Create Features Execution Task", error=str(e))
        return APIResponse().assign_status(status=s, task_id=None)
