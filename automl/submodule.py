# # Copyright (C) KonaAI - All Rights Reserved
"""This module is used to create the AutoML submodule class"""
import json
import os
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

from intelligence_base.utils.conf import Setup
from intelligence_base.utils.status import Status
from intelligence_base.utils.submodule import Submodule as BaseSubmodule
from pydantic import Field

from automl.ml_params import MLParameters
from automl.questionnaire import TemplateQuestion
from automl.utils import config as automl_config


class AutoMLSubmodule(BaseSubmodule):
    """
    AutoML Submodule.

    This follows the new lifecycle:
    - No __init__
    - Pure Pydantic construction
    - Factory method for creation
    - Explicit configuration loading
    """

    active_model: Optional[str] = Field(None)
    alert_status: Optional[str] = Field(None)

    concern_questionnaire: Optional[List[TemplateQuestion]] = Field(
        default_factory=list
    )
    no_concern_questionnaire: Optional[List[TemplateQuestion]] = Field(
        default_factory=list
    )

    template_id: Optional[int] = Field(None)
    ml_params: Optional[MLParameters] = Field(default_factory=MLParameters)

    def __init__(self, module: str, submodule: str, instance_id: str, **data: Any):
        super().__init__(**data)
        self.module = module
        self.submodule = submodule
        self.instance_id = instance_id
        self.load_configuration()

    def __get_automl_file_path(self) -> str:
        if not self.instance_id:
            raise ValueError(
                "AutoMLSubmodule.instance_id is None. Object is not properly initialized."
            )

        file_name = automl_config.get("QUESTIONNAIRE", "FILE_NAME")
        return os.path.join(Setup().db_path, self.instance_id, file_name)

    def load_configuration(self) -> None:
        """Load the configuration from the file."""
        try:
            file_path = self.__get_automl_file_path()
            if not os.path.exists(file_path):
                # First-time run: nothing to load
                return

            with open(file_path, encoding="utf-8") as f:
                data_list = json.load(f)

            if not data_list or not isinstance(data_list, list):
                return

            config_dict: Dict = next(
                (
                    obj
                    for obj in data_list
                    if obj.get("module") == self.module
                    and obj.get("submodule") == self.submodule
                ),
                None,
            )
            if not config_dict:
                return

            self.active_model = config_dict.get("active_model", None)
            self.alert_status = config_dict.get("alert_status", None)
            self.concern_questionnaire = [
                TemplateQuestion(**item)
                for item in config_dict.get("concern_questionnaire", [])
            ]
            self.no_concern_questionnaire = [
                TemplateQuestion(**item)
                for item in config_dict.get("no_concern_questionnaire", [])
            ]
            self.template_id = config_dict.get("template_id", None)
            ml_params_dict = config_dict.get("ml_params", {})
            self.ml_params = MLParameters(**ml_params_dict)

        except Exception as _e:
            Status.FAILED(
                "Error loading submodule automl configuration",
                error=_e,
                module=self.module,
                submodule=self.submodule,
                instance_id=self.instance_id,
            )

    # ------------------------------------------------------------------
    # Save configuration helpers
    # ------------------------------------------------------------------

    def __configuration_present(self) -> Tuple[bool, Optional[Dict]]:
        file_path = self.__get_automl_file_path()

        if not os.path.exists(file_path):
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump([], f, indent=4)
            return False, None

        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)

        for obj in data:
            if obj["module"] == self.module and obj["submodule"] == self.submodule:
                return True, obj

        return False, None

    def save_configuration(self) -> bool:
        """Save the current configuration to the file."""
        try:
            file_path = self.__get_automl_file_path()
            present, _ = self.__configuration_present()

            with open(file_path, encoding="utf-8") as f:
                data = json.load(f)

            if present:
                for i, obj in enumerate(data):
                    if (
                        obj["module"] == self.module
                        and obj["submodule"] == self.submodule
                    ):
                        data[i] = self.model_dump(by_alias=False)
                        break
            else:
                data.append(self.model_dump(by_alias=False))

            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)

            return True

        except Exception as _e:
            Status.FAILED(
                "Error saving submodule automl configuration",
                error=_e,
                module=self.module,
                submodule=self.submodule,
                instance_id=self.instance_id,
            )
            return False

    # ------------------------------------------------------------------
    # Legacy API
    # ------------------------------------------------------------------

    def set_active_model(self, model_name: str) -> bool:
        """Set the active model for the submodule and save the configuration."""
        self.active_model = model_name
        return self.save_configuration()

    def __eq__(self, value):
        if not isinstance(value, AutoMLSubmodule):
            return False
        return (
            self.module == value.module
            and self.submodule == value.submodule
            and self.instance_id == value.instance_id
        )

    def __str__(self):
        return (
            f"AutoML Module: {self.module} - "
            f"Submodule: {self.submodule} - "
            f"Instance Id: {self.instance_id}"
        )

    def __repr__(self):
        return self.__str__()


# Backward compatibility
Submodule = AutoMLSubmodule
