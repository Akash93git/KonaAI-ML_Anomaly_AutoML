# # Copyright (C) KonaAI - All Rights Reserved
"""This module contains the training data validation UI"""
from nicegui import ui

from automl.fetch_data import ModelData
from automl.submodule import Submodule


@ui.refreshable_method
async def show_question_selection(sub: Submodule, opened: bool = False):
    """
    Displays a UI card for validating minimum training data requirements.

    Args:
        sub (Submodule): An instance of the Submodule class.
        opened (bool): Whether the expansion panel is open by default.
    """
    with (
        ui.expansion(text="Training Data Validation", icon="assessment", value=opened)
        .classes("w-full border-2 rounded-md")
        .props("outlined")
    ):
        with ui.card().classes("w-full p-4"):
            with ui.row().classes("items-center gap-3"):
                ui.icon("assessment").classes("text-2xl")
                ui.label("Minimum data requirement Validation").classes(
                    "text-lg font-semibold mb-0"
                )

            with ui.row().classes("items-center gap-4"):
                ui.button(
                    "Run Check",
                    icon="play_circle_filled",
                    on_click=lambda: run_check(),  # pylint: disable=unnecessary-lambda
                )

            with ui.row().classes("items-center gap-4"):
                concern_count = ui.label("Concern Records: -").classes("font-medium")
                no_concern_count = ui.label("No Concern Records: -").classes(
                    "font-medium"
                )
                total_count = ui.label("Total Records: -").classes("font-medium")

            with ui.row().classes("items-center gap-4 mt-2"):
                min_for_class_label = ui.label(
                    "Minimum records required per class: -"
                ).classes("text-sm")
                total_min_label = ui.label("Minimum total records required: -").classes(
                    "text-sm"
                )

            pass_fail_label = ui.markdown("**Status:** -").classes("mt-3")

            def run_check():
                """Function to run the minimum data requirement check"""
                try:
                    data = ModelData(submodule_obj=sub)
                    validation_result: ModelData.TrainingDataValidationResult = (
                        data.min_data_validator()
                    )
                    if validation_result is None:
                        return

                    concern_count.set_text(
                        f"Concern Records: {validation_result.total_concern_records}"
                    )
                    no_concern_count.set_text(
                        f"No Concern Records: {validation_result.total_no_concern_records}"
                    )
                    total_count.set_text(
                        f"Total Records: {validation_result.total_training_data}"
                    )
                    min_for_class_label.set_text(
                        f"Minimum records required per class: {validation_result.min_data_per_class}"
                    )
                    total_min_label.set_text(
                        f"Minimum total records required: {validation_result.min_training_data}"
                    )
                    pass_fail = (
                        "Sufficient Training Data"
                        if validation_result.has_min_training_data
                        else "Insufficient Training Data"
                    )
                    pass_fail_label.set_content(f"**Status:** {pass_fail}")
                except Exception as e:
                    pass_fail_label.set_content(f"**Status:** Check Failed - {str(e)}")
                    pass_fail_label.classes(remove="text-green-600", add="text-red-600")
