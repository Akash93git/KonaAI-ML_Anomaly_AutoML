# # Copyright (C) KonaAI - All Rights Reserved
"""
This module provides the UI and backend logic for managing feature detection tests"""
import asyncio

from intelligence_base.utils.conf import Setup
from intelligence_base.utils.global_config import GlobalSettings
from intelligence_base.utils.metadata import Metadata
from intelligence_base.utils.status import Status
from nicegui import run
from nicegui import ui
from sqlalchemy import text

from admin import theme
from admin.components.spinners import create_overlay_spinner
from automl.submodule import Submodule
from features.tasks import run_feature_task
from features.UI.filters_thresholds_ui import open_customize_dialog
from features.utils import config
from task_queue import TaskQueue


def feature_management():
    """Main function to run the app"""
    with theme.frame("Feature Management"):
        ui.markdown("# Feature Management")

        # Show active instance
        if GlobalSettings().active_instance_id:
            instance_obj = GlobalSettings.instance_by_id(
                GlobalSettings().active_instance_id
            )
            if instance_obj:
                with ui.grid(columns=3).classes("w-full gap-1 items-start"):
                    for label, value in [
                        ("Active Instance ID", instance_obj.instance_id),
                        ("Client Name", instance_obj.client_name),
                        ("Project Name", instance_obj.project_name),
                    ]:
                        with ui.column().classes("gap-1"):
                            ui.label(label).classes("text-sm text-gray-500")
                            ui.label(value).classes("text-base font-semibold")
            else:
                ui.label("No active instance found").classes("text-red-500")
            md: Metadata = Metadata(GlobalSettings().active_instance_id)
            all_modules = md.modules

            def update_submodules():
                selected_submodule.options = md.get_submodule_names(
                    selected_module.value
                )
                selected_submodule.update()
                sections_area.clear()

            selected_module = (
                ui.select(
                    label="Select Module",
                    options=all_modules,
                    on_change=lambda: update_submodules(),  # pylint: disable=unnecessary-lambda
                )
                .classes("w-full")
                .props("outlined")
            )

            selected_submodule = (
                ui.select(label="Select Submodule", options=[])
                .classes("w-full")
                .props("outlined")
            ).on_value_change(
                lambda: sections_area.clear()  # pylint: disable=unnecessary-lambda
            )

            select_btn = ui.button(text="Select")
            sections_area = ui.column().classes("w-full gap-2")
            select_btn.on_click(
                lambda: (
                    show_tests(
                        selected_module.value, selected_submodule.value, sections_area
                    )
                )
            )
        else:
            ui.notify("Please activate an instance to continue", type="negative")
            return


@ui.refreshable_method
async def show_tests(module: str, submodule: str, display_area: ui.column):
    """
    Displays the tests available for the selected module and submodule.
    """
    display_area.clear()
    spinner = create_overlay_spinner("")

    sub = Submodule(
        module=module,
        submodule=submodule,
        instance_id=GlobalSettings().active_instance_id,
    )

    with display_area:

        _demo = (
            ui.select(
                label="Run Feature with sample data",
                options=[False, True],
                value=False,
            )
            .classes("w-full border-2 rounded-md")
            .props("outlined")
        )

        rows = await run.io_bound(lambda: fetch_patterns(module, submodule))
        await asyncio.sleep(1)  # Yield control to allow UI to update

        if not rows:
            ui.notify(
                "No tests available for this module or submodule.", type="warning"
            )
            spinner.close()
            return

        table = (
            ui.table(
                columns=[
                    {
                        "name": "PatternID",
                        "label": "Pattern ID",
                        "field": "PatternID",
                        "align": "left",
                    },
                    {
                        "name": "PatternDescriptionLong",
                        "label": "Description",
                        "field": "PatternDescriptionLong",
                        "align": "left",
                    },
                    {
                        "name": "IsEnabled",
                        "label": "Enabled",
                        "field": "IsEnabled",
                        "align": "left",
                    },
                    {
                        "name": "Customize",
                        "label": "Configuration",
                        "field": "Customize",
                        "align": "center",
                    },
                    {
                        "name": "Run",
                        "label": "Run",
                        "field": "Run",
                        "align": "center",
                    },
                ],
                rows=rows,
                row_key="PatternID",
            )
            .classes("w-full")
            .props("flat bordered")
        )

        table.add_slot(
            "body-cell-IsEnabled",
            """
        <q-td :props="props">
            <q-toggle v-model="props.row.IsEnabled"
                    color="primary" size="sm"
                    @update:model-value="val => $parent.$emit('toggle-enabled',{row: props.row, value: val})"/>
            </q-td>""",
        )

        # use slot for the customize column to inject the button
        table.add_slot(
            "body-cell-Customize",
            """<q-td key='customize':props='props'>
                    <q-btn size="sm" flat dense color="blue" label="View Configuration"
                    @click="() =>$parent.$emit('customize', props.row)"/>
                </q-td>""",
        )

        # Handler for when that customize button is clicked
        async def handle_customize(e):
            await open_customize_dialog(e.args, sub)

        async def handle_toggle(e):
            await update_enabled(e)

        table.on("customize", handle_customize)
        table.on("toggle-enabled", handle_toggle)

        # slot for run column
        table.add_slot(
            "body-cell-Run",
            """
            <q-td key='Run':props='props'>
                <q-btn size="sm" round dense color = "primary" icon="play_arrow"
                @click="() =>$parent.$emit('Run', props.row)"/>
            </q-td>""",
        )

        async def handle_run(e):
            if not e.args.get("IsEnabled"):
                ui.notify("Please enable toggle to run the feature", type="warning")
                return
            await _run_feature_task(module, submodule, e.args["PatternID"], _demo.value)

        table.on("Run", handle_run)

        # Add a batch run button to run all features for this submodule at once
        ui.row().classes("w-full justify-end")
        ui.button(
            "Run All Features",
            icon="play_circle",
            color="primary",
            on_click=lambda: _run_batch_feature_task(module, submodule, _demo.value),
        ).classes("px-3 py-1")

        ui.space().classes("mb-8")

    spinner.close()


async def _run_feature_task(module: str, submodule: str, pattern_id: str, demo: bool):
    """
    Executes a feature task for a given pattern ID.
    """
    spinner = create_overlay_spinner(f"Starting execution for {pattern_id}...")
    try:
        await run.io_bound(
            lambda: _submit_feature_task(module, submodule, pattern_id, demo)
        )
        await asyncio.sleep(1)  # Simulation delay
        ui.notify(f"Feature Execution started for '{pattern_id}'", type="positive")
    except Exception as e:
        Status.FAILED(f"Feature Execution Failed for '{pattern_id}'", error=e)
        ui.notify("Something went wrong. Check logs", type="negative")
    finally:
        spinner.close()


def _submit_feature_task(module: str, submodule: str, pattern_id: str, demo: bool):
    """Synchronous helper to submit feature task."""
    task = run_feature_task.delay(
        GlobalSettings().active_instance_id, module, submodule, [pattern_id], demo
    )
    # add task id to tracker file
    task_name = (
        config.get("TASK", "FEATURE_PIPELINE_KEY")
        .format(Module=module)
        .replace("&", "")
        .replace(" ", "")
    )
    task_queue = TaskQueue(GlobalSettings().active_instance_id)
    task_queue.add_task(task_name, task.id)


async def _run_batch_feature_task(module: str, submodule: str, demo: bool):
    """
    Run a batch feature execution task for a specific module/submodule.
    """
    spinner = create_overlay_spinner(f"Starting batch execution for {module}...")
    try:
        instance_id = GlobalSettings().active_instance_id
        if not instance_id:
            ui.notify("No active instance selected.", type="negative")
            return

        # Check for patterns first (fast enough to keep in main thread or move if needed)
        # But get_pattern_ids calls fetch_patterns which hits DB. Should be offloaded.
        # We'll offload the whole submission logic.

        await run.io_bound(
            lambda: _submit_batch_feature_task(module, submodule, demo, instance_id)
        )
        await asyncio.sleep(1)  # Simulation delay
        ui.notify(
            f"Feature Execution Started for {module}-{submodule}", type="positive"
        )

    except Exception as e:
        Status.FAILED(
            f"Batch Feature Execution Failed for module={module}, submodule={submodule}",
            error=e,
        )
        ui.notify("Something went wrong. Check logs", type="negative")
    finally:
        spinner.close()


def _submit_batch_feature_task(
    module: str, submodule: str, demo: bool, instance_id: str
):
    """Synchronous helper to submit batch feature task."""
    pattern_ids = get_pattern_ids(module, submodule)
    if not pattern_ids:
        raise ValueError("No features found to run.")

    task = run_feature_task.delay(instance_id, module, submodule, pattern_ids, demo)
    # persist task id in TaskQueue
    task_name = (
        config.get("TASK", "FEATURE_PIPELINE_KEY")
        .format(Module=module)
        .replace("&", "")
        .replace(" ", "")
    )
    task_queue = TaskQueue(instance_id)
    task_queue.add_task(task_name, task.id)


async def update_enabled(e):
    """
    Updates the enabled status of a pattern in the database based on a UI event.
    """
    spinner = create_overlay_spinner("Updating status...")
    try:
        pattern_id = e.args["row"]["PatternID"]
        value = 1 if e.args["value"] else 0
        label_text = "enabled" if value else "disabled"

        await run.io_bound(lambda: _update_enabled_db(pattern_id, value))
        await asyncio.sleep(1)  # Simulation delay

        ui.notify(f"Pattern ID '{pattern_id}' is {label_text}.", type="positive")
    except Exception as ex:
        ui.notify(f"Error updating status: {str(ex)}", type="negative")
    finally:
        spinner.close()


def _update_enabled_db(pattern_id: str, value: int):
    """Synchronous helper to update enabled status in DB."""
    instance = GlobalSettings.instance_by_id(GlobalSettings().active_instance_id)
    instance_db = instance.settings.projectdb
    engine = instance_db.engine(timeout_hrs=36)
    query = text("UPDATE model.patterns SET IsEnabled =:val WHERE PatternID = :pid")
    with engine.begin() as conn:
        conn.execute(query, {"val": value, "pid": pattern_id})


def fetch_patterns(module_name: str, submodule_name: str):
    """
    Fetches pattern details from the database for the given module and submodule.
    """
    gs = Setup().global_constants
    pattern_filters = {}
    pattern_table = gs.get("TEST_PATTERNS", {}).get("PATTERN_TABLE")
    if not pattern_table:
        ui.notify("Pattern table not configured.", type="negative")
        return []

    instance = GlobalSettings.instance_by_id(GlobalSettings().active_instance_id)
    if not instance:
        ui.notify("No active instance found.", type="negative")
        return []

    instance_db = instance.settings.projectdb
    engine = instance_db.engine(timeout_hrs=36)
    if engine is None:
        raise ConnectionError(
            "Database engine could not be created. Please check the database connection settings."
        )

    param_cols = [f"Parameters{i}" for i in range(1, 6)]
    query = f"SELECT PatternID, PatternDescriptionLong, IsEnabled,  {', '.join(param_cols)} FROM {pattern_table} WHERE Module = '{module_name}' AND SubModule = '{submodule_name}' AND kri ='Anomaly'"

    with engine.begin() as conn:
        cursor = conn.connection.cursor()
        cursor.execute(query)
        columns = [col[0] for col in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]

        for row in rows:
            row["IsEnabled"] = bool(row["IsEnabled"])
            row["Customize"] = "View Configuration"
            pattern_filters[row["PatternID"]] = {
                f"Parameters{i}": row.get(f"Parameters{i}")
                for i in range(1, 6)
                if row.get(f"Parameters{i}")
            }
    return rows


def get_pattern_ids(module: str, submodule: str) -> list[str]:
    """
    Retrieves all pattern IDs for a given module and submodule from database.
    Args:
        module (str): The module name
        submodule (str): The submodule name
    Returns:
        list: A list of pattern IDs
    """
    rows = fetch_patterns(module, submodule)
    if not rows:
        ui.notify(
            f"No features found to run  for module '{module}' and submodule '{submodule}'.",
            type="warning",
        )
        return []

    pattern_ids = [row["PatternID"] for row in rows]
    return pattern_ids
