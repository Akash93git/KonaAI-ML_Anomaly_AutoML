# # Copyright (C) KonaAI - All Rights Reserved
"""This module provides UI to manage filters and thresholds configuration."""
import asyncio

from intelligence_base.utils.conf import Setup
from intelligence_base.utils.global_config import GlobalSettings
from nicegui import run
from nicegui import ui
from sqlalchemy import text

from admin.components.spinners import create_overlay_spinner
from automl.submodule import Submodule

OPERATOR_MAP = {
    "=": "EqualTo",
    "<>": "Not EqualTo",
    "LIKE": "Contains",
    "NOT LIKE": "Not Contains",
    "<": "LessThan",
    "<=": "LessThanOrEqualTo",
    ">": "GreaterThan",
    ">=": "GreaterThanOrEqualTo",
    "Between": "Between",
}

pattern_filters = {}
pattern_thresholds = {}

# Module-level constants
MAX_FILTERS = 10
ARITHMETIC_OPS = {
    "=": "EqualTo",
    "!=": "Not EqualTo",
    "<": "LessThan",
    "<=": "LessThanOrEqualTo",
    ">": "GreaterThan",
    ">=": "GreaterThanOrEqualTo",
}
THRESHOLD_PARAM_PREFIX = "Thresholdparam1"
THRESHOLD_FIELDS = ["ColName", "Operator", "Value", "Datatype"]


def parse_filter_expression(expression: str) -> tuple[str, str, str] | None:
    """Parses a SQL filter expression back into its feature, operator, and value components."""
    if not expression:
        return None

    # Sort operators by length to match longest first (e.g. '>=' before '>')
    sorted_ops = sorted(
        OPERATOR_MAP.keys(),
        key=lambda k: len(k),  # pylint: disable=unnecessary-lambda
        reverse=True,
    )

    expression_upper = expression.upper()

    for op in sorted_ops:
        # We use the upper case version of the operator for matching
        op_upper = op.upper()
        token = f" {op_upper} "

        if token in expression_upper:
            split_index = expression_upper.find(token)

            feature = expression[:split_index].strip()
            raw_value = expression[split_index + len(token) :].strip()
            value2 = ""
            display_op = OPERATOR_MAP.get(op, op)  # Default to mapped value

            if op_upper in ("LIKE", "NOT LIKE"):
                clean_val = raw_value.strip("'")

                if clean_val.startswith("%") and clean_val.endswith("%"):
                    display_op = "Contains" if op_upper == "LIKE" else "Not Contains"
                    value = clean_val[1:-1]  # Remove both %
                elif clean_val.startswith("%"):
                    display_op = "Ends With" if op_upper == "LIKE" else "Not Ends With"
                    value = clean_val[1:]  # Remove leading %
                elif clean_val.endswith("%"):
                    display_op = (
                        "Starts With" if op_upper == "LIKE" else "Not Starts With"
                    )
                    value = clean_val[:-1]  # Remove trailing %
                else:
                    display_op = "Contains" if op_upper == "LIKE" else "Not Contains"
                    value = clean_val

            elif op_upper == "BETWEEN":
                # Check for AND case-insensitive
                upper_val = raw_value.upper()
                if " AND " in upper_val:
                    and_index = upper_val.find(" AND ")
                    v1 = raw_value[:and_index].strip().strip("'")
                    v2 = raw_value[and_index + 5 :].strip().strip("'")
                    value = v1
                    value2 = v2
                else:
                    value = raw_value.strip("'")
            else:
                value = raw_value.strip("'")

            return feature, display_op, value, value2

    # If no operator found, something is wrong with the stored expression
    print(f"Warning: Could not parse expression: {expression}")
    return None


async def open_customize_dialog(row_data, sub: Submodule):
    """
    Opens a dialog for customizing filters and thresholds for a test pattern.

    Args:
        row_data: Dictionary containing pattern data including PatternID
        sub: Submodule instance for accessing module-specific data
    """
    spinner = create_overlay_spinner("Loading configuration...")
    await asyncio.sleep(0.1)  # Allow UI to render spinner

    try:
        # State management
        class DialogState:
            """
            DialogState manages the state of a dialog interface for feature management.
            """

            def __init__(self):
                self.active_tab = "filters"
                self.filter_rows = []
                self.threshold_rows = []
                self.column_mapping = {}

        state = DialogState()

        # Load existing data
        await run.io_bound(lambda: _load_existing_filters(row_data["PatternID"], state))
        await run.io_bound(
            lambda: _load_existing_thresholds(row_data["PatternID"], state)
        )

        # Load column mapping
        mapping = await run.io_bound(lambda: _load_column_mapping(sub))
        state.column_mapping = mapping

        # Create dialog
        with ui.dialog() as dialog, ui.card().classes("w-full max-w-4xl"):
            # Store row_data in dialog for access by reset function
            dialog.row_data = row_data

            _create_dialog_header(row_data["PatternID"])
            _create_tab_buttons(state, dialog)
            _create_content_area(state, dialog)
            _create_action_buttons(dialog)

        dialog.open()

    except Exception as e:
        ui.notify(f"Error loading dialog: {str(e)}", type="negative")
    finally:
        spinner.close()


def _load_existing_filters(pattern_id: str, state):
    """Load existing filters from database for the given pattern."""
    # If cached, use it
    if pattern_id in pattern_filters:
        saved_filters = pattern_filters[pattern_id]
    else:
        # Otherwise, fetch from DB
        instance = GlobalSettings.instance_by_id(GlobalSettings().active_instance_id)
        engine = instance.settings.projectdb.engine(timeout_hrs=36)
        saved_filters = {}

        with engine.begin() as conn:
            query = text(
                """
                SELECT Parameters1, Parameters2, Parameters3, Parameters4, Parameters5,
                       Parameters6, Parameters7, Parameters8, Parameters9, Parameters10
                FROM model.patterns WHERE PatternID = :pattern_id
            """
            )
            result = conn.execute(query, {"pattern_id": pattern_id}).fetchone()
            if result:
                for i, expr in enumerate(result, 1):
                    saved_filters[f"Parameters{i}"] = expr or ""

        # Cache them for reuse
        pattern_filters[pattern_id] = saved_filters

    # Parse and rebuild filter rows
    for param_key in sorted(saved_filters.keys()):
        expression = saved_filters[param_key]
        if expression:
            parsed = parse_filter_expression(expression)
            if parsed:
                feature, operator, value, value2 = parsed
                state.filter_rows.append(
                    {
                        "feature": feature,
                        "operator": operator,
                        "value": value,
                        "value2": value2,
                    }
                )


def _load_existing_thresholds(pattern_id: str, state):
    """Load existing thresholds from database for the given pattern."""
    # If cached, use it
    if pattern_id in pattern_thresholds:
        saved_thresholds = pattern_thresholds[pattern_id]
    else:
        # Otherwise, fetch from DB
        instance = GlobalSettings.instance_by_id(GlobalSettings().active_instance_id)
        engine = instance.settings.projectdb.engine(timeout_hrs=36)
        saved_thresholds = []

        with engine.begin() as conn:
            # Construct query for 5 thresholds * 4 columns
            select_parts = []
            for i in range(1, 6):
                select_parts.extend(
                    [
                        f"Thresholdparam{i}ColName",
                        f"Thresholdparam{i}Operator",
                        f"Thresholdparam{i}Value",
                        f"Thresholdparam{i}Datatype",
                    ]
                )

            query = text(
                f"SELECT {', '.join(select_parts)} FROM model.patterns WHERE PatternID = :pattern_id"
            )
            result = conn.execute(query, {"pattern_id": pattern_id}).fetchone()

            if result:
                for i in range(1, 6):
                    # Calculate indices for this threshold group
                    base_idx = (i - 1) * 4
                    col_name = result[base_idx]
                    operator = result[base_idx + 1]
                    value = result[base_idx + 2]
                    datatype = result[base_idx + 3]

                    if col_name or value:
                        saved_thresholds.append(
                            {
                                "ColName": col_name or "",
                                "Operator": operator or "",
                                "Value": value or "",
                                "Datatype": datatype or "",
                            }
                        )

        # Cache them for reuse
        pattern_thresholds[pattern_id] = saved_thresholds

    # Update state with loaded thresholds
    state.threshold_rows = saved_thresholds


def _load_column_mapping(sub: Submodule) -> dict[str, str]:
    """Load column mapping (Actual -> Display) from database."""
    try:
        global_constants = Setup().global_constants
        metadata_table = global_constants.get("MAPPING", {}).get("UDM_MAPPING_TABLE")
        display_col = global_constants.get("MAPPING", {}).get("DISPLAY_NAME_COLUMN")
        to_col = global_constants.get("MAPPING", {}).get("TO_COLUMN_TO_BE_REPLACED")
        to_table_col = global_constants.get("MAPPING", {}).get("TO_TABLE")
        to_table_value = sub.get_data_table_name()

        instance = GlobalSettings.instance_by_id(GlobalSettings().active_instance_id)
        engine = instance.settings.projectdb.engine(timeout_hrs=36)

        with engine.begin() as conn:
            query = text(
                f"SELECT {display_col}, {to_col} FROM {metadata_table} "
                f"WHERE {to_table_col} = :to_table_value AND ({display_col} <> '') AND ({to_col} <> '')"
            )
            result = conn.execute(query, {"to_table_value": to_table_value}).fetchall()

        if not result:
            return {}

        # We want Actual -> Display, so key=to_col (index 1), value=display_col (index 0)
        return {row[1]: row[0] for row in result}
    except Exception as e:
        print(f"Error loading column mapping: {e}")
        return {}


def _create_dialog_header(pattern_id: str):
    """Create the dialog header."""
    ui.label(f"Configuration - Pattern ID: {pattern_id}").classes(
        "text-lg font-bold mb-4"
    )


def _create_tab_buttons(state, dialog):
    """Create filter and threshold tab buttons."""
    with ui.row().classes("w-full gap-2 items-center"):
        # Tab buttons
        filters_btn = (
            ui.button(
                "Filters", on_click=lambda: _switch_to_tab("filters", state, dialog)
            )
            .classes("px-4 py-2")
            .props("outline")
        )

        thresholds_btn = (
            ui.button(
                "Thresholds",
                on_click=lambda: _switch_to_tab("thresholds", state, dialog),
            )
            .classes("px-4 py-2")
            .props("outline")
        )

        ui.space()

        # Store references for updates
        dialog.filters_btn = filters_btn
        dialog.thresholds_btn = thresholds_btn


def _create_content_area(state, dialog):
    """Create the main content area for filters and thresholds."""
    # Filters container
    dialog.filters_container = ui.column().classes("w-full gap-3 mt-4")

    # Thresholds container
    dialog.thresholds_container = ui.column().classes("w-full gap-3 mt-4")

    # Initial render
    _render_filters(state, dialog)
    _render_thresholds(state, dialog)

    dialog.filters_container.visible = True
    dialog.thresholds_container.visible = False


def _create_action_buttons(dialog):
    """Create close button."""
    with ui.row().classes("w-full justify-end gap-2 mt-6"):
        ui.button("Close", on_click=dialog.close, icon="close").classes(
            "px-6 py-2"
        ).props("outline")


def _switch_to_tab(tab_name: str, state, dialog):
    """Switch between filters and thresholds tabs."""
    state.active_tab = tab_name
    _update_ui_visibility(state, dialog)


def _update_ui_visibility(state, dialog):
    """Update UI visibility based on active tab."""
    if state.active_tab == "filters":
        dialog.filters_container.visible = True
        dialog.thresholds_container.visible = False
    else:
        dialog.filters_container.visible = False
        dialog.thresholds_container.visible = True


def _render_filters(state, dialog):
    """Render the filters interface."""
    dialog.filters_container.clear()

    if not state.filter_rows:
        with dialog.filters_container:
            ui.label("No filters defined.").classes("text-gray-500")
        return

    with dialog.filters_container:
        # Info text
        ui.label(" *Filters are combined using AND logic").classes(
            "text-xs text-red-500 mt-1"
        )

        for idx, row in enumerate(state.filter_rows):
            with ui.row().classes("w-full items-center flex-nowrap"):
                # Filter number
                ui.label(f"Filter {idx + 1}:").classes("font-medium w-16")

                # Feature selection
                feat_val = row.get("feature") or ""
                feat_label = state.column_mapping.get(feat_val)

                if not feat_label:
                    # Case insensitive lookup
                    for k, v in state.column_mapping.items():
                        if k.lower() == feat_val.lower():
                            feat_label = v
                            break

                if not feat_label:
                    feat_label = feat_val

                ui.input(
                    label="Filter",
                    value=feat_label,
                ).classes(
                    "w-1/4"
                ).props("outlined dense").disable()

                # Operator selection
                op_val = row.get("operator") or ""
                op_label = OPERATOR_MAP.get(op_val, op_val)
                ui.input(
                    label="Operator",
                    value=op_label,
                ).classes(
                    "w-1/6"
                ).props("outlined dense").disable()

                # Value input(s)
                if row.get("operator") == "Between":
                    with ui.row().classes("grow gap-2 flex-nowrap items-center"):
                        ui.input(
                            label="From",
                            value=row.get("value") or "",
                        ).classes(
                            "grow min-w-0"
                        ).props("outlined dense").disable()

                        ui.input(
                            label="To",
                            value=row.get("value2") or "",
                        ).classes(
                            "grow min-w-0"
                        ).props("outlined dense").disable()
                else:
                    ui.input(
                        label="Value",
                        value=row.get("value") or "",
                    ).classes(
                        "w-1/5"
                    ).props("outlined dense").style(
                        "overflow:hidden; white-space:nowrap; text-overflow:ellipsis;"
                    ).disable()


def _render_thresholds(state, dialog):
    """Render the thresholds interface."""
    dialog.thresholds_container.clear()

    if not state.threshold_rows:
        with dialog.thresholds_container:
            ui.label("No thresholds defined.").classes("text-gray-500")
        return

    with dialog.thresholds_container:

        with ui.row().classes("w-full items-center justify-between mb-4"):
            ui.label("Threshold Configuration").classes("font-medium")

        for idx, row in enumerate(state.threshold_rows):
            with ui.row().classes("w-full items-center"):
                # Amount column (disabled)
                ui.label(f"Threshold {idx + 1}:").classes("font-medium w-20")

                col_val = row.get("ColName", "")
                col_label = state.column_mapping.get(col_val)

                if not col_label:
                    # Case insensitive lookup
                    for k, v in state.column_mapping.items():
                        if k.lower() == str(col_val).lower():
                            col_label = v
                            break

                if not col_label:
                    col_label = col_val

                ui.input(value=col_label).classes("w-1/3").props(
                    "outlined dense"
                ).disable()

                # Operator selection
                op_val = row.get("Operator") or ""
                op_label = ARITHMETIC_OPS.get(op_val, op_val)
                ui.input(
                    label="Operator",
                    value=op_label,
                ).classes(
                    "w-1/5"
                ).props("outlined dense").disable()

                # Value Input
                ui.input(
                    label="Value",
                    value=row.get("Value", ""),
                ).classes(
                    "w-1/5"
                ).props("outlined dense").disable()
