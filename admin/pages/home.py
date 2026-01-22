# # Copyright (C) KonaAI - All Rights Reserved
"""_summary_ This module contains the home page"""
from nicegui import ui

from admin import theme


def home():
    """
    Renders the home page of the KonaAI Intelligence Server with a welcome label and logo.

    This function uses the NiceGUI library to create a styled home page. It displays a welcome
    message and a logo image that is dynamically loaded based on a configuration setting. The
    elements are styled with a custom theme frame and layout classes to ensure proper positioning
    and styling.
    """

    with theme.frame("Home"):
        # Add spacing above the label to move it down
        ui.label("Welcome to the KonaAI Intelligence Server").classes(
            "text-lg font-bold mt-16"
        )
