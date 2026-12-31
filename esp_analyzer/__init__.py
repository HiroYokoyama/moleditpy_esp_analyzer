"""Plugin entry points and metadata for the ESP Analyzer plugin."""

import logging
import ntpath
import os

PLUGIN_NAME = "ESP Analyzer"
PLUGIN_VERSION = "0.1.10"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Electrostatic potential (ESP) analysis of wavefunction files (.wfn, .wfx): "
    "evaluates the exact quantum-mechanical electrostatic potential analytically on "
    "electron-density isosurfaces, renders the color-mapped 3D surface, and reports "
    "quantitative surface statistics and extrema."
)
PLUGIN_CATEGORY = "Analysis"
PLUGIN_TAGS = ["Analysis", "DFT", "Wavefunction"]
PLUGIN_DEPENDENCIES = []
PLUGIN_OPTIONAL_DEPENDENCIES = []
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"
PLUGIN_SUPPORTED_PYTHON_VERSION = ">=3.9"
PLUGIN_LICENSE = "LGPL-3.0-or-later"

WINDOW_ID = "esp_analyzer"
_LOG = logging.getLogger(__name__)


def _current_wfn_file(context):
    """Return the host's current file path if it is an existing .wfn/.wfx file."""
    get_file = getattr(context, "get_current_file", None)
    path = get_file() if callable(get_file) else None
    if (
        isinstance(path, str)
        and os.path.splitext(path)[1].lower() in (".wfn", ".wfx")
        and os.path.isfile(path)
    ):
        return path
    return None


def _same_path(first, second):
    return bool(first and second) and os.path.normcase(
        os.path.abspath(first)
    ) == os.path.normcase(os.path.abspath(second))


def _open_window(context, auto_load=False):
    """Show the window, reusing an open one."""
    from .gui import EspDialog, discard

    window = context.get_window(WINDOW_ID)
    visible = False
    if window is not None:
        try:
            visible = window.isVisible()
        except RuntimeError:
            window = None
    if window is None or not visible:
        old, window = window, EspDialog(context, context.get_main_window())
        context.register_window(WINDOW_ID, window)
        if old is not None:
            try:
                discard(old)
            except RuntimeError:
                pass
    window.show()
    window.raise_()
    window.activateWindow()
    if auto_load:
        current = _current_wfn_file(context) or window.newer_file
        if (
            current
            and not _same_path(current, window.path)
            and not _same_path(current, window.results_for)
        ):
            window.load_file(current)
    return window


def _find_files(path, project):
    """The existing files for *path* of a project: beside *project* first, then *path*.

    A copied project then uses its own copy, not the file of the old folder.
    """
    beside = os.path.join(os.path.dirname(project or ""), ntpath.basename(path))
    found = [c for c in (beside if project else "", path) if os.path.isfile(c)]
    if len(found) == 2 and _same_path(*found):
        found.pop()
    return found


def initialize(context):
    """Register the menu entry, the project handlers and the reset handler."""

    # Entry of the project that could not be restored; saving must not lose it.
    unread = {}

    def handle_reset():
        unread.clear()
        window = context.get_window(WINDOW_ID)
        try:
            if window is not None and not window.opening:
                window.close()
        except RuntimeError as exc:  # the Qt object is already gone
            _LOG.warning("ESP Analyzer: closing the window on reset failed: %s", exc)

    def save_state():
        window = context.get_window(WINDOW_ID)
        try:
            state = window.state_for_project() if window is not None else {}
        except RuntimeError:
            state = {}
        if state:
            unread.clear()
        return state or dict(unread)

    def load_state(state):
        unread.clear()
        path = state.get("wfn") if isinstance(state, dict) else None
        if not isinstance(path, str) or not path:
            return
        unread.update(state)
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda: reopen(path, state))

    def reopen(path, state):
        if unread != state:  # another document was opened meanwhile
            return
        found = _find_files(path, context.get_current_file())
        if not found:
            context.show_status_message(
                f"ESP Analyzer: {ntpath.basename(path)} was not found. "
                "Its settings stay in the project."
            )
            return
        window = _open_window(context)
        if any(window.restore(candidate, state) for candidate in found):
            unread.clear()

    context.register_save_handler(save_state)
    context.register_load_handler(load_state)
    context.register_document_reset_handler(handle_reset)
    context.add_menu_action(
        "Analysis/Wavefunction/ESP Analyzer...",
        lambda: _open_window(context, auto_load=True),
    )
