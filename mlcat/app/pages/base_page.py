"""base_page.py — common interface for the feature pages.

Every feature page (Surface Energy, DFT Dataset) is a ``FeaturePage``. The
shell connects each page's signals to the shared bottom status bar, progress
bar and header chip, and reads the NAV_* metadata to build the left navigation
entry. Pages that own a project expose ``supports_project``.
"""
from __future__ import annotations

from PySide6 import QtWidgets, QtCore


class FeaturePage(QtWidgets.QWidget):
    # bubbled up to the shell's status bar / progress bar
    statusMessage = QtCore.Signal(str)
    progressChanged = QtCore.Signal(int, int, str)   # done, total, label
    busyChanged = QtCore.Signal(bool)
    # the page changed the shared Settings itself (the shell refreshes its chip)
    settingsChanged = QtCore.Signal()

    # left-nav metadata (override in subclasses)
    NAV_TITLE = "Page"
    NAV_GLYPH = "●"
    NAV_DESC = ""
    NAV_COLOR = "#2f6fed"

    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.s = settings

    # ── optional project hooks (Surface page overrides) ──
    def supports_project(self) -> bool:
        return False

    def new_project(self):
        pass

    def open_project(self, path: str):
        pass

    def prepare_save(self) -> bool:
        """Called by File → Save before the file dialog; False cancels the save
        (e.g. input that cannot be saved as shown, after asking the user)."""
        return True

    def save_project(self, path: str):
        pass

    def export_csv(self, path: str):
        pass

    # called when this page becomes the active one (optional)
    def on_activated(self):
        pass

    # called after the Settings dialog was accepted: mirror the new values in
    # any page controls that show them (optional)
    def sync_from_settings(self):
        pass

    # descriptions of the page's background jobs that are still running (the
    # shell asks before New / Open would discard them)
    def running_jobs(self) -> list:
        return []

    # called after the light/dark theme changed: re-render matplotlib views
    # (the VTK views follow the theme by themselves)
    def on_theme_changed(self):
        pass
