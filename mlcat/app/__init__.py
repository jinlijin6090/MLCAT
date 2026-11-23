"""mlcat.app — the PySide6 desktop GUI (shell, pages, tabs, viewers, workers)."""

from mlcat import __version__  # noqa: F401  (single source of truth)


def release_widgets():
    """Delete every top-level widget now, while the interpreter is fully alive.

    Call it after the last use of the GUI (after ``app.exec()`` returns, or at
    the end of a headless script). PySide6 6.12.0 leaves a widget that was added
    to a layout without a parent yet (``row = QHBoxLayout(); row.addWidget(b)``)
    marked as Python-owned after Qt re-parents it. A slot lambda on such a widget
    that captures its window keeps the window alive until interpreter exit, and
    PySide's exit-time cleanup then destroys it re-entrantly: a segmentation
    fault or "pure virtual method called" abort after an otherwise clean run.
    Deleting the windows explicitly first avoids that; on other PySide6
    versions it is just an orderly shutdown.
    """
    import gc

    from PySide6 import QtCore, QtWidgets

    if QtWidgets.QApplication.instance() is None:
        return
    for w in QtWidgets.QApplication.topLevelWidgets():
        if w.parent() is None:
            w.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
