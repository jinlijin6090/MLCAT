"""mlcat.cli — entry point of the ``mlcat`` command and ``python -m mlcat``.

* no command, ``gui [Qt options]``, or ``--selftest`` → the desktop app;
* ``info`` / ``slabs`` / ``run`` / ``vasp`` / ``wulff`` → the command-line tools
  (no GUI, see ``mlcat.api.cli``); ``mlcat --help`` lists them.
"""
from __future__ import annotations

import os
import sys

HEADLESS_COMMANDS = ("info", "slabs", "run", "vasp", "wulff")


def gui_main():
    """Launch the desktop GUI (``mlcat-gui`` / ``mlcat`` with no command)."""
    try:
        from PySide6 import QtWidgets, QtCore
    except ImportError:
        print("The mlcat GUI needs PySide6 and the viewer packages. From the mlcat "
              "source folder: pip install \".[gui]\" (or use the conda environment.yml).\n"
              "The command-line tools work without them: mlcat --help", file=sys.stderr)
        sys.exit(1)

    # High-DPI friendly defaults
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")

    from mlcat.app.main_window import MainWindow
    from mlcat.app import theme, viz
    from mlcat.app.settings import Settings

    # Make Windows show our taskbar icon (not python.exe's) by giving the
    # process an explicit AppUserModelID before any window is created.
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("mlcat.app")
        except Exception:
            pass

    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("mlcat")
    app.setOrganizationName("mlcat")
    app.setWindowIcon(theme.app_icon())

    mode = Settings.load().theme
    theme.apply_theme(app, mode)
    viz.set_dark(mode == "dark")

    win = MainWindow()
    win.show()

    # `--selftest` builds + shows the window then quits (CI / launcher check).
    if "--selftest" in sys.argv:
        print("[mlcat] self-test: window built OK, theme =", mode)
        QtCore.QTimer.singleShot(1500, app.quit)

    rc = app.exec()
    from mlcat.app import release_widgets
    release_widgets()      # before interpreter exit (PySide6 6.12 crash on exit)
    sys.exit(rc)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "gui":
        sys.argv = [sys.argv[0]] + args[1:]
        return gui_main()
    if args and (args[0] in HEADLESS_COMMANDS
                 or (args[0].startswith("-") and args[0] != "--selftest")):
        # commands, --help/--version, and any other flag (argparse reports a typo
        # such as --hlep instead of silently opening the GUI)
        from mlcat.api.cli import main as headless_main
        sys.exit(headless_main(args))
    if args and not args[0].startswith("-"):
        print(f"mlcat: unknown command {args[0]!r}. Commands: "
              f"{', '.join(HEADLESS_COMMANDS)} (see mlcat --help); "
              f"no command (or 'gui') opens the desktop app.", file=sys.stderr)
        sys.exit(2)
    # no command (or only GUI flags such as --selftest): the desktop app
    return gui_main()


if __name__ == "__main__":
    main()
