"""main_window.py — the mlcat application shell.

A single window with a left navigation sidebar (Surface Energy / DFT Dataset),
a header bar, a QStackedWidget of feature pages, and a shared bottom status
bar + progress bar. Each feature page is a FeaturePage that bubbles
status/progress/busy up to this shell. The File menu routes project actions to
whichever page is active (only the Surface Energy page supports them).
"""
from __future__ import annotations

import os

from PySide6 import QtWidgets, QtGui, QtCore

from mlcat import __version__
from .settings import Settings
from .settings_dialog import SettingsDialog
from . import theme
from .pages.surface_page import SurfacePage
from .pages.dataset_page import DatasetPage


APP_NAME = "mlcat"
APP_TAGLINE = "Surface energy & Wulff construction with machine-learning potentials"
APP_SUBTITLE = "Surface energy · Wulff · MLFF"


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} — {APP_TAGLINE}")
        self.setWindowIcon(theme.app_icon())
        self.resize(1300, 840)
        self.setMinimumSize(1040, 680)

        self.settings = Settings.load()
        self._apply_models_dir()

        # apply persisted 3-D viewer per-element colors/sizes before any view is built
        try:
            from . import viz
            viz.load_element_styles(self.settings)
        except Exception:
            pass

        # ── pages ──
        self.surface_page = SurfacePage(self.settings)
        self.dataset_page = DatasetPage(self.settings)
        self.pages: list = [self.surface_page, self.dataset_page]

        root = QtWidgets.QWidget(); root.setObjectName("RootWidget")
        hl = QtWidgets.QHBoxLayout(root); hl.setContentsMargins(0, 0, 0, 0); hl.setSpacing(0)

        hl.addWidget(self._build_sidebar())

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right); rl.setContentsMargins(0, 0, 0, 0); rl.setSpacing(0)
        rl.addWidget(self._build_header())

        self.stack = QtWidgets.QStackedWidget(); self.stack.setObjectName("PageBody")
        for p in self.pages:
            self.stack.addWidget(p)
            p.statusMessage.connect(self._on_status)
            p.progressChanged.connect(self._on_progress)
            p.busyChanged.connect(self._on_busy)
            p.settingsChanged.connect(self._refresh_chip)
        rl.addWidget(self.stack, 1)
        hl.addWidget(right, 1)

        self.setCentralWidget(root)

        self._build_menu()
        self._build_statusbar()

        self.nav.setCurrentRow(0)
        self._on_nav(0)
        old = getattr(self.settings, "migrated_model_from", None)
        load_error = getattr(self.settings, "load_error", None)
        if load_error:
            # settings.json was unreadable: it was set aside, defaults are in use
            self._on_status(f"Settings: {load_error}")
        elif old:
            # settings from a pre-release build named an archived checkpoint
            self.settings.save()
            self._on_status(f"Settings: the archived UMA model '{old}' was replaced by "
                            f"'{self.settings.model_name}' (the model used in the paper).")
        else:
            self._on_status("Ready.")

    # ── sidebar ──────────────────────────────────────────────────────────────
    def _build_sidebar(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QWidget(); panel.setObjectName("NavPanel")
        panel.setFixedWidth(232)
        v = QtWidgets.QVBoxLayout(panel); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)

        brand = QtWidgets.QLabel(APP_NAME); brand.setObjectName("NavBrand")
        sub = QtWidgets.QLabel(APP_SUBTITLE); sub.setObjectName("NavBrandSub")
        v.addWidget(brand); v.addWidget(sub)

        self.nav = QtWidgets.QListWidget(); self.nav.setObjectName("NavSidebar")
        self.nav.setIconSize(QtCore.QSize(28, 28))
        self.nav.setFocusPolicy(QtCore.Qt.NoFocus)
        for p in self.pages:
            kind = getattr(p, "NAV_ICON", "")
            icon = (theme.make_feature_icon(kind, p.NAV_COLOR) if kind
                    else theme.make_nav_icon(p.NAV_GLYPH, p.NAV_COLOR))
            it = QtWidgets.QListWidgetItem(icon, p.NAV_TITLE)
            it.setSizeHint(QtCore.QSize(0, 46))
            self.nav.addItem(it)
        self.nav.currentRowChanged.connect(self._on_nav)
        v.addWidget(self.nav, 1)

        foot = QtWidgets.QLabel(f"v{__version__} · runs locally")
        foot.setObjectName("NavFooter")
        v.addWidget(foot)
        return panel

    # ── header ───────────────────────────────────────────────────────────────
    def _build_header(self) -> QtWidgets.QWidget:
        bar = QtWidgets.QWidget(); bar.setObjectName("HeaderBar"); bar.setFixedHeight(60)
        h = QtWidgets.QHBoxLayout(bar); h.setContentsMargins(20, 8, 16, 8); h.setSpacing(10)

        titles = QtWidgets.QVBoxLayout(); titles.setSpacing(0)
        self.page_title = QtWidgets.QLabel("…"); self.page_title.setObjectName("AppTitle")
        self.page_sub = QtWidgets.QLabel(""); self.page_sub.setObjectName("AppSubtitle")
        titles.addWidget(self.page_title); titles.addWidget(self.page_sub)
        h.addLayout(titles)
        h.addStretch(1)

        self.chip = QtWidgets.QLabel("…"); self.chip.setObjectName("Chip")
        h.addWidget(self.chip)

        self.theme_btn = QtWidgets.QPushButton(); self.theme_btn.setObjectName("IconBtn")
        self.theme_btn.setToolTip("Toggle light / dark theme")
        self.theme_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(self._toggle_theme)
        h.addWidget(self.theme_btn)

        gear = QtWidgets.QPushButton("⚙"); gear.setObjectName("IconBtn")
        gear.setToolTip("Preferences")
        gear.setCursor(QtCore.Qt.PointingHandCursor)
        gear.clicked.connect(self._settings)
        h.addWidget(gear)

        self._refresh_chip()
        self._refresh_theme_btn()
        return bar

    def _build_statusbar(self):
        sb = self.statusBar()
        self.status_lbl = QtWidgets.QLabel("Ready.")
        sb.addWidget(self.status_lbl, 1)
        self.prog = QtWidgets.QProgressBar()
        self.prog.setFixedWidth(240); self.prog.setTextVisible(True)
        self.prog.setVisible(False)
        sb.addPermanentWidget(self.prog)

    # ── menus ────────────────────────────────────────────────────────────────
    def _build_menu(self):
        mb = self.menuBar()
        m_file = mb.addMenu("&File")
        self._act(m_file, "New project", self._new, "Ctrl+N")
        self._act(m_file, "Open project…", self._open, "Ctrl+O")
        self._act(m_file, "Save project…", self._save, "Ctrl+S")
        m_file.addSeparator()
        self._act(m_file, "Export results CSV…", self._export_csv)
        m_file.addSeparator()
        self._act(m_file, "Exit", self.close)

        m_view = mb.addMenu("&View")
        self._act(m_view, "Toggle light / dark", self._toggle_theme, "Ctrl+T")

        m_set = mb.addMenu("&Settings")
        self._act(m_set, "Preferences…", self._settings)

        m_help = mb.addMenu("&Help")
        self._act(m_help, "About", self._about)

    def _act(self, menu, text, slot, shortcut=None):
        a = QtGui.QAction(text, self)
        a.triggered.connect(slot)
        if shortcut:
            a.setShortcut(shortcut)
        menu.addAction(a)
        return a

    # ── navigation ─────────────────────────────────────────────────────────────
    def _on_nav(self, row: int):
        if row < 0 or row >= len(self.pages):
            return
        self.stack.setCurrentIndex(row)
        p = self.pages[row]
        self.page_title.setText(p.NAV_TITLE)
        self.page_sub.setText(p.NAV_DESC)
        try:
            p.on_activated()
        except Exception:
            pass

    def _active_page(self):
        return self.pages[self.stack.currentIndex()]

    # ── status / progress bridges ──────────────────────────────────────────────
    def _on_status(self, msg: str):
        self.status_lbl.setText(msg)

    def _on_progress(self, done: int, total: int, label: str):
        count = f"{done}/{total}" if total and total > 0 else ""
        if total and total > 0:
            self.prog.setRange(0, total); self.prog.setValue(done)
        else:
            self.prog.setRange(0, 0)   # indeterminate
        # the bar is narrow: show the label shortened (the status line next to
        # it shows it in full) and always keep the count readable
        fm = self.prog.fontMetrics()
        room = max(40, self.prog.width() - fm.horizontalAdvance(f"  {count}") - 18)
        short = fm.elidedText(label, QtCore.Qt.ElideRight, room) if label else ""
        if count:
            self.prog.setFormat(f"{short}  {count}" if short else count)
        else:
            self.prog.setFormat(short or "Working…")
        self.prog.setVisible(True)
        if label:
            self.status_lbl.setText(label)

    def _on_busy(self, flag: bool):
        if flag:
            self.prog.setRange(0, 0)
            self.prog.setVisible(True)
        else:
            self.prog.setVisible(False)
            self.prog.reset()

    # ── theme ──────────────────────────────────────────────────────────────────
    def _toggle_theme(self):
        from . import viz
        self.settings.theme = "dark" if self.settings.theme == "light" else "light"
        theme.apply_theme(QtWidgets.QApplication.instance(), self.settings.theme)
        viz.set_dark(self.settings.theme == "dark")
        self.settings.save()
        self._refresh_theme_btn()
        # re-render the matplotlib plots of EVERY page (not only the visible one,
        # else the other page keeps the old background)
        for p in self.pages:
            try:
                p.on_theme_changed()
            except Exception:
                pass
        self._on_status(f"{self.settings.theme.capitalize()} theme.")

    def _refresh_theme_btn(self):
        self.theme_btn.setText("☾" if self.settings.theme == "light" else "☀")

    def _refresh_chip(self):
        b = getattr(self.settings, "backend", "uma")
        name = self.settings.model_name if b == "uma" else b
        # Show the CONFIGURED device string only — do NOT call resolved_device()
        # here: for device="auto" it imports torch + torch.cuda.is_available(),
        # which can stall the first window paint / headless smoke for minutes.
        # UMA and OCP slab relaxations follow Settings → Device; MACE has its own
        # device setting; EMT and xTB always run on the CPU.
        if b in ("emt", "xtb"):
            dev = "cpu"
        elif b == "mace":
            dev = getattr(self.settings, "mace_device", "cpu")
        else:
            dev = getattr(self.settings, "device", "auto")
        self.chip.setText(f"  {name} · {str(dev).upper()}  ")

    # ── project actions (route to active page) ─────────────────────────────────
    def _need_project_page(self):
        p = self._active_page()
        if not p.supports_project():
            QtWidgets.QMessageBox.information(
                self, "Not available here",
                "Projects (save/load/CSV) are available on the Surface Energy page.")
            return None
        return p

    def _confirm_discard_jobs(self, p, action: str) -> bool:
        """Replacing the project stops the page's running jobs and discards their
        results: ask first."""
        jobs = p.running_jobs()
        if not jobs:
            return True
        ans = QtWidgets.QMessageBox.question(
            self, "Calculation running",
            "Still running: " + "; ".join(jobs) + f".\n\n{action} stops it and "
            "discards its results. Continue?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        return ans == QtWidgets.QMessageBox.Yes

    def _new(self):
        p = self._need_project_page()
        if p and self._confirm_discard_jobs(p, "Starting a new project"):
            p.new_project()

    def _remember_dir(self, path: str):
        """Later file dialogs start in the folder of the last project/CSV file."""
        d = os.path.dirname(os.path.abspath(path))
        if os.path.isdir(d):
            self.settings.last_dir = d

    def _open(self):
        p = self._need_project_page()
        if not p:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open project", self.settings.last_dir, "Project (*.seproj *.json)")
        if not path:
            return
        if not self._confirm_discard_jobs(p, "Opening a project"):
            return
        try:
            p.open_project(path)
            self._remember_dir(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Open failed",
                f"{os.path.basename(path)} could not be read as an mlcat project "
                f"({type(e).__name__}: {e}).\n\nThe current session was not changed.")

    def _save(self):
        p = self._need_project_page()
        if not p:
            return
        if not p.prepare_save():
            self._on_status("Project not saved.")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save project", self.settings.last_dir, "Project (*.seproj)")
        if not path:
            return
        if not path.endswith(".seproj"):
            path += ".seproj"
        try:
            p.save_project(path)
            self._remember_dir(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Save failed", str(e))

    def _export_csv(self):
        p = self._need_project_page()
        if not p:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export results CSV", self.settings.last_dir, "CSV (*.csv)")
        if not path:
            return
        if not path.lower().endswith(".csv"):
            path += ".csv"
        try:
            p.export_csv(path)
            self._remember_dir(path)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Export failed", str(e))

    # ── settings / misc ────────────────────────────────────────────────────────
    def _apply_models_dir(self):
        """Push the model folder + UMA device from Settings into the backend."""
        try:
            from mlcat.core import optimizer
            optimizer.set_models_dir(self.settings.resolved_models_dir())
            optimizer.set_device(getattr(self.settings, "device", "auto"))
        except Exception:
            pass

    def _settings(self):
        dlg = SettingsDialog(self.settings, self)
        accepted = dlg.exec()
        dlg.deleteLater()            # do not keep a hidden dialog per opening
        if accepted:
            self._apply_models_dir()
            # pages mirror backend/model/task etc. in their own controls
            for p in self.pages:
                try:
                    p.sync_from_settings()
                except Exception:
                    pass
            self._refresh_chip()
            self._on_status("Settings saved.")

    def _about(self):
        QtWidgets.QMessageBox.about(
            self, "About mlcat",
            f"<b>{APP_NAME}</b> {__version__} — {APP_TAGLINE}<br><br>"
            "Desktop app for surface-energy prediction of (intermetallic) crystals "
            "with pretrained machine-learning force fields (fairchem UMA; optional "
            "EMT / MACE / xTB / OCP backends): slab generation, relaxation, three "
            "surface-energy methods and Wulff construction, plus a direct "
            "MLFF-versus-DFT energy/force benchmark. Runs locally on your "
            "machine.<br><br>"
            "Methods: J. Li, G. Sly, M. J. Janik (Penn State), \"Leveraging "
            "Pretrained Machine Learning Models for Surface Energy Prediction and "
            "Wulff Construction of Intermetallic Nanoparticles\".<br>"
            "MIT License.")

    def closeEvent(self, ev):
        self.settings.save()
        self._shutdown_workers()
        # finalise all VTK render windows BEFORE Qt destroys the widgets, else VTK
        # cleans up dead window handles -> 'wglMakeCurrent failed' spam / hang.
        try:
            from . import viz
            viz.close_3d_views()
        except Exception:
            pass
        super().closeEvent(ev)

    def _shutdown_workers(self):
        """Stop any background QThreads so we don't 'destroy while running' / hang."""
        from PySide6.QtCore import QThread
        cands = list(self.pages)
        sp = getattr(self, "surface_page", None)
        if sp is not None:
            cands += [getattr(sp, n) for n in dir(sp) if n.startswith("tab_")]
        for obj in cands:
            for attr in ("worker", "fworker"):
                w = getattr(obj, attr, None)
                if isinstance(w, QThread) and w.isRunning():
                    try:
                        if hasattr(w, "stop"):
                            w.stop()
                    except Exception:
                        pass
                    if not w.wait(3000):
                        try:
                            w.terminate(); w.wait(1000)
                        except Exception:
                            pass
