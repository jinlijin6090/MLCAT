"""settings_dialog.py — edit and persist application settings."""
from __future__ import annotations

import os

from PySide6 import QtWidgets, QtCore

from .settings import UMA_MODELS, TASKS, BACKENDS, MACE_MODELS, MACE_MODEL_HELP, XTB_METHODS


def _row(*widgets, stretch_first=True) -> QtWidgets.QWidget:
    """Widgets side by side in one form row, without extra layout margins
    (default margins would squeeze the line edits / buttons in the row)."""
    w = QtWidgets.QWidget()
    h = QtWidgets.QHBoxLayout(w); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(6)
    for i, x in enumerate(widgets):
        h.addWidget(x, 1 if (i == 0 and stretch_first) else 0)
    return w


class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, settings, parent=None):
        super().__init__(parent)
        self.s = settings
        self.setWindowTitle("Settings")
        self.setMinimumWidth(460)

        outer = QtWidgets.QVBoxLayout(self)
        # the form scrolls when the screen is small (laptop / high DPI scaling);
        # OK / Cancel stay visible below it
        self._scroll = QtWidgets.QScrollArea(); self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        inner = QtWidgets.QWidget(); v = QtWidgets.QVBoxLayout(inner)
        v.setContentsMargins(0, 0, 4, 0); v.setSpacing(8)

        # ── force field ──
        gb_ff = QtWidgets.QGroupBox("Force field")
        form = QtWidgets.QFormLayout(gb_ff)
        self.backend = QtWidgets.QComboBox(); self.backend.addItems(BACKENDS)
        self.backend.setCurrentText(getattr(self.s, "backend", "uma"))
        form.addRow("Backend:", self.backend)

        self.model = QtWidgets.QComboBox(); self.model.addItems(UMA_MODELS)
        if self.s.model_name and self.model.findText(self.s.model_name) < 0:
            # keep a persisted custom/local checkpoint name selectable (and shown
            # truthfully) instead of silently switching to the first list entry
            self.model.addItem(self.s.model_name)
        self.model.setCurrentText(self.s.model_name)
        self.model.setToolTip("UMA checkpoint. Loaded from '<Models folder>/<name>.pt' "
                              "if present, else downloaded from the gated facebook/UMA "
                              "Hugging Face repo (accept the license + log in first).")
        form.addRow("UMA model:", self.model)

        self.task = QtWidgets.QComboBox(); self.task.addItems(TASKS)
        self.task.setCurrentText(self.s.task_name)
        form.addRow("Task:", self.task)

        self.device = QtWidgets.QComboBox(); self.device.addItems(["auto", "cuda", "cpu"])
        self.device.setCurrentText(self.s.device)
        form.addRow("Device:", self.device)

        self.fmax = QtWidgets.QDoubleSpinBox(); self.fmax.setRange(0.001, 5.0)
        self.fmax.setDecimals(3); self.fmax.setSingleStep(0.01); self.fmax.setValue(self.s.fmax)
        form.addRow("fmax (eV/Å):", self.fmax)

        self.steps = QtWidgets.QSpinBox(); self.steps.setRange(1, 100000); self.steps.setValue(self.s.max_steps)
        form.addRow("Max steps:", self.steps)
        v.addWidget(gb_ff)

        # ── model files + Materials Project ──
        gb_data = QtWidgets.QGroupBox("Model files && Materials Project")
        form = QtWidgets.QFormLayout(gb_data)
        self.models_dir = QtWidgets.QLineEdit(self.s.models_dir)
        self.models_dir.setPlaceholderText("folder with local <model>.pt checkpoints (offline)")
        b_md = QtWidgets.QPushButton("Browse…")
        b_md.clicked.connect(self._browse_models)
        form.addRow("Models folder:", _row(self.models_dir, b_md))

        self.mp = QtWidgets.QLineEdit(self.s.mp_api_key)
        self.mp.setEchoMode(QtWidgets.QLineEdit.PasswordEchoOnEdit)
        b_clear = QtWidgets.QPushButton("Clear")
        b_clear.setToolTip("Clear the saved Materials Project key. Click OK afterwards to "
                           "persist an empty key (the secret leaves config/settings.json).")
        b_clear.clicked.connect(self.mp.clear)
        form.addRow("MP API key:", _row(self.mp, b_clear))
        if os.environ.get("MLCAT_MP_API_KEY", "").strip():
            hint = QtWidgets.QLabel("MLCAT_MP_API_KEY is set — the environment key is used; "
                                    "any key saved here is ignored and blanked on save.")
            hint.setObjectName("Hint"); hint.setWordWrap(True)
            form.addRow("", hint)
        v.addWidget(gb_data)

        # ── optional external backends (own conda environments) ──
        gb_ext = QtWidgets.QGroupBox("Optional backends (separate conda environments)")
        form = QtWidgets.QFormLayout(gb_ext)
        self.mace_model = QtWidgets.QComboBox(); self.mace_model.setEditable(True)
        self.mace_model.addItems(MACE_MODELS)
        self.mace_model.setCurrentText(getattr(self.s, "mace_model", "medium"))
        self.mace_model.setToolTip(MACE_MODEL_HELP)
        form.addRow("MACE model:", self.mace_model)
        mace_hint = QtWidgets.QLabel(MACE_MODEL_HELP); mace_hint.setWordWrap(True)
        mace_hint.setObjectName("Hint")
        form.addRow("", mace_hint)
        self.mace_device = QtWidgets.QComboBox(); self.mace_device.addItems(["cpu", "cuda"])
        self.mace_device.setCurrentText(getattr(self.s, "mace_device", "cpu"))
        self.mace_device.setToolTip("MACE runs in its own conda env; 'cuda' needs a GPU torch there.")
        form.addRow("MACE device:", self.mace_device)
        self.mace_env = QtWidgets.QLineEdit(getattr(self.s, "mace_env", "mlcat_mace"))
        form.addRow("MACE conda env:", self.mace_env)
        self.xtb_method = QtWidgets.QComboBox(); self.xtb_method.addItems(XTB_METHODS)
        self.xtb_method.setCurrentText(getattr(self.s, "xtb_method", "GFN2-xTB"))
        self.xtb_method.setToolTip("GFN1-xTB converges most metals; GFN2-xTB is better "
                                   "for molecules/organics but often fails SCF on metals.")
        form.addRow("xTB method:", self.xtb_method)
        self.xtb_etemp = QtWidgets.QDoubleSpinBox(); self.xtb_etemp.setRange(0.0, 20000.0)
        self.xtb_etemp.setDecimals(0); self.xtb_etemp.setSingleStep(250.0)
        self.xtb_etemp.setValue(getattr(self.s, "xtb_etemp", 1000.0))
        self.xtb_etemp.setToolTip("Fermi smearing temperature (K) — higher helps metallic SCF.")
        form.addRow("xTB elec. temp (K):", self.xtb_etemp)
        self.xtb_maxiter = QtWidgets.QSpinBox(); self.xtb_maxiter.setRange(50, 5000)
        self.xtb_maxiter.setValue(getattr(self.s, "xtb_maxiter", 500))
        form.addRow("xTB max SCF iters:", self.xtb_maxiter)
        self.xtb_env = QtWidgets.QLineEdit(getattr(self.s, "xtb_env", "mlcat_xtb"))
        form.addRow("xTB conda env:", self.xtb_env)
        self.ocp_env = QtWidgets.QLineEdit(self.s.ocp_env)
        form.addRow("OCP conda env:", self.ocp_env)
        self.ocp_ckpt = QtWidgets.QLineEdit(self.s.ocp_checkpoint)
        form.addRow("OCP checkpoint:", self.ocp_ckpt)
        env_hint = QtWidgets.QLabel("A conda env field takes an environment name or the full "
                                    "path to the environment folder / its python.")
        env_hint.setObjectName("Hint"); env_hint.setWordWrap(True)
        form.addRow("", env_hint)
        v.addWidget(gb_ext)
        v.addStretch(1)

        self._inner = inner
        self._scroll.setWidget(inner)
        outer.addWidget(self._scroll, 1)

        self._bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self._bb.accepted.connect(self._accept); self._bb.rejected.connect(self.reject)
        outer.addWidget(self._bb)
        self._fit_to_screen()

    def _fit_to_screen(self):
        """Open at the size the form needs, but never larger than the screen's
        available area (the form scrolls instead)."""
        m = self.layout().contentsMargins()
        sb = self._scroll.verticalScrollBar().sizeHint().width()
        want_w = self._inner.sizeHint().width() + sb + m.left() + m.right() + 8
        want_h = (self._inner.sizeHint().height() + self._bb.sizeHint().height()
                  + self.layout().spacing() + m.top() + m.bottom() + 8)
        scr = (self.parentWidget().screen() if self.parentWidget() is not None else None) \
            or QtWidgets.QApplication.primaryScreen()
        if scr is not None:
            avail = scr.availableGeometry()
            want_w = min(want_w, int(avail.width() * 0.95))
            want_h = min(want_h, int(avail.height() * 0.90))
        self.resize(max(want_w, self.minimumWidth()), want_h)

    def _browse_models(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Select models folder",
                                                       self.models_dir.text() or self.s.last_dir)
        if d:
            self.models_dir.setText(d)

    def _accept(self):
        self.s.models_dir = self.models_dir.text().strip()
        self.s.backend = self.backend.currentText()
        self.s.mace_model = self.mace_model.currentText().strip()
        self.s.mace_device = self.mace_device.currentText()
        self.s.mace_env = self.mace_env.text().strip()
        self.s.xtb_method = self.xtb_method.currentText()
        self.s.xtb_etemp = self.xtb_etemp.value()
        self.s.xtb_maxiter = self.xtb_maxiter.value()
        self.s.xtb_env = self.xtb_env.text().strip()
        self.s.model_name = self.model.currentText()
        self.s.task_name = self.task.currentText()
        self.s.fmax = self.fmax.value()
        self.s.max_steps = self.steps.value()
        self.s.device = self.device.currentText()
        self.s.mp_api_key = self.mp.text().strip()
        self.s.ocp_env = self.ocp_env.text().strip()
        self.s.ocp_checkpoint = self.ocp_ckpt.text().strip()
        self.s.save()
        self.accept()
