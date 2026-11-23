"""batch_dialog.py — collect SLURM options for exporting a server job package."""
from __future__ import annotations

from PySide6 import QtWidgets


class SlurmDialog(QtWidgets.QDialog):
    def __init__(self, settings, n_jobs=0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export job package for a server (SLURM)")
        self.setMinimumWidth(440)
        form = QtWidgets.QFormLayout(self)
        if n_jobs:
            form.addRow(QtWidgets.QLabel(f"<b>{n_jobs}</b> structure(s) · backend "
                                         f"<b>{getattr(settings, 'backend', 'uma')}</b>"))
        self.name = QtWidgets.QLineEdit("mlcat")
        self.env = QtWidgets.QLineEdit("mlcat")
        self.env.setToolTip("Name of the conda env on the SERVER that has ASE + the "
                            "chosen backend (e.g. created from environment.yml).")
        self.partition = QtWidgets.QLineEdit("gpu")
        self.nodes = QtWidgets.QSpinBox(); self.nodes.setRange(1, 64); self.nodes.setValue(1)
        self.ntasks = QtWidgets.QSpinBox(); self.ntasks.setRange(1, 64); self.ntasks.setValue(1)
        self.cpus = QtWidgets.QSpinBox(); self.cpus.setRange(1, 256); self.cpus.setValue(8)
        self.gpus = QtWidgets.QSpinBox(); self.gpus.setRange(0, 8); self.gpus.setValue(1)
        self.time = QtWidgets.QLineEdit("24:00:00")
        self.preamble = QtWidgets.QPlainTextEdit("# module load anaconda3   # adjust for your cluster")
        self.preamble.setMaximumHeight(70)
        form.addRow("job name:", self.name)
        form.addRow("conda env (server):", self.env)
        form.addRow("partition:", self.partition)
        form.addRow("nodes:", self.nodes)
        form.addRow("ntasks/node:", self.ntasks)
        form.addRow("cpus/task:", self.cpus)
        form.addRow("gpus (0 for EMT/xTB):", self.gpus)
        form.addRow("walltime:", self.time)
        form.addRow("preamble:", self.preamble)
        bb = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        form.addRow(bb)

    def options(self) -> dict:
        return {"name": self.name.text().strip() or "mlcat",
                "env": self.env.text().strip() or "mlcat",
                "partition": self.partition.text().strip() or "gpu",
                "nodes": self.nodes.value(), "ntasks": self.ntasks.value(),
                "cpus": self.cpus.value(), "gpus": self.gpus.value(),
                "time": self.time.text().strip() or "24:00:00",
                "preamble": self.preamble.toPlainText()}

    @staticmethod
    def get(settings, n_jobs, parent=None):
        dlg = SlurmDialog(settings, n_jobs, parent)
        opts = dlg.options() if dlg.exec() else None
        dlg.deleteLater()
        return opts
