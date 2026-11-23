"""Tab ① Load — bulk structure from file, pasted CIF, or Materials Project ID."""
from __future__ import annotations

from PySide6 import QtWidgets, QtCore

from mlcat.core import structure_loader as SL
from ..viz import StructureView
from .base import BaseTab


class LoadTab(BaseTab):
    def __init__(self, state, settings, parent=None):
        super().__init__(state, settings, parent)
        root = QtWidgets.QHBoxLayout(self); root.setSpacing(0)
        self._split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self._split.setChildrenCollapsible(False)
        root.addWidget(self._split)

        # ── left: input controls (scroll when the window is too short for them,
        #    instead of squeezing the fields and overlapping the buttons) ──
        left_w = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(left_w)
        left.setContentsMargins(0, 0, 6, 0)
        self._left_scroll = QtWidgets.QScrollArea()
        self._left_scroll.setWidgetResizable(True)
        self._left_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._left_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._left_scroll.setWidget(left_w)
        self._left_scroll.setMinimumWidth(300)
        self._split.addWidget(self._left_scroll)

        gb_file = QtWidgets.QGroupBox("From file (CIF / POSCAR / CONTCAR)")
        fl = QtWidgets.QVBoxLayout(gb_file)
        btn_file = QtWidgets.QPushButton("Browse…")
        btn_file.clicked.connect(self._load_file)
        fl.addWidget(btn_file)
        left.addWidget(gb_file)

        gb_mp = QtWidgets.QGroupBox("From Materials Project ID")
        ml = QtWidgets.QVBoxLayout(gb_mp)
        self.mp_id = QtWidgets.QLineEdit(); self.mp_id.setPlaceholderText("mp-30")
        btn_mp = QtWidgets.QPushButton("Fetch")
        btn_mp.clicked.connect(self._load_mp)
        ml.addWidget(self.mp_id); ml.addWidget(btn_mp)
        ml.addWidget(QtWidgets.QLabel("(MP API key set in Settings)"))
        left.addWidget(gb_mp)

        gb_cif = QtWidgets.QGroupBox("Paste CIF text")
        cl = QtWidgets.QVBoxLayout(gb_cif)
        self.cif_text = QtWidgets.QPlainTextEdit()
        # the text box takes the spare height of the column (it scrolls inside);
        # below its minimum the whole column scrolls instead of overlapping
        self.cif_text.setMinimumHeight(90)
        self.cif_text.setSizePolicy(QtWidgets.QSizePolicy.Preferred,
                                    QtWidgets.QSizePolicy.Ignored)
        btn_cif = QtWidgets.QPushButton("Load pasted CIF")
        btn_cif.clicked.connect(self._load_cif)
        cl.addWidget(self.cif_text, 1); cl.addWidget(btn_cif)
        left.addWidget(gb_cif, 1)

        self.info_lbl = QtWidgets.QLabel("No structure loaded.")
        self.info_lbl.setWordWrap(True)
        left.addWidget(self.info_lbl)

        # ── right: 3D preview ──
        self.view = StructureView(self)
        self._split.addWidget(self.view)
        self._split.setStretchFactor(1, 1); self._split.setSizes([330, 700])

        self.state.sig.bulkChanged.connect(self._refresh)

    # ── loaders ──
    def _confirm_replace(self) -> bool:
        """A new bulk invalidates the running jobs of this session (relaxations,
        references, slab generation): ask before stopping and discarding them."""
        jobs = self.state.running_jobs()
        if not jobs:
            return True
        ans = QtWidgets.QMessageBox.question(
            self, "Calculation running",
            "Still running: " + "; ".join(jobs) + ".\n\nLoading another structure "
            "stops it and discards its results. Continue?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No)
        return ans == QtWidgets.QMessageBox.Yes

    def _commit(self, struct, label):
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        if not self._confirm_replace():
            self.info("Structure not loaded: a calculation is still running.")
            return
        try:
            struct = SpacegroupAnalyzer(struct, symprec=1e-2).get_conventional_standard_structure()
        except Exception:
            pass
        self.state.set_bulk(struct, struct.composition.reduced_formula)
        self.info(f"Loaded {self.state.bulk_label}")

    def _load_file(self):
        # the names pymatgen's Structure.from_file reads (POSCAR / CONTCAR anywhere
        # in the name, e.g. the bundled examples Cu_POSCAR, InPd_POSCAR)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open structure", self.s.last_dir,
            "Structures (*.cif *.vasp *POSCAR* *CONTCAR* vasprun*.xml *.json);;"
            "All files (*)")
        if not path:
            return
        try:
            from pymatgen.core import Structure
            struct = Structure.from_file(path)
            self._remember_dir(path)
            self._commit(struct, "")
        except Exception as e:
            self.warn(self, "Load failed", str(e))

    def _remember_dir(self, path):
        """Later file dialogs start in this file's FOLDER (never at the file itself,
        which a Save dialog would offer to overwrite). The bundled examples live
        inside the installed package, so loading one does not change the folder."""
        import os
        import mlcat
        folder = os.path.dirname(os.path.abspath(path))
        pkg = os.path.dirname(os.path.abspath(mlcat.__file__))
        try:
            inside_pkg = os.path.commonpath([os.path.normcase(folder),
                                             os.path.normcase(pkg)]) == os.path.normcase(pkg)
        except ValueError:          # different drives
            inside_pkg = False
        if os.path.isdir(folder) and not inside_pkg:
            self.s.last_dir = folder

    def _load_mp(self):
        mpid = self.mp_id.text().strip()
        if not mpid:
            return
        mp_key = self.s.resolved_mp_api_key()
        if not mp_key:
            self.warn(self, "No API key",
                      "Set your Materials Project API key in Settings (or MLCAT_MP_API_KEY).")
            return
        try:
            struct, label = SL.from_mpid(mpid, mp_key)
            self._commit(struct, label)
        except Exception as e:
            self.warn(self, "MP fetch failed", str(e))

    def _load_cif(self):
        txt = self.cif_text.toPlainText().strip()
        if not txt:
            return
        try:
            from pymatgen.core import Structure
            struct = Structure.from_str(txt, fmt="cif")
            self._commit(struct, "")
        except Exception as e:
            self.warn(self, "CIF parse failed", str(e))

    # ── refresh ──
    def _refresh(self):
        b = self.state.bulk
        if b is None:
            self.info_lbl.setText("No structure loaded.")
            self.view.clear(); return
        try:
            d = SL.structure_info(b)
            rows = "".join(f"{k}: {v}<br>" for k, v in d.items())
            txt = f"<b>{self.state.bulk_label}</b><br>{rows}"
        except Exception:
            txt = f"<b>{self.state.bulk_label}</b> ({len(b)} atoms)"
        self.info_lbl.setText(txt)
        from pymatgen.io.ase import AseAtomsAdaptor
        self.view.show_atoms(AseAtomsAdaptor().get_atoms(b), title=self.state.bulk_label)
