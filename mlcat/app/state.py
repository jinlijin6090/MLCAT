"""
state.py
Central application state (session data) plus a Qt signal hub so tabs can
react to changes. Also handles project save/load (.seproj JSON).
"""

from __future__ import annotations

import io
import json

from PySide6.QtCore import QObject, Signal

from mlcat.core.surface_energy import SurfaceEnergyResult


class AppSignals(QObject):
    """Signals emitted when shared state changes."""
    bulkChanged = Signal()
    slabsChanged = Signal()
    relaxedChanged = Signal()
    refsChanged = Signal()
    energiesChanged = Signal()
    settingsChanged = Signal()    # a tab changed the shared Settings (backend/model/task)
    status = Signal(str)          # status-bar / log messages
    progress = Signal(int, int, str)   # done, total, label -> shared bottom progress bar
    busy = Signal(bool)          # True when a long task starts, False when it ends


def _atoms_to_poscar(atoms) -> str:
    if atoms is None:
        return ""
    from ase.io import write
    buf = io.StringIO()
    write(buf, atoms, format="vasp", direct=True)
    return buf.getvalue()


def _poscar_to_atoms(text: str):
    if not text:
        return None
    from ase.io import read
    return read(io.StringIO(text), format="vasp")


def _opt_float(v):
    return None if v is None else float(v)


def _running(worker) -> bool:
    try:
        return bool(worker.isRunning())
    except RuntimeError:                 # the Qt object was already deleted
        return False


class AppState:
    """Holds all session data. Not a QObject; signals live on `self.sig`.

    ``generation`` changes whenever the session data is replaced (a new bulk,
    New / Open project); ``slab_generation`` changes when only the slabs are
    replaced (Surfaces > Clear). A background job is registered with
    ``track_job`` and receives a token for the data it was started for; results
    that arrive with an outdated token are dropped (``is_current``), and replacing
    the data asks the affected running jobs to stop. A batch still running when
    another structure or project is loaded, or its slabs are cleared, can
    therefore never write its results into the new data.
    """

    def __init__(self):
        self.sig = AppSignals()
        self.generation = 0
        self.slab_generation = 0
        self._jobs: list = []            # [(QThread, description, token)]
        # slab uids are unique for the whole session (the counter is never reset),
        # so a result for a removed or replaced slab can never match a new one
        self._uid_counter = 0
        self._reset_data()

    def _reset_data(self):
        """Reset all session data **without** replacing the signal hub.

        Tabs connect to ``self.sig`` once at construction. New/Open project must
        therefore reuse the same AppSignals object — recreating it (the old
        ``__init__`` call) silently severed every connection, so the GUI stopped
        refreshing after a project load.
        """
        self.bulk = None                 # pymatgen Structure
        self.bulk_label = ""             # formula
        self.slabs: list[dict] = []      # from generate_slabs(); each has 'uid'
        self.relaxed: dict[str, dict] = {}   # uid -> relaxation result
        self.ref_elemental: dict[str, float] = {}   # element -> eV/atom
        self.ref_compound_per_atom: float | None = None
        self.ref_formation_per_atom: float | None = None
        # where the references came from (paper §3.2: the reference scheme decides
        # the accuracy): "typed" or "relaxed, <force field>" (+ detail). Shown on
        # ⑤ / ⑥, saved with the project and written to the CSV.
        self.ref_elemental_source: dict[str, str] = {}   # element -> source
        self.ref_compound_source: str = ""               # bulk energy per atom
        self.ref_formation_source: str = ""              # E_form (bulk energy + μ°)
        # method key -> list[SurfaceEnergyResult]
        self.energies: dict[str, list[SurfaceEnergyResult]] = {
            "method1": [], "method2": [], "method3": [],
        }
        self.manual_energies: list[tuple[tuple[int, int, int], float]] = []

    # ── background jobs ──────────────────────────────────────────────────────
    def track_job(self, worker, description: str, slabs: bool = False) -> tuple:
        """Register a background job started for the current data. Returns the
        token its results are checked against (``is_current``). ``slabs=True``
        marks a job whose results belong to the current slabs (slab generation,
        relaxations): clearing the slabs stops it, too."""
        self._jobs = [j for j in self._jobs if _running(j[0])]
        token = (self.generation, self.slab_generation if slabs else None)
        self._jobs.append((worker, description, token))
        return token

    def running_jobs(self, slabs_only: bool = False) -> list[str]:
        """Descriptions of the running jobs that belong to the current data
        (with ``slabs_only``: only those that depend on the current slabs)."""
        return [d for (w, d, t) in self._jobs
                if self.is_current(t) and _running(w)
                and (not slabs_only or self._slab_scoped(t))]

    @staticmethod
    def _slab_scoped(token) -> bool:
        return isinstance(token, tuple) and token[1] is not None

    def is_current(self, token) -> bool:
        """True when results of a job started with ``token`` still belong here."""
        if token is None:
            return True
        if isinstance(token, tuple):
            gen, slab_gen = token
            return gen == self.generation and (slab_gen is None
                                               or slab_gen == self.slab_generation)
        return token == self.generation          # a bare generation number

    def _stop_jobs(self, slabs_only: bool = False):
        for w, _d, t in self._jobs:
            if slabs_only and not self._slab_scoped(t):
                continue
            if _running(w) and hasattr(w, "stop"):
                try:
                    w.stop()
                except Exception:
                    pass

    def _new_generation(self):
        """The session data is being replaced: results that running jobs are still
        computing for the old data are stale. Ask those jobs to stop; whatever
        they still deliver carries the old token and is dropped."""
        self.generation += 1
        self._stop_jobs()

    def _new_slab_generation(self):
        """Only the slabs are being replaced: stop the jobs that work on them
        (slab generation, relaxations); reference calculations keep running."""
        self.slab_generation += 1
        self._stop_jobs(slabs_only=True)

    # ── mutation helpers (emit signals) ──────────────────────────────────────
    def set_bulk(self, structure, label):
        self._new_generation()
        self.bulk = structure
        self.bulk_label = label
        # a new bulk invalidates ALL downstream / derived data
        self.slabs = []
        self.relaxed = {}
        self.energies = {"method1": [], "method2": [], "method3": []}
        self.manual_energies = []
        self.ref_elemental = {}
        self.ref_compound_per_atom = None
        self.ref_formation_per_atom = None
        self.ref_elemental_source = {}
        self.ref_compound_source = ""
        self.ref_formation_source = ""
        self.sig.bulkChanged.emit()
        self.sig.slabsChanged.emit()
        self.sig.relaxedChanged.emit()
        self.sig.refsChanged.emit()
        self.sig.energiesChanged.emit()

    def add_slabs(self, slab_dicts):
        for sd in slab_dicts:
            self._uid_counter += 1
            sd["uid"] = f"slab{self._uid_counter}"
            self.slabs.append(sd)
        self.sig.slabsChanged.emit()

    def clear_slabs(self):
        """Remove the slabs and everything derived from them (relaxations, the
        Method 1-3 surface energies). Slab generation / relaxation jobs still
        running for them are stopped and their results dropped. The manual
        surface energies of the Wulff tab are user input, not slab results: kept."""
        self._new_slab_generation()
        self.slabs = []
        self.relaxed = {}
        self.energies = {"method1": [], "method2": [], "method3": []}
        self.sig.slabsChanged.emit()
        self.sig.relaxedChanged.emit()
        self.sig.energiesChanged.emit()

    def set_relaxed(self, uid, result, token=None) -> bool:
        """Store a slab's relaxation result. A result from a job started for older
        data (``token``, see ``track_job``) or for a slab that is no longer in the
        session is dropped (returns False).

        A failed or cancelled attempt (no energy) never replaces a relaxation
        that has an energy: the earlier result is kept and the attempt is noted
        in its ``last_attempt`` (force field and reason), which the Optimize
        table and the CSV show. (A wrong backend choice, an absent optional
        environment or *Stop* must not wipe hours of earlier relaxations.)"""
        if not self.is_current(token):
            return False
        if not any(sd.get("uid") == uid for sd in self.slabs):
            return False
        result = result if result is not None else {}
        old = self.relaxed.get(uid)
        if (result.get("energy_ev") is None and old
                and old.get("energy_ev") is not None):
            kept = dict(old)
            kept["last_attempt"] = {
                "force_field": str(result.get("force_field") or result.get("model") or ""),
                "error": str(result.get("error") or "no energy"),
            }
            self.relaxed[uid] = kept
        else:
            self.relaxed[uid] = result
        self.sig.relaxedChanged.emit()
        return True

    def set_energies(self, method_key, results):
        self.energies[method_key] = results
        self.sig.energiesChanged.emit()

    def status(self, msg):
        self.sig.status.emit(msg)

    def progress(self, done, total, label=""):
        self.sig.progress.emit(int(done), int(total), str(label))

    def busy(self, flag: bool):
        self.sig.busy.emit(bool(flag))

    # ── project serialization ────────────────────────────────────────────────
    def to_dict(self) -> dict:
        d = {
            "bulk": self.bulk.as_dict() if self.bulk is not None else None,
            "bulk_label": self.bulk_label,
            "ref_elemental": self.ref_elemental,
            "ref_compound_per_atom": self.ref_compound_per_atom,
            "ref_formation_per_atom": self.ref_formation_per_atom,
            "ref_sources": {"elemental": dict(self.ref_elemental_source),
                            "compound": self.ref_compound_source,
                            "formation": self.ref_formation_source},
            "manual_energies": [[list(h), e] for h, e in self.manual_energies],
            "slabs": [],
            "relaxed": {},
            "energies": {},
        }
        for sd in self.slabs:
            d["slabs"].append({
                "uid": sd.get("uid"),
                "miller": list(sd["miller"]),
                "shift": sd.get("shift", 0.0),
                "index": sd.get("index", 0),
                "label": sd.get("label", ""),
                "symmetric": sd.get("symmetric", False),
                "top_element": sd.get("top_element", ""),
                "composition": sd.get("composition", ""),
                "slab": sd["slab"].as_dict() if sd.get("slab") is not None else None,
                "atoms_poscar": _atoms_to_poscar(sd.get("atoms")),
            })
        for uid, r in self.relaxed.items():
            d["relaxed"][uid] = {
                "miller": list(r.get("miller", (0, 0, 0))),
                "energy_ev": r.get("energy_ev"),
                "converged": r.get("converged"),
                "fmax_final": r.get("fmax_final"),
                "steps_taken": r.get("steps_taken"),
                "n_atoms": r.get("n_atoms"),
                "area_ang2": r.get("area_ang2"),
                "model": r.get("model", ""),
                "task": r.get("task", ""),
                "backend": r.get("backend", ""),
                "force_field": r.get("force_field", ""),
                "error": r.get("error"),
                "last_attempt": r.get("last_attempt"),
                "atoms_poscar": _atoms_to_poscar(r.get("atoms")),
            }
        for mk, results in self.energies.items():
            d["energies"][mk] = [{
                "miller": list(r.miller),
                "energy_ev_ang2": r.energy_ev_ang2,
                "energy_j_m2": r.energy_j_m2,
                "converged": r.converged,
                "method": r.method,
                "metadata": r.metadata,
            } for r in results]
        return d

    def load_dict(self, d: dict):
        """Replace the session with a project dict (``to_dict`` format).

        The whole dict is parsed first; only when that succeeded are the running
        jobs stopped and the session replaced. A damaged project file therefore
        leaves the current session (and its running jobs) untouched."""
        p = self._parse_project(d)
        self._new_generation()   # results of still-running jobs are stale now
        self._reset_data()       # reset data but keep self.sig (and its connections)
        self._uid_counter = p.pop("uid_counter")
        for k, v in p.items():
            setattr(self, k, v)
        # notify everything
        self.sig.bulkChanged.emit()
        self.sig.slabsChanged.emit()
        self.sig.relaxedChanged.emit()
        self.sig.refsChanged.emit()
        self.sig.energiesChanged.emit()

    def _parse_project(self, d) -> dict:
        """Session attributes parsed from a project dict; raises ValueError (or the
        parser's own error) on a malformed file and changes nothing."""
        from pymatgen.core import Structure
        from pymatgen.core.surface import Slab
        if not isinstance(d, dict):
            raise ValueError("not an mlcat project file (expected a JSON object)")
        p = {"bulk": Structure.from_dict(d["bulk"]) if d.get("bulk") else None,
             "bulk_label": str(d.get("bulk_label", "") or ""),
             "ref_elemental": {str(k): float(v)
                               for k, v in (d.get("ref_elemental") or {}).items()},
             "ref_compound_per_atom": _opt_float(d.get("ref_compound_per_atom")),
             "ref_formation_per_atom": _opt_float(d.get("ref_formation_per_atom")),
             "manual_energies": [((int(h[0]), int(h[1]), int(h[2])), float(e))
                                 for h, e in (d.get("manual_energies") or [])]}
        src = d.get("ref_sources") or {}           # absent in older project files
        if not isinstance(src, dict):
            raise ValueError("'ref_sources' is not a JSON object")
        p.update(ref_elemental_source={str(k): str(v) for k, v
                                       in (src.get("elemental") or {}).items()},
                 ref_compound_source=str(src.get("compound") or ""),
                 ref_formation_source=str(src.get("formation") or ""))
        slabs = []
        for sd in d.get("slabs") or []:
            slabs.append({
                "uid": sd.get("uid"),
                "miller": tuple(int(x) for x in sd["miller"]),
                "shift": sd.get("shift", 0.0),
                "index": sd.get("index", 0),
                "label": sd.get("label", ""),
                "symmetric": sd.get("symmetric", False),
                "top_element": sd.get("top_element", ""),
                "composition": sd.get("composition", ""),
                "slab": Slab.from_dict(sd["slab"]) if sd.get("slab") else None,
                "atoms": _poscar_to_atoms(sd.get("atoms_poscar", "")),
                "error": None,
            })
        # advance the uid counter past any loaded uids so future add_slabs()
        # cannot collide with (and overwrite/mis-bind) loaded slabs; a slab whose
        # uid is missing, malformed or duplicated gets a fresh one, and its stored
        # relaxation follows it
        counter = self._uid_counter
        seen, renamed, fresh = set(), {}, []
        for sd in slabs:
            uid = sd.get("uid")
            if (isinstance(uid, str) and uid.startswith("slab") and uid[4:].isdigit()
                    and uid not in seen):
                counter = max(counter, int(uid[4:]))
                seen.add(uid)
            else:
                fresh.append(sd)
        for sd in fresh:
            counter += 1
            old, sd["uid"] = sd.get("uid"), f"slab{counter}"
            if isinstance(old, str) and old not in seen and old not in renamed:
                renamed[old] = sd["uid"]
        slab_uids = {sd["uid"] for sd in slabs}
        relaxed = {}
        for uid, r in (d.get("relaxed") or {}).items():
            uid = renamed.get(uid, uid)
            if uid not in slab_uids:
                continue          # a result without its slab cannot be used or shown
            r2 = dict(r)
            r2["miller"] = tuple(r.get("miller", (0, 0, 0)))
            r2["atoms"] = _poscar_to_atoms(r.get("atoms_poscar", ""))
            if not isinstance(r2.get("last_attempt"), dict):
                r2.pop("last_attempt", None)
            relaxed[uid] = r2
        energies = {"method1": [], "method2": [], "method3": []}
        for mk, results in (d.get("energies") or {}).items():
            energies[mk] = [SurfaceEnergyResult(
                miller=tuple(x["miller"]),
                energy_ev_ang2=x["energy_ev_ang2"],
                energy_j_m2=x["energy_j_m2"],
                converged=x["converged"],
                method=x["method"],
                metadata=x.get("metadata", {}) or {},
            ) for x in results]
        p.update(slabs=slabs, relaxed=relaxed, energies=energies, uid_counter=counter)
        return p

    def save_project(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def open_project(self, path):
        with open(path, "r", encoding="utf-8") as f:
            self.load_dict(json.load(f))
