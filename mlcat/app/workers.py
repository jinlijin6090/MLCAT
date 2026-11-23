"""
workers.py
Background QThread workers so the GUI stays responsive during slab generation,
(slow) MLFF relaxations, reference-energy calculations, DFT-dataset parsing and
model benchmarking.

Every worker that runs a force field works on a private snapshot of the Settings
taken when it is created (``snapshot_settings``). The GUI keeps editing the
shared Settings object (Optimize-tab controls, Settings dialog); a running job
must neither switch backend / model / task halfway nor label its results with
values it did not use.

Unexpected exceptions are reported as one readable line (``error`` signal); the
full traceback goes to stderr, i.e. the console that started mlcat.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import traceback

import numpy as np
from PySide6.QtCore import QThread, Signal

from mlcat.core import surface_generator as SG
from mlcat.core import optimizer as OPT


def _slab_area(atoms) -> float:
    c = np.asarray(atoms.get_cell())
    return float(np.linalg.norm(np.cross(c[0], c[1])))


def short_error(err, limit: int = 300) -> str:
    """One readable line from an error message for status bars, tables and boxes.

    Normally the first non-empty line. For a Python traceback (e.g. from an
    external backend's subprocess) the informative part is the LAST line, so that
    one is used instead. Long lines are shortened to ``limit`` characters.
    """
    if not err:
        return ""
    lines = [ln.strip() for ln in str(err).splitlines() if ln.strip()]
    if not lines:
        return ""
    line = lines[0]
    if line.startswith("Traceback"):
        line = lines[-1]
    elif line.startswith("External worker failed") and len(lines) > 1:
        line = f"{line} {lines[-1]}"
    return line if len(line) <= limit else line[:limit - 1] + "…"


def snapshot_settings(settings):
    """Private copy of ``settings`` for one background job (see module docstring)."""
    try:
        return dataclasses.replace(settings)
    except TypeError:                      # not a dataclass instance (scripts, tests)
        return copy.copy(settings)


def ocp_label(checkpoint) -> str:
    """Force-field name of an OCP checkpoint: ``ocp:<file name>#<tag>``.

    The tag is a short hash of the checkpoint's full path, so two checkpoints
    with the same file name (e.g. ``best_checkpoint.pt`` of two training runs)
    are never taken for one force field; the full path is shown in tooltips and
    written to the CSV (``model`` column)."""
    import hashlib
    ck = str(checkpoint or "").strip()
    if not ck:
        return "ocp:?"
    norm = os.path.normcase(os.path.normpath(os.path.expanduser(ck)))
    tag = hashlib.sha1(norm.encode("utf-8", "surrogatepass")).hexdigest()[:6]
    name = os.path.basename(ck.replace("\\", "/").rstrip("/")) or "?"
    return f"ocp:{name}#{tag}"


def backend_label(s) -> str:
    """Short, unique name of the force field ``s`` selects: backend, model and
    every setting that changes the energies, e.g. ``uma-s-1p1/oc20``, ``emt``,
    ``mace:medium``, ``xtb:GFN2-xTB@1000K`` (electronic temperature) or
    ``ocp:<checkpoint file>#<path tag>`` (see ``ocp_label``)."""
    b = str(getattr(s, "backend", "uma") or "uma").lower()
    if b in ("uma", "mlff"):
        return f"{getattr(s, 'model_name', '?')}/{getattr(s, 'task_name', '?')}"
    if b == "mace":
        return f"mace:{getattr(s, 'mace_model', 'medium')}"
    if b == "xtb":
        try:
            etemp = f"{float(getattr(s, 'xtb_etemp', 1000.0)):g}K"
        except (TypeError, ValueError):
            etemp = "?K"
        return f"xtb:{getattr(s, 'xtb_method', 'GFN2-xTB')}@{etemp}"
    if b == "ocp":
        return ocp_label(getattr(s, "ocp_checkpoint", ""))
    return b


def _failure_text(exc) -> str:
    """Readable one-liner for an unexpected exception; call inside ``except``.
    The full traceback is printed to stderr instead of filling a message box."""
    traceback.print_exc()
    msg = short_error(str(exc), 800)
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


class SlabWorker(QThread):
    """Generate slabs for a list of Miller indices.

    If `thicknesses` (a list of slab Angstrom sizes) is given, every Miller index
    is generated at EACH thickness and the results concatenated — this is the
    thickness series that surface-energy Method 3 (direct linear fit) needs. Each
    slab dict is tagged with `thickness` so the table/series can tell them apart.
    """
    progress = Signal(int, int, str)     # done, total, label
    message = Signal(str)
    error = Signal(str)
    done = Signal(list)                  # list of slab dicts

    def __init__(self, structure, miller_indices, params: dict,
                 thicknesses=None, parent=None):
        super().__init__(parent)
        self.structure = structure
        self.miller_indices = miller_indices
        self.params = params
        self.thicknesses = [float(t) for t in thicknesses] if thicknesses else None
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            thicks = self.thicknesses or [self.params.get("min_slab_size")]
            multi = len(thicks) > 1
            nfac = max(len(self.miller_indices), 1)
            total = len(thicks) * nfac
            all_slabs = []
            for ti, t in enumerate(thicks):
                if self._stop:
                    break
                p = dict(self.params); p["min_slab_size"] = t

                def cb(i, _tot, hkl, _ti=ti, _t=t):
                    lab = f"({hkl[0]} {hkl[1]} {hkl[2]})"
                    if multi:
                        lab += f" {_t:g} A"
                    self.progress.emit(_ti * nfac + i, total, lab)

                slabs = SG.generate_slabs(
                    self.structure, self.miller_indices,
                    progress_callback=cb, should_stop=lambda: self._stop, **p)
                if multi:
                    for sd in slabs:
                        sd["thickness"] = float(t)
                        if sd.get("label"):
                            sd["label"] += f"  slab={t:g}A"
                all_slabs.extend(slabs)
            self.message.emit(
                f"Generated {len(all_slabs)} termination(s)"
                + (f" across {len(thicks)} thicknesses." if multi else "."))
            self.done.emit(all_slabs)
        except Exception as e:
            self.error.emit(_failure_text(e))


class RelaxWorker(QThread):
    """Relax a batch of slabs with the backend chosen in Settings (uma/emt/mace/xtb/ocp).

    The Settings are snapshotted when the worker is created, so the whole batch
    runs with one backend / model / task and every result is labelled with them.

    ``done`` carries a summary dict so the caller can report what happened:
    ``{"n_total", "n_ok", "failed": [(label, reason), ...], "cancelled": [label, ...],
    "unconverged": [label, ...], "stopped": bool, "n_not_run": int, "label": str}``
    (``unconverged``: relaxed but stopped at the step limit before reaching fmax).
    """
    progress = Signal(int, int, str)         # done, total, label
    item_done = Signal(str, dict)            # uid, result
    message = Signal(str)
    error = Signal(str)
    done = Signal(dict)                      # batch summary (see class docstring)

    def __init__(self, jobs, settings, parent=None):
        """jobs: list of (uid, slab_dict); settings: app Settings (snapshotted)."""
        super().__init__(parent)
        self.jobs = jobs
        self.s = snapshot_settings(settings)
        self.label = backend_label(self.s)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        total = len(self.jobs)
        s = self.s
        backend = getattr(s, "backend", "uma")
        model = (s.ocp_checkpoint if backend == "ocp"
                 else (s.model_name if backend == "uma" else backend))
        task = s.task_name if backend == "uma" else "-"
        summary = {"n_total": total, "n_ok": 0, "failed": [], "cancelled": [],
                   "unconverged": [], "stopped": False, "n_not_run": 0,
                   "label": self.label}
        try:
            for i, (uid, sd) in enumerate(self.jobs):
                label = sd.get("label", uid)
                if self._stop:
                    summary["stopped"] = True
                    summary["n_not_run"] = total - i
                    self.message.emit("Stopped by user."); break
                self.progress.emit(i, total, label)
                try:
                    res = OPT.relax(sd, s, should_stop=lambda: self._stop)
                    atoms = res.get("atoms")
                    if atoms is not None:
                        res["n_atoms"] = len(atoms)
                        res["area_ang2"] = _slab_area(atoms)
                    res["model"] = model
                    res["task"] = task
                    res["backend"] = backend
                    res["force_field"] = self.label
                    self.item_done.emit(uid, res)
                    e = res.get("energy_ev")
                    err = res.get("error")
                    if e is not None:
                        summary["n_ok"] += 1
                        if not res.get("converged"):
                            summary["unconverged"].append(label)
                        self.message.emit(f"{label} → E={e:.3f} eV"
                                          + ("" if res.get("converged")
                                             else " (not converged)"))
                    elif err == "cancelled":
                        summary["stopped"] = True
                        summary["cancelled"].append(label)
                        self.message.emit(f"{label} → cancelled")
                    else:
                        reason = short_error(err, 1200) or "the backend returned no energy"
                        summary["failed"].append((label, reason))
                        self.message.emit(f"{label} → FAILED: {short_error(reason)}")
                except Exception as e:
                    reason = short_error(str(e), 1200) or type(e).__name__
                    self.item_done.emit(uid, {"error": str(e), "converged": False,
                                              "energy_ev": None, "model": model,
                                              "task": task, "backend": backend,
                                              "force_field": self.label,
                                              "miller": sd.get("miller", (0, 0, 0))})
                    summary["failed"].append((label, reason))
                    self.message.emit(f"{label} → FAILED: {short_error(reason)}")
            self.progress.emit(total, total, "done")
            self.done.emit(summary)
        except Exception as e:
            self.error.emit(_failure_text(e))


class DatasetParseWorker(QThread):
    """Parse a DFT folder into records and write the database(s)."""
    progress = Signal(int, int, str)
    message = Signal(str)
    error = Signal(str)
    done = Signal(list, dict)        # records, summary

    def __init__(self, root, *, fmax, mode, max_per_calc, out_dir, name,
                 write_lmdb, lmdb_gb, parent=None):
        super().__init__(parent)
        self.root = root; self.fmax = fmax; self.mode = mode
        self.max_per_calc = max_per_calc; self.out_dir = out_dir; self.name = name
        self.write_lmdb = write_lmdb; self.lmdb_gb = lmdb_gb

    def run(self):
        try:
            from mlcat.core import dataset as DS
            cb = lambda d, t, m: self.progress.emit(d, t, m)
            records = DS.parse_dft_folder(self.root, fmax=self.fmax, mode=self.mode,
                                          max_per_calc=self.max_per_calc, progress=cb)
            if not records:
                self.done.emit([], {"n": 0, "paths": {}}); return
            self.message.emit(f"Parsed {len(records)} structures; writing database…")
            paths = DS.write_database(records, self.out_dir, name=self.name,
                                      write_lmdb=self.write_lmdb, lmdb_map_gb=self.lmdb_gb,
                                      progress=cb)
            summary = {"n": len(records), "paths": paths,
                       "n_converged": sum(1 for r in records if r["converged"])}
            self.done.emit(records, summary)
        except Exception as e:
            self.error.emit(_failure_text(e))


class MultiBenchmarkWorker(QThread):
    """Benchmark one OR several models in turn against parsed DFT records.

    Each spec is {"label": str, "backend": str, "overrides": {settings fields}}.
    Models run sequentially (never two large models in VRAM at once); cached UMA
    predictors are released between models. Emits modelDone(label, result) as each
    finishes and done({"models", "results", "specs"}) at the end.
    """
    progress = Signal(int, int, str)
    message = Signal(str)
    error = Signal(str)
    modelDone = Signal(str, dict)        # label, per-model benchmark result
    done = Signal(dict)

    def __init__(self, records, settings, specs, parent=None):
        super().__init__(parent)
        self.records = records; self.s = snapshot_settings(settings)
        self.specs = list(specs); self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            from mlcat.core import dataset as DS
            n = len(self.records); nm = max(len(self.specs), 1)
            results = {}; labels = []
            for mi, spec in enumerate(self.specs):
                if self._stop:
                    break
                label = spec.get("label") or spec.get("backend", "model")
                over = dict(spec.get("overrides") or {})
                over["backend"] = spec.get("backend", getattr(self.s, "backend", "uma"))
                try:
                    s_i = dataclasses.replace(self.s, **over)
                except TypeError:
                    s_i = self.s
                self.message.emit(f"Model {mi + 1}/{nm}: {label}")

                def predict(atoms, _s=s_i):
                    sp = OPT.singlepoint({"atoms": atoms}, _s,
                                         should_stop=lambda: self._stop)
                    # propagate the error reason so a broken backend (missing env,
                    # import failure) is recorded, not silently dropped
                    return sp.get("energy_ev"), sp.get("forces"), sp.get("error")

                def cb(d, t, m, _mi=mi, _lab=label):
                    self.progress.emit(_mi * n + d, nm * n, f"{_lab}: {m}")

                res = DS.benchmark(self.records, predict, progress=cb,
                                   should_stop=lambda: self._stop)
                if self._stop and res.get("aggregate", {}).get("n_eval", 0) == 0:
                    break                      # nothing evaluated -> drop entirely
                # a user-stopped run only covered a prefix of the records: mark it
                # so the page never presents a truncated benchmark as complete.
                res["stopped"] = bool(self._stop)
                results[label] = res; labels.append(label)
                self.modelDone.emit(label, res)
                if spec.get("backend", "uma") == "uma":
                    OPT.release_models()      # free VRAM before the next model
            self.done.emit({"models": labels, "results": results, "specs": self.specs,
                            "cancelled": bool(self._stop)})
        except Exception as e:
            self.error.emit(_failure_text(e))


class BulkRefWorker(QThread):
    """
    Fetch elemental bulk structures from Materials Project and relax each with
    the backend chosen in Settings (UMA/EMT/MACE/xTB/OCP), returning μ° (eV/atom)
    per element. With ``all_polymorphs=True`` it fetches *all* MP polymorphs per
    element, relaxes each, and keeps the LOWEST relaxed energy as μ°.

    A failing element is skipped and the others continue. ``done`` carries
    ``{"refs": {element: eV/atom}, "failed": [(element, reason), ...],
    "label": backend label, "stopped": bool, "sources": {element: which MP
    structure(s) were relaxed}}``.
    """
    progress = Signal(int, int, str)
    message = Signal(str)
    error = Signal(str)
    done = Signal(dict)

    def __init__(self, elements, settings, all_polymorphs=False, parent=None):
        super().__init__(parent)
        self.elements = elements
        self.s = snapshot_settings(settings)
        self.label = backend_label(self.s)
        self.all_polymorphs = all_polymorphs
        self._stop = False

    def stop(self):
        self._stop = True

    def _relax(self, structure):
        """``(energy per atom, None)``, or ``(None, short reason)`` on failure."""
        try:
            res = OPT.relax_bulk_with_backend(structure, self.s,
                                              should_stop=lambda: self._stop)
        except Exception as e:
            traceback.print_exc()
            return None, (short_error(str(e), 800) or type(e).__name__)
        epa = res.get("energy_per_atom_ev")
        if epa is None:
            return None, (short_error(res.get("error"), 800) or "no energy")
        return epa, None

    def run(self):
        try:
            from mlcat.core.reference_calculator import (
                fetch_elemental_structures, fetch_elemental_polymorphs)
            mp_key = self.s.resolved_mp_api_key()
            if not mp_key:
                self.error.emit("No Materials Project API key set (Settings or MLCAT_MP_API_KEY).")
                return
            # fail once, before any Materials Project query, when the force field
            # itself cannot be used (e.g. UMA weights not available)
            self.message.emit(f"Checking the force field ({self.label})…")
            problem = OPT.check_backend(self.s)
            if problem:
                self.error.emit(f"{self.label} cannot be used: {short_error(problem, 800)}")
                return
            out, failed, sources = {}, [], {}
            if self.all_polymorphs:
                self.message.emit("Fetching ALL elemental polymorphs from Materials Project…")
                poly = fetch_elemental_polymorphs(self.elements, mp_key)
                total = max(1, sum(len(v) for v in poly.values()))
                done = 0
                for el, lst in poly.items():
                    if self._stop:
                        break
                    best, reasons = None, []
                    for d in lst:
                        if self._stop:
                            break
                        done += 1
                        self.progress.emit(done, total, f"{el} {d['mpid']}")
                        self.message.emit(f"Relaxing {el} polymorph {d['mpid']} ({self.label})…")
                        epa, why = self._relax(d["structure"])
                        if epa is not None:
                            if best is None or epa < best[0]:
                                best = (epa, d["mpid"], len(lst))
                        elif not self._stop:
                            reasons.append(why)
                    if self._stop:
                        break
                    if not lst:
                        failed.append((el, "no polymorphs found in Materials Project"))
                        self.message.emit(f"{el}: no polymorphs found in Materials Project — skipped.")
                    elif best is not None:
                        out[el] = best[0]
                        sources[el] = f"lowest of {best[2]} MP polymorphs: {best[1]}"
                        self.message.emit(
                            f"{el}: μ° = {best[0]:.4f} eV/atom (lowest of {best[2]}, {best[1]})")
                    else:
                        why = reasons[0] if reasons else "no energy"
                        failed.append((el, why))
                        self.message.emit(f"{el}: all polymorph relaxations failed "
                                          f"({short_error(why, 160)}) — skipped.")
                self.progress.emit(total, total, "done")
            else:
                self.message.emit("Fetching elemental structures from Materials Project…")
                structs = fetch_elemental_structures(self.elements, mp_key)
                total = len(structs)
                for el in self.elements:
                    if el not in structs:
                        failed.append((el, "no structure found in Materials Project"))
                for i, (el, d) in enumerate(structs.items()):
                    if self._stop:
                        break
                    self.progress.emit(i, total, el)
                    self.message.emit(f"Relaxing elemental {el} ({self.label})…")
                    epa, why = self._relax(d["structure"])
                    if epa is not None:
                        out[el] = epa
                        if d.get("mpid"):
                            sources[el] = f"MP {d['mpid']}"
                        self.message.emit(f"{el}: μ° = {epa:.4f} eV/atom")
                    elif not self._stop:
                        # don't store a None μ° as if it were computed
                        failed.append((el, why))
                        self.message.emit(f"{el}: reference relaxation failed "
                                          f"({short_error(why, 160)}) — skipped.")
                self.progress.emit(total, total, "done")
            self.done.emit({"refs": out, "failed": failed, "label": self.label,
                            "stopped": bool(self._stop), "sources": sources})
        except Exception as e:
            self.error.emit(_failure_text(e))


class FormationEnergyWorker(QThread):
    """Relax a bulk compound with the configured backend and compute its
    formation energy per atom against the elemental references μ°."""
    progress = Signal(int, int, str)
    message = Signal(str)
    error = Signal(str)
    done = Signal(dict)   # {energy_per_atom_ev, e_form_per_atom_ev, n_atoms_per_fu, converged, label}

    def __init__(self, structure, stoich: dict, refs: dict, settings, parent=None):
        super().__init__(parent)
        self.structure = structure
        self.stoich = stoich
        self.refs = refs
        self.s = snapshot_settings(settings)
        self.label = backend_label(self.s)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            from mlcat.core.reference_calculator import calc_formation_energy_per_atom
            self.message.emit(f"Relaxing bulk compound with {self.label}…")
            self.progress.emit(0, 1, "bulk compound")
            try:
                res = OPT.relax_bulk_with_backend(self.structure, self.s,
                                                  should_stop=lambda: self._stop)
            except Exception as e:
                traceback.print_exc()
                res = {"energy_per_atom_ev": None, "error": str(e) or type(e).__name__}
            e_pa = res.get("energy_per_atom_ev")
            if e_pa is None:
                if self._stop or res.get("error") == "cancelled":
                    self.message.emit("Bulk relaxation stopped — nothing stored.")
                    return
                self.error.emit(f"Bulk relaxation with {self.label} failed: "
                                f"{short_error(res.get('error'), 800) or 'no energy'}")
                return
            e_form = calc_formation_energy_per_atom(e_pa, self.stoich, self.refs)
            self.progress.emit(1, 1, "done")
            self.done.emit({
                "energy_per_atom_ev": e_pa,
                "e_form_per_atom_ev": e_form,
                "n_atoms_per_fu": sum(self.stoich.values()),
                "converged": res.get("converged"),
                "label": self.label,
            })
        except Exception as e:
            self.error.emit(_failure_text(e))
