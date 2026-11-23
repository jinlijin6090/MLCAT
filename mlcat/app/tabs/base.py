"""base.py — shared tab base class and small helpers used by several tabs."""
from __future__ import annotations

from PySide6 import QtWidgets


class BaseTab(QtWidgets.QWidget):
    def __init__(self, state, settings, parent=None):
        super().__init__(parent)
        self.state = state
        self.s = settings

    def info(self, msg: str):
        self.state.status(msg)

    @staticmethod
    def warn(parent, title, msg):
        QtWidgets.QMessageBox.warning(parent, title, msg)


# ── which force field relaxed a slab (Optimize / Energies tabs, CSV) ──────────
def force_field_of(res) -> str:
    """Name of the force field that produced a relaxation result: backend, model,
    (for UMA) task and the settings that change the energies, e.g.
    ``uma-s-1p1/oc20``, ``emt``, ``mace:medium``, ``xtb:GFN2-xTB@1000K`` or
    ``ocp:<checkpoint file>#<path tag>`` (see ``workers.backend_label``). Results
    saved by earlier versions carry only ``model`` / ``task``; they are named
    from those (an OCP checkpoint by the same rule as new results)."""
    if not res:
        return ""
    ff = str(res.get("force_field") or "").strip()
    if ff:
        return ff
    model = str(res.get("model") or "").strip()
    task = str(res.get("task") or "").strip()
    if not model:
        return "unlabelled"
    if model.lower().endswith(".pt"):                 # an OCP checkpoint path
        from ..workers import ocp_label
        return ocp_label(model)
    if task and task != "-":
        return f"{model}/{task}"
    return model


def force_field_detail(res) -> str:
    """Tooltip text for a result's force field: the label, plus the full
    checkpoint path of an OCP model (the label shows only its file name)."""
    if not res:
        return ""
    ff = force_field_of(res)
    model = str(res.get("model") or "").strip()
    if ff.startswith("ocp:") and model:
        return f"{ff}\ncheckpoint: {model}"
    return ff


def task_of(res) -> str:
    """The UMA task of a relaxation result ("" for the other backends)."""
    task = str((res or {}).get("task") or "").strip()
    return "" if task == "-" else task


# ── where the references came from (References / Energies tabs, CSV) ──────────
#: shown for references whose source is unknown (set by a script, or a project
#: saved before sources were recorded)
UNRECORDED = "source not recorded"


def _ref_elements(state, elements=None) -> list:
    pool = state.ref_elemental
    return [e for e in (pool if elements is None else elements) if e in pool]


def mu_text(state, elements=None, digits=4) -> str:
    """``"In=-2.5000, Pd=-5.2000"``: the elemental references μ° (eV/atom)."""
    return ", ".join(f"{e}={state.ref_elemental[e]:.{digits}f}"
                     for e in _ref_elements(state, elements))


def mu_source(state, elements=None) -> str:
    """Where the μ° of ``elements`` (default: all set) came from: one text when
    they share it (e.g. ``typed``), else per element (``In: typed; Pd: …``)."""
    els = _ref_elements(state, elements)
    if not els:
        return ""
    srcs = {e: (getattr(state, "ref_elemental_source", {}).get(e) or UNRECORDED)
            for e in els}
    uniq = list(dict.fromkeys(srcs.values()))
    return uniq[0] if len(uniq) == 1 else "; ".join(f"{e}: {s}" for e, s in srcs.items())


def formation_source(bulk_source: str, mu_src: str) -> str:
    """Source text of an E_form computed from a bulk energy and μ°."""
    return f"E_bulk {bulk_source or UNRECORDED}; μ° {mu_src or UNRECORDED}"


# ── bulk stoichiometry fields (References + Energies tabs) ────────────────────
def parse_stoich(text: str) -> dict:
    """``"In=1, Pd=3"`` -> ``{"In": 1.0, "Pd": 3.0}`` (malformed tokens are skipped)."""
    out = {}
    for tok in text.replace(",", " ").replace(";", " ").split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out


def stoich_text(structure) -> str:
    """Reduced composition of ``structure`` in the stoichiometry-field format."""
    comp = structure.composition.reduced_composition
    return ", ".join(f"{el}={float(comp[el]):g}" for el in comp)


def stoich_mismatch(stoich: dict, structure):
    """``None`` when ``stoich`` describes ``structure``'s composition (same elements
    in the same ratio, any multiple of the formula unit); otherwise a short reason."""
    if structure is None or not stoich:
        return None
    comp = structure.composition.reduced_composition
    bulk = {str(el): float(comp[el]) for el in comp}
    if set(stoich) != set(bulk):
        return (f"its elements ({', '.join(sorted(stoich))}) differ from the loaded bulk "
                f"({', '.join(sorted(bulk))})")
    ratios = [stoich[e] / bulk[e] for e in bulk]
    if min(ratios) <= 0 or (max(ratios) - min(ratios)) > 1e-6 * max(ratios):
        return "its element ratio differs from the loaded bulk"
    return None
