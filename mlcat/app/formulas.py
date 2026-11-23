"""
formulas.py — surface-energy method formulas shown with the current system's
values, expanding every summation term-by-term so you can see exactly how each
number is computed. A LiveFormulaWindow updates automatically as inputs/results
change.
"""
from __future__ import annotations

import html

from PySide6 import QtWidgets, QtGui

EV_ANG2_TO_J_M2 = 16.0218

# every colour is explicit (text included): the worked-out boxes have their own
# background, so text inherited from the dark palette would be unreadable on a
# light box (and vice versa)
_CSS = """
<style>
  body {{ font-size: 10.5pt; color:{text}; }}
  h2 {{ margin: 2px 0 6px 0; color:{text}; }}
  h3 {{ margin: 14px 0 4px 0; color:{accent}; }}
  .eq {{ font-size: 12pt; margin: 4px 0 4px 10px; color:{text}; }}
  .cur {{ background-color:{box}; color:{text}; border-left:3px solid {accent};
         padding:6px 10px; margin:6px 0;
         font-family: "Consolas","Courier New",monospace; font-size: 10pt; }}
  .muted {{ color:{muted}; }}
  sub, sup {{ font-size: 75%; }}
</style>
"""
_LIGHT = {"text": "#1b2330", "accent": "#2f6fed", "box": "#eef2fb", "muted": "#5d6b85"}
_DARK = {"text": "#e6e9f0", "accent": "#7aa2ff", "box": "#262b36", "muted": "#98a2b6"}


def _dark() -> bool:
    """True when the application runs the dark theme (dark base colour)."""
    try:
        app = QtWidgets.QApplication.instance()
        if app is not None:
            return app.palette().color(QtGui.QPalette.Base).lightness() < 128
    except Exception:
        pass
    return False


def _css() -> str:
    return _CSS.format(**(_DARK if _dark() else _LIGHT))


def _refs_line(md) -> str:
    """The references a Method 1/2 result was computed with (and their source)."""
    ref = md.get("references")
    return (f"<br><span class='muted'>references: {html.escape(str(ref))}</span>"
            if ref else "")


def _f(v, p=4):
    try:
        return f"{float(v):.{p}f}"
    except (TypeError, ValueError):
        return "—"


def _mil(h):
    return f"({h[0]} {h[1]} {h[2]})"


def _head(r):
    """Facet + termination identity, so two terminations / thicknesses of one
    facet get distinguishable headers."""
    md = r.metadata
    parts = [_mil(r.miller)]
    if md.get("termination"):
        parts.append(f"top={md['termination']}")
    if md.get("composition"):
        parts.append(str(md["composition"]))
    if md.get("n_atoms"):
        parts.append(f"N={md['n_atoms']}")
    head = ", ".join(parts)
    if md.get("force_field"):
        head += f" [{md['force_field']}]"
    if md.get("relax_converged") is False:
        head += " — slab relaxation not converged (step limit)"
    return head


# ── per-result expansions (open the sums with real numbers) ───────────────────
def _expand_m2(r):
    md = r.metadata
    comp = md.get("slab_composition", {}) or {}
    refs = md.get("elemental_refs_ev", {}) or {}
    ef = md.get("bulk_formation_energy_per_atom_ev"); N = md.get("n_total_atoms")
    Es = md.get("slab_energy_ev"); A = md.get("area_ang2"); Eref = md.get("e_ref_ev")
    terms = " + ".join(f"{comp[e]}·({_f(refs.get(e), 3)})" for e in comp) or "0"
    vals = " + ".join(_f(comp[e] * (refs.get(e) or 0), 3) for e in comp) or "0"
    e_elem = sum(comp[e] * (refs.get(e) or 0) for e in comp)
    nef = (N or 0) * (ef or 0)
    g = (Es - Eref) if (Es is not None and Eref is not None) else None
    head = _head(r) if md.get("n_atoms") else f"{_head(r)}, N={N}"
    return ("<div class='cur'><b>" + head + ":</b><br>"
            f"Σ aᵢμᵢ° = {terms}<br>"
            f"&nbsp;&nbsp;= {vals} = <b>{_f(e_elem, 3)}</b> eV<br>"
            f"N·E_form = {N}·({_f(ef)}) = {_f(nef, 3)} eV<br>"
            f"E_ref = {_f(e_elem, 3)} + ({_f(nef, 3)}) = <b>{_f(Eref, 3)}</b> eV<br>"
            f"γ = (E_slab − E_ref)/(2A) = ({_f(Es, 3)} − ({_f(Eref, 3)}))/(2·{_f(A, 2)})<br>"
            f"&nbsp;&nbsp;= {_f(g, 3)}/{_f((2 * A) if A else None, 2)} = "
            f"<b>{_f(r.energy_ev_ang2, 5)} eV/Å²</b> = <b>{_f(r.energy_j_m2, 3)} J/m²</b>"
            f"{_refs_line(md)}</div>")


def _expand_m1(r):
    md = r.metadata
    comp = md.get("slab_composition", {}) or {}
    stoich = md.get("bulk_stoich", {}) or {}
    refs = md.get("elemental_refs_ev", {}) or {}
    n = md.get("normalizing_element"); lam = md.get("lambda_formula_units")
    Es = md.get("slab_energy_ev"); Ec = md.get("bulk_comp_energy_ev")
    A = md.get("area_ang2"); resid = md.get("residual_correction_ev")
    others = [e for e in stoich if e != n]
    terms = " + ".join(f"({comp.get(e, 0)}−{_f(lam, 3)}·{stoich[e]})·({_f(refs.get(e), 3)})"
                       for e in others) or "0"
    vals = " + ".join(_f((comp.get(e, 0) - (lam or 0) * stoich[e]) * (refs.get(e) or 0), 3)
                      for e in others) or "0"
    inner = (Es - (lam or 0) * (Ec or 0) - (resid or 0)) if (Es is not None and Ec is not None) else None
    return ("<div class='cur'><b>" + _head(r) +
            f":</b> &nbsp; λ = a({n})/x({n}) = {md.get('a_n')}/{md.get('x_n')} = {_f(lam, 3)}<br>"
            f"Σ(i≠{n}) (aᵢ−λxᵢ)μᵢ° = {terms}<br>"
            f"&nbsp;&nbsp;= {vals} = <b>{_f(resid, 3)}</b> eV<br>"
            f"γ = [E_slab − λ·E_comp − Σ]/(2A)<br>"
            f"&nbsp;&nbsp;= [{_f(Es, 3)} − {_f(lam, 3)}·({_f(Ec, 3)}) − ({_f(resid, 3)})]/(2·{_f(A, 2)})<br>"
            f"&nbsp;&nbsp;= {_f(inner, 3)}/{_f((2 * A) if A else None, 2)} = "
            f"<b>{_f(r.energy_ev_ang2, 5)} eV/Å²</b> = <b>{_f(r.energy_j_m2, 3)} J/m²</b>"
            f"{_refs_line(md)}</div>")


def _expand_m3(r):
    md = r.metadata
    Ns = md.get("n_atoms_list", []) or []; Es = md.get("e_list", []) or []
    a = md.get("slope_ev_atom"); b = md.get("intercept"); A = md.get("area_ang2"); r2 = md.get("r2")
    pts = ", ".join(f"(N={int(N)}, E={_f(E, 3)})" for N, E in zip(Ns, Es)) or "—"
    return ("<div class='cur'><b>" + _head(r) + f", {len(Ns)} thicknesses:</b><br>"
            f"data: {pts}<br>"
            f"least-squares fit ⇒ a = {_f(a, 4)} eV/atom, &nbsp; b(=2Aγ) = {_f(b, 3)} eV, "
            f"R² = {_f(r2, 4)}<br>"
            f"γ = b/(2A) = {_f(b, 3)}/(2·{_f(A, 2)}) = "
            f"<b>{_f(r.energy_ev_ang2, 5)} eV/Å²</b> = <b>{_f(r.energy_j_m2, 3)} J/m²</b></div>")


def surface_energy_html(state) -> str:
    en = getattr(state, "energies", {}) or {}
    p = [_css(), "<h2>Surface-energy methods — worked out with your current values</h2>",
         "<p class='muted'>Symmetric slab ⇒ the 2A factor. 1 eV/Å² = 16.0218 J/m². "
         "aᵢ = atoms of element i in the slab, N = total atoms, A = one-face area, "
         "μᵢ° = elemental reference (eV/atom). The Σ sums below are expanded term by term.</p>"]
    if not any(en.get(m) for m in ("method1", "method2", "method3")):
        p.append("<p class='muted'><i>No results yet — compute a method on the Energies tab and "
                 "the full term-by-term arithmetic will appear here and update live.</i></p>")
    if en.get("method1"):
        p.append("<h3>Method 1 — explicit decomposition</h3>")
        p.append("<div class='eq'>γ = [E<sub>slab</sub> − λ·E<sub>comp</sub> − "
                 "Σ<sub>i≠n</sub>(a<sub>i</sub>−λx<sub>i</sub>)μ<sub>i</sub>°] / (2A)</div>")
        for r in en["method1"]:
            p.append(_expand_m1(r))
    if en.get("method2"):
        p.append("<h3>Method 2 — formation-energy reference</h3>")
        p.append("<div class='eq'>E<sub>ref</sub> = Σ<sub>i</sub> a<sub>i</sub>μ<sub>i</sub>° + "
                 "N·E<sub>form</sub>; &nbsp; γ = (E<sub>slab</sub> − E<sub>ref</sub>)/(2A)</div>")
        for r in en["method2"]:
            p.append(_expand_m2(r))
    if en.get("method3"):
        p.append("<h3>Method 3 — reference-free linear fit</h3>")
        p.append("<div class='eq'>fit E<sub>slab</sub>(N) = a·N + b; &nbsp; γ = b/(2A)</div>")
        for r in en["method3"]:
            p.append(_expand_m3(r))
    return "".join(p)


class LiveFormulaWindow(QtWidgets.QDialog):
    """Non-modal formula window that re-renders ``builder()`` whenever any of the
    given Qt signals fire — so the worked-out arithmetic tracks your inputs live."""

    def __init__(self, parent, title, builder, signals=()):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(740, 600)
        self.setModal(False)
        self._builder = builder
        lay = QtWidgets.QVBoxLayout(self)
        self.tb = QtWidgets.QTextBrowser(); self.tb.setOpenExternalLinks(True)
        lay.addWidget(self.tb)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.close); lay.addWidget(bb)
        for sig in signals:
            try:
                sig.connect(self.refresh)
            except Exception:
                pass
        self.refresh()

    def refresh(self):
        try:
            self.tb.setHtml(self._builder())
        except Exception as e:
            self.tb.setHtml(f"<pre>formula render error: {e}</pre>")
