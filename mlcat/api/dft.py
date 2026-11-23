"""
mlcat.api.dft
DFT (VASP) input preparation for slabs and bulk references — the GUI's writer
(``mlcat.core.optimizer.generate_vasp_inputs`` / ``generate_vasp_bulk_inputs``)
with the same defaults:

* one folder per structure with POSCAR (one block per species; fixed atoms as
  Selective dynamics), INCAR, KPOINTS (Γ 3×3×1 slabs, 7×7×7 bulk) and a
  POTCAR.note saying which POTCARs to concatenate (POTCARs are licensed and
  never written);
* pass MLFF-relaxed slab results to start DFT from the ML geometry (the folder
  then gets a GEOMETRY.txt).

After the DFT runs, read the energies back with
:func:`mlcat.api.slab_result_from_file` and feed them to the methods.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from mlcat.core import optimizer as OPT


def default_incar(bulk: bool = False) -> dict:
    return dict(OPT._DEFAULT_INCAR_BULK) if bulk else OPT.get_default_incar()


def _deliver(data: bytes, out):
    """Return the zip bytes (out=None), write a .zip, or extract into a folder."""
    if out is None:
        return data
    out = Path(out)
    if out.suffix.lower() == ".zip":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    else:
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(out)
    return None


def write_vasp_inputs(items, out=None, *, incar_overrides: dict | None = None,
                      kpoints_text: str | None = None, potcar_functional: str = "PBE"):
    """VASP inputs for slabs.

    items : slab entries (from generate_slabs) or slab results (from relax_slab:
            their relaxed ``atoms`` are written, with a GEOMETRY.txt).
    out   : a ``.zip`` path, a folder, or None (return the zip as bytes).

    Each slab goes into a folder named by its ``uid`` (e.g. ``s003``; entries
    without one are numbered ``slab000``, ``slab001``, …), and ``index.json``
    lists for every folder the uid, label, Miller index, thickness and
    termination, so the energies can be read back with
    ``slab_result_from_file(entry, f"<runs>/{entry['uid']}/OUTCAR")``.
    """
    items = [it for it in items
             if (it.get("entry") or it).get("slab") is not None or it.get("atoms") is not None]
    uids = [(it.get("entry") or it).get("uid") for it in items]
    use_uid = all(uids) and len(set(uids)) == len(uids)
    dicts, index = [], []
    for i, it in enumerate(items):
        entry = it.get("entry") or it
        d = dict(entry)
        if ("entry" in it and it.get("atoms") is not None     # a slab result that
                and it.get("energy_ev") is not None):         # relaxed (else: as generated)
            d["atoms"] = it["atoms"]
            d["geometry_note"] = (
                f"Geometry relaxed with {it.get('force_field', '?')} "
                f"(E = {it.get('energy_ev')} eV, converged = {it.get('converged')}).")
        folder = str(uids[i]) if use_uid else f"slab{i:03d}"
        d["label"] = folder                     # the writer names the folder by the label
        dicts.append(d)
        index.append({"folder": folder, "uid": entry.get("uid"),
                      "label": entry.get("label", ""),
                      "miller": [int(x) for x in entry.get("miller", (0, 0, 0))],
                      "thickness_A": entry.get("thickness"),
                      "termination": entry.get("top_element"),
                      "composition": entry.get("composition"),
                      "shift": entry.get("shift"), "term_index": entry.get("index"),
                      "geometry": "relaxed" if "geometry_note" in d else "as generated"})
    data = OPT.generate_vasp_inputs(dicts, incar_overrides=incar_overrides,
                                    kpoints_text=kpoints_text,
                                    potcar_functional=potcar_functional)
    buf = io.BytesIO(data)
    with zipfile.ZipFile(buf, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("index.json", json.dumps(index, indent=2, default=str))
    return _deliver(buf.getvalue(), out)


def write_vasp_bulk_inputs(structures, out=None, *, incar_overrides: dict | None = None,
                           kpoints_text: str | None = None, potcar_functional: str = "PBE"):
    """VASP inputs (ISIF=2, positions only) for bulk references.

    structures : list of (label, pymatgen Structure or ASE Atoms), or a dict.
    """
    if isinstance(structures, dict):
        structures = list(structures.items())
    data = OPT.generate_vasp_bulk_inputs(list(structures), incar_overrides=incar_overrides,
                                         kpoints_text=kpoints_text,
                                         potcar_functional=potcar_functional)
    return _deliver(data, out)
