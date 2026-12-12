"""Browser structure preview (py3Dmol) with a matplotlib fallback.

3D viewing follows the same idea as the ICET-SQS GUI (py3Dmol in the page).
That application is MIT-licensed:

    Copyright (c) 2025 Miroslav Lebeda, IMPLANT Team, CTU Prague
    https://github.com/bracerino/icet-sqs-gui

This module is new code for RCCA Workflow. It does not copy the MP/AFLOW/COD
search implementation; that full interface remains in ``legacy_icet_sqs/``
under the same MIT license. OVITO is a desktop program — open exported POSCAR
or ``aged.data`` there after the job pack runs.
"""

from __future__ import annotations

import io
from pathlib import Path

import streamlit as st


def load_atoms(source: Path | bytes, *, suffix: str = ".cif"):
    """Read a CIF or POSCAR from a path or from uploaded bytes into an ASE Atoms object."""
    from ase.io import read

    if isinstance(source, (bytes, bytearray)):
        return read(io.BytesIO(source), format=_ase_format(suffix))
    return read(str(source))


def _ase_format(suffix: str) -> str:
    """Map a file suffix to the ASE reader name. Unknown suffixes are treated as CIF."""
    suf = suffix.lower()
    if suf in {".cif", "cif"}:
        return "cif"
    if suf in {".xyz", "xyz"}:
        return "xyz"
    if suf in {".vasp", ".poscar", "vasp", "poscar"}:
        return "vasp"
    return "cif"


def show_structure(source: Path | bytes, *, suffix: str = ".cif", height: int = 420) -> None:
    """Embed a unit-cell view. Prefer py3Dmol; fall back to a 3D scatter."""
    try:
        atoms = load_atoms(source, suffix=suffix)
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not read structure for preview: {exc}")
        return

    symbols = atoms.get_chemical_symbols()
    st.caption(
        f"{len(atoms)} atoms · {', '.join(sorted(set(symbols)))} · "
        "browser preview (py3Dmol). For publication figures use OVITO on the cluster files."
    )
    if _try_py3dmol(atoms, height=height):
        return
    _matplotlib_fallback(atoms)


def _try_py3dmol(atoms, *, height: int) -> bool:
    """Embed an interactive py3Dmol view. Return False when the package is missing."""
    try:
        import py3Dmol
    except ImportError:
        return False
    xyz = _xyz_block(atoms)
    view = py3Dmol.view(width=720, height=height)
    view.addModel(xyz, "xyz")
    view.setStyle({"sphere": {"scale": 0.35}})
    view.zoomTo()
    view.addUnitCell()
    html = view._make_html()
    st.components.v1.html(html, height=height + 20, scrolling=False)
    return True


def _xyz_block(atoms) -> str:
    """Serialize positions as an XYZ block, which is what py3Dmol ingests."""
    lines = [str(len(atoms)), "rcca preview"]
    for atom in atoms:
        x, y, z = atom.position
        lines.append(f"{atom.symbol} {x:.6f} {y:.6f} {z:.6f}")
    return "\n".join(lines)


def _matplotlib_fallback(atoms) -> None:
    """Static 3D scatter used only when py3Dmol is not installed."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5.2, 4.2))
    ax = fig.add_subplot(111, projection="3d")
    pos = atoms.get_positions()
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=40)
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_zlabel("z (Å)")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Install `py3Dmol` for an interactive view (`pip install py3Dmol`).")
