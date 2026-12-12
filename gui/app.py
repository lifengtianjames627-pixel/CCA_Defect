"""
RCCA Workflow — Streamlit GUI (local job-pack configurator).

Run from the repo root:

    streamlit run gui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rcca_workflow.family import DEFAULT_WTACRV, ElementSpec, Family  # noqa: E402
from rcca_workflow.pack import PackRequest, emit_pack, zip_pack  # noqa: E402
from rcca_workflow.potential import PotentialRef, resolve_potential_for_emit  # noqa: E402
from rcca_workflow.stages.sqs import default_cif_path  # noqa: E402
from gui.structure_view import show_structure  # noqa: E402
from gui.lattice_search import PROTOTYPES, fetch_cif, search_databases  # noqa: E402


st.set_page_config(page_title="RCCA Workflow", page_icon="⚗️", layout="wide")

_HERO = """
<style>
.rcca-hero {
  background: linear-gradient(115deg, #0F6E6B 0%, #1C8C86 55%, #C4A15A 140%);
  color: #F7F4EE;
  border-radius: 16px;
  padding: 1.15rem 1.4rem 1.05rem 1.4rem;
  margin-bottom: 0.85rem;
  box-shadow: 0 8px 22px rgba(15, 110, 107, 0.18);
}
.rcca-kicker {
  letter-spacing: 0.14em;
  text-transform: uppercase;
  font-size: 0.72rem;
  opacity: 0.85;
  margin-bottom: 0.25rem;
}
.rcca-hero h1 {
  color: #F7F4EE;
  font-size: 1.85rem;
  margin: 0 0 0.3rem 0;
  line-height: 1.15;
}
.rcca-hero p { margin: 0; font-size: 0.98rem; opacity: 0.95; }
.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem;
  border-bottom: 1px solid #E4DDD0;
  background: transparent;
}
.stTabs button[data-baseweb="tab"] {
  background-color: transparent !important;
  border-radius: 0 !important;
  padding: 0.45rem 0.85rem;
  color: #3D4A57;
}
.stTabs button[data-baseweb="tab"]:hover {
  color: #1C2430;
  background-color: transparent !important;
}
.stTabs button[data-baseweb="tab"][aria-selected="true"],
.stTabs button[data-baseweb="tab"][aria-selected="true"]:hover,
.stTabs button[data-baseweb="tab"][aria-selected="true"]:focus {
  background-color: transparent !important;
  color: #0F6E6B !important;
  box-shadow: none !important;
}
.stTabs button[data-baseweb="tab"] p {
  font-weight: 500;
}
.stTabs button[data-baseweb="tab"][aria-selected="true"] p {
  color: #0F6E6B !important;
}
/* Streamlit paints the selected tab as a solid primary-color slab.
   Keep that element, but flatten it into a 2px underline. */
.stTabs [data-baseweb="tab-highlight"] {
  background-color: #0F6E6B !important;
  height: 2px !important;
  border-radius: 0 !important;
  top: auto !important;
  bottom: 0 !important;
}
.stTabs button[data-baseweb="tab"]:focus,
.stTabs button[data-baseweb="tab"]:focus-visible {
  outline: none !important;
  box-shadow: none !important;
}
div[data-testid="stExpander"] {
  border: 1px solid #D5E6E4;
  border-radius: 12px;
  background: #FBF9F4;
}
</style>
<div class="rcca-hero">
  <div class="rcca-kicker">Cascade · cluster job pack</div>
  <h1>RCCA Workflow</h1>
  <p>Load a lattice, set SQS / aging / defect parameters, then download a job pack.
  LAMMPS runs on your cluster, not in this browser.</p>
</div>
"""


def _init_state() -> None:
    """Fill session state once: demo alloy, stage parameters, and pack flags."""
    if "family_rows" not in st.session_state:
        st.session_state.family_rows = [
            {
                "symbol": e.symbol,
                "mass": e.mass,
                "mu_eV": e.mu_eV,
                "fraction": e.fraction,
            }
            for e in DEFAULT_WTACRV.elements
        ]
    defaults = {
        "family_name": DEFAULT_WTACRV.name,
        "potential_id": DEFAULT_WTACRV.potential_id,
        "pot_dir": "",
        "lmp": "lmp",
        "mpirun": "mpirun",
        "pack_name": "rcca_pack",
        "include_sqs": True,
        "include_metro": True,
        "include_vac": True,
        "include_sia": True,
        # Stage 1
        "sqs_rep": "2,2,2",
        "sqs_cutoffs": "4.8",
        "sqs_steps": 5000,
        "sqs_seed": 42,
        "sqs_plateau": 0.0,
        "sqs_ckpt": 30,
        # Stage 2
        "metro_T": 300.0,
        "metro_nprocs": 4,
        "metro_seed": 12345,
        "metro_min_rounds": 10,
        "metro_stable": 3,
        "metro_max_rounds": 200,
        "metro_pe_tol": 1.0,
        "metro_expected": 16,
        # Stage 3
        "vac_samples": 2,
        "vac_seed": 12345,
        "vac_workers": 1,
        "vac_expected": 16,
        "sia_anneal": 1000.0,
        "sia_inserts": 2,
        "sia_md": 500,
        "sia_cool": 1000,
        "sia_seed": 12345,
        "sia_workers": 1,
        "sia_expected": 16,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _parse_rep(text: str) -> list[int]:
    """Parse a supercell repeat such as ``2,2,2`` into three integers."""
    parts = [p.strip() for p in text.replace("×", ",").split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError("supercell_rep must be three integers, e.g. 2,2,2 or 14,14,14")
    return [int(p) for p in parts]


def _parse_cutoffs(text: str) -> list[float]:
    """Parse comma-separated cluster cutoffs in angstroms."""
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("cutoffs required")
    return [float(p) for p in parts]


def build_family_from_ui() -> Family:
    """Build a Family from the element table. Fractions that drift off 1 are rescaled."""
    rows = st.session_state.family_rows
    elements = []
    for row in rows:
        sym = str(row.get("symbol", "")).strip()
        if not sym:
            continue
        elements.append(
            ElementSpec(
                symbol=sym,
                mass=float(row["mass"]),
                mu_eV=float(row["mu_eV"]),
                fraction=float(row["fraction"]),
            )
        )
    if not elements:
        raise ValueError("Add at least one element")
    total = sum(e.fraction for e in elements)
    if abs(total - 1.0) > 1e-6:
        # Soft-normalize for UX when fractions are slightly off.
        elements = [
            ElementSpec(e.symbol, e.mass, e.mu_eV, e.fraction / total) for e in elements
        ]
    return Family(
        name=str(st.session_state.family_name).strip() or "alloy",
        elements=tuple(elements),
        potential_id=str(st.session_state.potential_id).strip() or "local",
    )


def _load_demo_wtacrv() -> None:
    """Reset Family tab to DEFAULT_WTACRV (via on_click — before keyed widgets run)."""
    st.session_state.family_rows = [
        {
            "symbol": e.symbol,
            "mass": e.mass,
            "mu_eV": e.mu_eV,
            "fraction": e.fraction,
        }
        for e in DEFAULT_WTACRV.elements
    ]
    st.session_state.family_name = DEFAULT_WTACRV.name
    st.session_state.potential_id = DEFAULT_WTACRV.potential_id


def page_family() -> None:
    """Family tab: alloy identity, POT_DIR, LAMMPS/MPI commands, and the element table."""
    st.subheader("Family & runtime")
    st.caption(
        "Family = element set + potential identity. Composition = molar fractions inside that family."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.text_input("Family name", key="family_name")
        st.text_input("Potential id / label", key="potential_id")
        st.text_input(
            "POT_DIR (one .tabgap + one .eam.fs)",
            key="pot_dir",
            help="Required to emit Metropolis / Vacancy / SIA packs.",
        )
    with c2:
        st.text_input("LAMMPS binary (LMP)", key="lmp")
        st.text_input("MPI launcher (MPIRUN)", key="mpirun")
        st.button(
            "Load demo W–Ta–Cr–V",
            use_container_width=True,
            on_click=_load_demo_wtacrv,
        )

    st.markdown("**Elements** (fractions should sum to 1; slight drift is auto-normalized)")
    edited = st.data_editor(
        st.session_state.family_rows,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "symbol": st.column_config.TextColumn("Symbol", required=True),
            "mass": st.column_config.NumberColumn("Mass", format="%.6f"),
            "mu_eV": st.column_config.NumberColumn("μ (eV)", format="%.6f"),
            "fraction": st.column_config.NumberColumn("Fraction", format="%.6f", min_value=0.0),
        },
        key="family_editor",
    )
    st.session_state.family_rows = edited

    pot_dir = str(st.session_state.pot_dir).strip()
    if pot_dir:
        try:
            resolved = resolve_potential_for_emit(PotentialRef(pot_dir=Path(pot_dir)))
            if resolved.content_hash.startswith("deferred:"):
                st.info(
                    f"POT_DIR `{resolved.pot_dir_for_jobs()}` will be written into the job pack. "
                    "Files are resolved on your compute host when you run the drivers "
                    "(one `.tabgap` + one `.eam.fs` in that folder)."
                )
            else:
                st.success(
                    f"Potential OK — tabgap=`{resolved.tabgap.name}`, "
                    f"eam=`{resolved.eam_fs.name}`, hash=`{resolved.content_hash[:12]}…`"
                )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"POT_DIR not ready: {exc}")


def _active_cif() -> tuple[Path | bytes, str]:
    """Return the loaded structure bytes, or the bundled bcc W CIF, plus a file suffix."""
    upload = st.session_state.get("sqs_cif_upload")
    if upload is not None:
        return upload, Path(st.session_state.get("sqs_cif_name", "upload.cif")).suffix
    return default_cif_path(), ".cif"


def page_stage1() -> None:
    """Stage 1 tab: load a parent lattice, search databases, and set SQS parameters."""
    st.subheader("Stage 1 — SQS")
    with st.expander("How this step works", expanded=False):
        st.markdown(
            """
1. **Load a parent lattice** — upload a CIF/POSCAR, or keep the bundled bcc W cell.
2. **Check the picture** — the viewer is in the browser (same idea as the ICET-SQS GUI).
3. **Set supercell, cutoffs, and Monte Carlo length**, then emit the pack.
4. **Run `01_sqs/run_sqs.py` on a machine with `icet`.** This cloud app only writes the script.

The load-then-edit order follows the ICET-SQS GUI by Miroslav Lebeda / IMPLANT
(CTU Prague), MIT License (`legacy_icet_sqs/LICENSE`). Full **MP / AFLOW / COD**
search stays in that archived app so this page stays a job-pack builder.
Open the finished POSCAR in **OVITO** on your computer for publication figures.
            """
        )

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("**1. Parent structure**")
        uploaded = st.file_uploader(
            "CIF or POSCAR (optional)",
            type=["cif", "vasp", "poscar"],
            key="sqs_uploader",
            help="Choosing a file does not start SQS. Press Load structure.",
        )
        st.radio(
            "What Load structure should send into the SQS script",
            ["Uploaded file", "Database result", "Bundled bcc W"],
            key="sqs_load_source",
        )

        with st.expander("Search structures online", expanded=False):
            st.caption(
                "Pick one or more databases, then describe the crystal the way SimplySQS does "
                "(M. Lebeda et al.). COD and MC3D need no key. Materials Project uses the key already "
                "in `legacy_icet_sqs/` unless you type your own. AFLOW remains in `legacy_icet_sqs/`."
            )
            databases = st.multiselect(
                "Databases",
                ["COD", "MC3D", "Materials Project"],
                default=["COD", "MC3D"],
                key="db_selected",
            )
            mode = st.radio(
                "Search by",
                ["Elements", "Structure ID", "Space group + elements", "Formula", "Search mineral"],
                horizontal=True,
                key="db_mode",
            )
            limit = st.number_input("Max hits per database", min_value=1, max_value=40, value=15, key="db_limit")
            if mode == "Elements":
                st.text_input("Elements", key="db_elements", placeholder="Na Cl")
            elif mode == "Formula":
                st.text_input("Formula", key="db_formula", placeholder="NaCl or Na Cl")
            elif mode == "Structure ID":
                st.text_input("ID", key="db_struct_id", placeholder="cod_9008469, mp-91, or an MC3D id")
            elif mode == "Space group + elements":
                st.text_input("Elements", key="db_elements", placeholder="W")
                st.text_input("Space-group number", key="db_sg", placeholder="229")
            else:
                st.selectbox("Prototype", list(PROTOTYPES), key="db_proto")
            if "Materials Project" in databases:
                st.text_input(
                    "MP API key (optional, else use public key)",
                    type="password",
                    key="mp_api_key",
                )
            if st.button("Search selected databases", type="primary"):
                status_lines = {db: st.empty() for db in databases}
                for db in databases:
                    status_lines[db].markdown(f"- **{db}:** searching…")

                def _show(db: str, message: str) -> None:
                    line = status_lines.get(db)
                    if line is not None:
                        line.markdown(f"- **{db}:** {message}")

                try:
                    hits, errors = search_databases(
                        databases,
                        mode,
                        elements=str(st.session_state.get("db_elements", "")),
                        formula=str(st.session_state.get("db_formula", "")),
                        structure_id=str(st.session_state.get("db_struct_id", "")),
                        space_group=str(st.session_state.get("db_sg", "")),
                        prototype=str(st.session_state.get("db_proto", "")),
                        mp_api_key=str(st.session_state.get("mp_api_key", "")),
                        limit=int(limit),
                        on_progress=_show,
                    )
                    st.session_state.db_hits = hits
                    if errors and not hits:
                        st.error("; ".join(errors))
                    elif not hits:
                        st.warning("No structures matched.")
                except Exception as exc:  # noqa: BLE001
                    st.session_state.db_hits = []
                    st.error(str(exc))
            found = st.session_state.get("db_hits") or []
            if found:
                labels = [hit.label for hit in found]
                st.selectbox("Result", labels, key="db_hit_choice")

        if st.button("Load structure", type="primary", use_container_width=True):
            source = st.session_state.get("sqs_load_source", "Uploaded file")
            try:
                if source == "Uploaded file":
                    if uploaded is None:
                        st.error("Choose a CIF or POSCAR first.")
                    else:
                        st.session_state.sqs_cif_upload = uploaded.getvalue()
                        st.session_state.sqs_cif_name = uploaded.name
                        st.rerun()
                elif source == "Database result":
                    found = st.session_state.get("db_hits") or []
                    choice = st.session_state.get("db_hit_choice")
                    hit = next((h for h in found if h.label == choice), None)
                    if hit is None:
                        st.error("Search and select a database structure first.")
                    else:
                        cif = fetch_cif(hit, mp_api_key=str(st.session_state.get("mp_api_key", "")))
                        safe = hit.record_id.replace("/", "_")
                        st.session_state.sqs_cif_upload = cif
                        st.session_state.sqs_cif_name = f"{hit.source.lower()}_{safe}.cif"
                        st.rerun()
                else:
                    st.session_state.sqs_cif_upload = None
                    st.session_state.sqs_cif_name = default_cif_path().name
                    st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

        src, suffix = _active_cif()
        name = st.session_state.get("sqs_cif_name") or default_cif_path().name
        if st.session_state.get("sqs_cif_upload") is not None or st.session_state.get("sqs_cif_name"):
            st.success(f"In the SQS script: `{name}`")
        else:
            st.caption(f"Nothing loaded yet. SQS will use `{name}` until you press Load structure.")
    with right:
        st.markdown("**Preview**")
        show_structure(src, suffix=suffix or ".cif")

    st.markdown("**2. SQS settings** (written into `01_sqs/`)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.text_input("Supercell rep (nx,ny,nz)", key="sqs_rep")
        st.text_input("Cutoffs (Å)", key="sqs_cutoffs")
    with c2:
        st.number_input("MC steps", min_value=1, key="sqs_steps")
        st.number_input("Seed", min_value=0, key="sqs_seed")
    with c3:
        st.number_input("Plateau idle (s, 0=off)", min_value=0.0, key="sqs_plateau")
        st.number_input("Checkpoint (s)", min_value=0, key="sqs_ckpt")
    st.info(
        "Emit writes a runnable `01_sqs/` pack. Full `run` needs `icet` on the compute host "
        "(often Linux/WSL, not bare Windows)."
    )


def page_stage2() -> None:
    """Stage 2 tab: Metropolis aging temperature, rounds, and the swap schematic."""
    st.subheader("Stage 2 — Metropolis aging")
    with st.expander("How this step works", expanded=False):
        st.markdown(
            """
The pack copies Stage 1 `poscar_out` in as `poscar_in`, relaxes it, then runs
atom-swap Monte Carlo. **Preview the SQS cell on Stage 1**; after the job
finishes, open `aged.data` in **OVITO**. This page only sets temperature,
MPI ranks, and the stop rules that go into `run_metropolis.py`.
            """
        )
    st.image(
        str(ROOT / "gui" / "assets" / "metropolis_swap.jpg"),
        caption="One accepted swap: the corner W and the neighbouring Ta exchange sites. Static figure, not a live viewer.",
        use_container_width=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("Temperature (K)", min_value=1.0, key="metro_T")
        st.number_input("NPROCS (16 forbidden)", min_value=1, max_value=8, key="metro_nprocs")
    with c2:
        st.number_input("Seed", min_value=0, key="metro_seed")
        st.number_input("Expected atoms", min_value=2, key="metro_expected")
    with c3:
        st.number_input("MIN_ROUNDS", min_value=1, key="metro_min_rounds")
        st.number_input("STABLE_ROUNDS", min_value=1, key="metro_stable")
        st.number_input("MAX_ROUNDS", min_value=1, key="metro_max_rounds")
        st.number_input("PE_TOL_MEV", min_value=0.0, key="metro_pe_tol")


def page_stage3() -> None:
    """Stage 3 tab: vacancy and SIA sample counts, seeds, and the pair schematic."""
    st.subheader("Stage 3 — Vacancy & SIA")
    with st.expander("How this step works", expanded=False):
        st.markdown(
            """
Both drivers start from Metropolis `aged.data`. Vacancy samples sites and
writes `v_form_e.csv`. SIA inserts one extra atom, anneals, and records
formation energy plus an **element-pair** label (not dumbbell geometry).
Inspect relaxed cells in **OVITO**; this app does not render LAMMPS trajectories.
            """
        )
    st.caption(
        "Both stages chain from Metropolis `aged.data`. "
        "SIA labels **element pairs only** (no octahedral / ⟨hkl⟩ geometry)."
    )
    st.image(
        str(ROOT / "gui" / "assets" / "formation_pairs.jpg"),
        caption="Left: a vacant site. Right: Cr–V, W–Ta, and Mo–Nb pairs. Colors label chemistry only.",
        use_container_width=True,
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**Vacancy**")
        st.number_input("Samples / element", min_value=1, key="vac_samples")
        st.number_input("SITE_SEED", min_value=0, key="vac_seed")
        st.number_input("NWORKERS", min_value=1, key="vac_workers")
        st.number_input("Expected atoms", min_value=2, key="vac_expected")
    with right:
        st.markdown("**SIA anneal**")
        st.number_input("ANNEAL_K", min_value=1.0, key="sia_anneal")
        st.number_input("Inserts / element", min_value=1, key="sia_inserts")
        st.number_input("MD_STEPS", min_value=1, key="sia_md")
        st.number_input("COOL_STEPS", min_value=1, key="sia_cool")
        st.number_input("SITE_SEED (SIA)", min_value=0, key="sia_seed")
        st.number_input("NWORKERS (SIA)", min_value=1, key="sia_workers")
        st.number_input("Expected atoms (SIA)", min_value=2, key="sia_expected")


def _sqs_params() -> dict:
    """SQS driver parameters. A loaded CIF is copied into the pack; otherwise the stage default is used."""
    rep = _parse_rep(st.session_state.sqs_rep)
    params = {
        "supercell_rep": rep,
        "target_total_atoms": 2 * rep[0] * rep[1] * rep[2],
        "cutoffs": _parse_cutoffs(st.session_state.sqs_cutoffs),
        "n_mc_steps": int(st.session_state.sqs_steps),
        "seed": int(st.session_state.sqs_seed),
        "plateau_idle_sec": float(st.session_state.sqs_plateau),
        "checkpoint_sec": int(st.session_state.sqs_ckpt),
    }
    blob = st.session_state.get("sqs_cif_upload")
    if blob:
        upload_dir = ROOT / "packs" / "_gui_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        name = Path(str(st.session_state.get("sqs_cif_name") or "upload.cif")).name
        dest = upload_dir / name
        dest.write_bytes(blob)
        params["cif_in"] = str(dest)
    return params


def _metro_params() -> dict:
    """Metropolis aging parameters written into the stage-2 driver."""
    return {
        "temperature_k": float(st.session_state.metro_T),
        "nprocs": int(st.session_state.metro_nprocs),
        "seed": int(st.session_state.metro_seed),
        "min_rounds": int(st.session_state.metro_min_rounds),
        "stable_rounds": int(st.session_state.metro_stable),
        "max_rounds": int(st.session_state.metro_max_rounds),
        "pe_tol_mev": float(st.session_state.metro_pe_tol),
        "expected_natoms": int(st.session_state.metro_expected),
    }


def _vac_params() -> dict:
    """Vacancy formation-energy sample counts and seeds."""
    return {
        "samples_per_element": int(st.session_state.vac_samples),
        "site_seed": int(st.session_state.vac_seed),
        "nworkers": int(st.session_state.vac_workers),
        "expected_natoms": int(st.session_state.vac_expected),
    }


def _sia_params() -> dict:
    """SIA insertion, anneal, and quench parameters."""
    return {
        "anneal_k": float(st.session_state.sia_anneal),
        "inserts_per_element": int(st.session_state.sia_inserts),
        "md_steps": int(st.session_state.sia_md),
        "cool_steps": int(st.session_state.sia_cool),
        "site_seed": int(st.session_state.sia_seed),
        "nworkers": int(st.session_state.sia_workers),
        "expected_natoms": int(st.session_state.sia_expected),
    }


def page_export() -> None:
    """Pack tab: choose stages, emit the job folder, and offer a zip download."""
    st.subheader("Pack export")
    st.caption("Writes a chained folder you can copy to a cluster. Optional zip download.")

    c1, c2 = st.columns(2)
    with c1:
        st.text_input("Pack folder name", key="pack_name")
        st.checkbox("Include Stage 1 SQS", key="include_sqs")
        st.checkbox("Include Stage 2 Metropolis", key="include_metro")
    with c2:
        st.checkbox("Include Stage 3-1 Vacancy", key="include_vac")
        st.checkbox("Include Stage 3-2 SIA (pair chemistry only)", key="include_sia")

    out_root = ROOT / "packs"
    st.write(f"Packs are written under `{out_root}`")

    if st.button("Emit job pack", type="primary", use_container_width=True):
        try:
            family = build_family_from_ui()
            pot_dir = str(st.session_state.pot_dir).strip() or None
            needs_pot = (
                st.session_state.include_metro
                or st.session_state.include_vac
                or st.session_state.include_sia
            )
            if needs_pot and not pot_dir:
                st.error("Set POT_DIR on the Family tab before emitting Metropolis/Vacancy/SIA.")
                return

            pack_dir = out_root / str(st.session_state.pack_name).strip()
            req = PackRequest(
                family=family,
                pack_dir=pack_dir,
                pot_dir=Path(pot_dir) if pot_dir else None,
                lmp=str(st.session_state.lmp).strip() or "lmp",
                mpirun=str(st.session_state.mpirun).strip() or "mpirun",
                include_sqs=bool(st.session_state.include_sqs),
                include_metropolis=bool(st.session_state.include_metro),
                include_vacancy=bool(st.session_state.include_vac),
                include_sia=bool(st.session_state.include_sia),
                sqs_params=_sqs_params(),
                metro_params=_metro_params(),
                vacancy_params=_vac_params(),
                sia_params=_sia_params(),
            )
            result = emit_pack(req)
            st.session_state["last_pack"] = str(result.pack_dir)
            st.success(f"Wrote pack → `{result.pack_dir}`")
            st.json(
                {
                    "stages": {k: v.name for k, v in result.stage_dirs.items()},
                    "readme": result.readme.name,
                }
            )
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))

    last = st.session_state.get("last_pack")
    if last and Path(last).is_dir():
        st.markdown(f"Last pack: `{last}`")
        if st.button("Build zip for download", use_container_width=True):
            zpath = zip_pack(Path(last))
            data = zpath.read_bytes()
            st.download_button(
                "Download zip",
                data=data,
                file_name=zpath.name,
                mime="application/zip",
                use_container_width=True,
            )


def main() -> None:
    """Render the hero, quick start, and the five workflow tabs."""
    _init_state()
    st.markdown(_HERO, unsafe_allow_html=True)
    with st.expander("Quick start", expanded=True):
        st.markdown(
            """
| Step | What you do here | What you do on the cluster |
| --- | --- | --- |
| Family | Elements, fractions, **POT_DIR** (Linux path is fine) | Folder must contain one `.tabgap` and one `.eam.fs` |
| Stage 1 | Upload CIF or use bcc W, set supercell | `python 01_sqs/run_sqs.py` (needs `icet`) |
| Stage 2–3 | Temperature, samples, anneal length | `run_metropolis.py`, then vacancy / SIA |
| Export | **Emit job pack** → **Download zip** | Unzip and run in order |

SQS file loading follows the ICET-SQS GUI (Miroslav Lebeda, IMPLANT / CTU Prague, **MIT**).
See `NOTICE` and `legacy_icet_sqs/LICENSE`.
            """
        )

    tabs = st.tabs(["Family", "Stage 1 SQS", "Stage 2 Metropolis", "Stage 3 Defects", "Pack export"])
    with tabs[0]:
        page_family()
    with tabs[1]:
        page_stage1()
    with tabs[2]:
        page_stage2()
    with tabs[3]:
        page_stage3()
    with tabs[4]:
        page_export()


if __name__ == "__main__":
    main()
