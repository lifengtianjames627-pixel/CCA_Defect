"""Search COD, Materials Project, and MC3D for a parent lattice.

COD ``el*`` / ``strictmin`` / ``strictmax`` parameters follow the ICET-SQS GUI (MIT):

    Copyright (c) 2025 Miroslav Lebeda, IMPLANT Team, CTU Prague
    ``legacy_icet_sqs/``

MC3D uses the public OPTIMADE endpoint
``https://optimade.materialscloud.org/main/mc3d-pbesol-v1/v1/structures``.
AFLOW stays in ``legacy_icet_sqs/``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

import requests

_COD = "https://www.crystallography.net/cod"
_MC3D = "https://optimade.materialscloud.org/main/mc3d-pbesol-v1/v1/structures"
_HEADERS = {"User-Agent": "RCCA-Workflow/0.1 (structure search; research)"}
# Same key already published in legacy_icet_sqs/st_trans.py so a hosted page can search MP
# without asking every visitor. A key typed in the GUI overrides this.
_DEFAULT_MP_API_KEY = "UtfGa1BUI3RlWYVwfpMco2jVt8ApHOye"

PROTOTYPES: dict[str, dict[str, str]] = {
    "bcc W (Im-3m)": {"elements": "W", "sg": "229"},
    "fcc Cu (Fm-3m)": {"elements": "Cu", "sg": "225"},
    "bcc Mo (Im-3m)": {"elements": "Mo", "sg": "229"},
    "NaCl (Fm-3m)": {"elements": "Na Cl", "sg": "225"},
    "CsCl (Pm-3m)": {"elements": "Cs Cl", "sg": "221"},
}


@dataclass(frozen=True)
class LatticeHit:
    """One search row: which database, its record id, and the label shown in the GUI."""

    source: str
    record_id: str
    label: str


def search_databases(
    databases: list[str],
    mode: str,
    *,
    elements: str = "",
    formula: str = "",
    structure_id: str = "",
    space_group: str = "",
    prototype: str = "",
    mp_api_key: str = "",
    limit: int = 15,
    on_progress: Callable[[str, str], None] | None = None,
) -> tuple[list[LatticeHit], list[str]]:
    """Query the selected databases in parallel. A typed MP key overrides the public default.

    ``on_progress(database, message)`` runs on the caller thread when a search
    starts and when that database finishes. Returns hits plus one error string
    per failed database.
    """
    elems = elements.split()
    if mode == "Search mineral":
        spec = PROTOTYPES.get(prototype)
        if spec is None:
            raise ValueError("Pick a mineral / prototype")
        elems = spec["elements"].split()
        space_group = spec["sg"]
        mode = "Space group + elements"

    def _one(db: str) -> tuple[str, list[LatticeHit], str | None]:
        try:
            if db == "COD":
                found = _search_cod(mode, elems, formula, structure_id, space_group, limit)
            elif db == "MC3D":
                found = _search_mc3d(mode, elems, formula, structure_id, space_group, limit)
            elif db == "Materials Project":
                found = _search_mp(mode, elems, formula, structure_id, space_group, mp_api_key, limit)
            else:
                raise ValueError(f"Unknown database {db}")
        except Exception as exc:  # noqa: BLE001
            return db, [], str(exc)
        return db, found, None

    hits: list[LatticeHit] = []
    errors: list[str] = []
    if not databases:
        return hits, errors
    for db in databases:
        if on_progress:
            on_progress(db, "searching…")
    with ThreadPoolExecutor(max_workers=len(databases)) as pool:
        futures = [pool.submit(_one, db) for db in databases]
        for future in as_completed(futures):
            db, found, err = future.result()
            hits.extend(found)
            if err:
                errors.append(f"{db}: {err}")
                if on_progress:
                    on_progress(db, f"failed — {err}")
            elif on_progress:
                on_progress(db, f"{len(found)} structures")
    return hits, errors


def fetch_cif(hit: LatticeHit, *, mp_api_key: str = "") -> bytes:
    """Download or rebuild a CIF for one search hit. Called only after Load structure."""
    if hit.source == "COD":
        response = requests.get(f"{_COD}/{hit.record_id}.cif", headers=_HEADERS, timeout=40)
        response.raise_for_status()
        return response.content
    if hit.source == "MC3D":
        return _mc3d_cif(hit.record_id)
    if hit.source == "MP":
        return _mp_cif(mp_api_key, hit.record_id)
    raise ValueError(f"Unknown source {hit.source}")


def _search_cod(mode, elems, formula, structure_id, space_group, limit) -> list[LatticeHit]:
    """COD result API. Same ``el*`` / ``strictmin`` query shape as the ICET-SQS GUI."""
    params: dict[str, str] = {"format": "json", "detail": "1"}
    if mode == "Elements":
        _cod_elements(params, elems)
    elif mode == "Formula":
        params["formula"] = " ".join(sorted(formula.replace(",", " ").split()))
    elif mode == "Structure ID":
        params["id"] = structure_id.replace("cod_", "").strip()
    elif mode == "Space group + elements":
        _cod_elements(params, elems)
        params["space_group_number"] = str(int(space_group))
    else:
        raise ValueError(mode)
    response = requests.get(f"{_COD}/result", params=params, headers=_HEADERS, timeout=40)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        return []
    hits = []
    for row in data[:limit]:
        fid = str(row.get("file", ""))
        if not fid:
            continue
        hits.append(
            LatticeHit(
                "COD",
                fid,
                f"COD {fid}  {row.get('formula', '')}  sg {row.get('sg', '')}",
            )
        )
    return hits


def _cod_elements(params: dict[str, str], elems: list[str]) -> None:
    """Add one COD ``elN`` parameter per element and lock the element count."""
    if not elems:
        raise ValueError("Enter element symbols separated by spaces")
    for i, el in enumerate(elems, start=1):
        params[f"el{i}"] = el
    params["strictmin"] = str(len(elems))
    params["strictmax"] = str(len(elems))


def _search_mc3d(mode, elems, formula, structure_id, space_group, limit) -> list[LatticeHit]:
    """MC3D via the public OPTIMADE endpoint. Element filters must be quoted."""
    if mode == "Formula":
        elems = _elements_from_formula(formula)
    if mode == "Structure ID":
        filt = f'id="{structure_id.strip()}"'
    elif mode in {"Elements", "Space group + elements", "Formula"}:
        if not elems:
            raise ValueError("MC3D needs element symbols (or a formula)")
        parts = [f'elements HAS "{el}"' for el in elems]
        parts.append(f"nelements={len(elems)}")
        if mode == "Space group + elements" and space_group.strip():
            parts.append(f"nperiodic_dimensions=3")
        filt = " AND ".join(parts)
    else:
        raise ValueError(mode)
    response = requests.get(
        _MC3D,
        params={
            "filter": filt,
            "page_limit": min(limit, 40),
            "response_fields": "chemical_formula_reduced,nsites",
        },
        headers=_HEADERS,
        timeout=40,
    )
    response.raise_for_status()
    hits = []
    for entry in response.json().get("data", [])[:limit]:
        attrs = entry.get("attributes") or {}
        rid = str(entry.get("id"))
        formula_s = attrs.get("chemical_formula_reduced", "")
        hits.append(LatticeHit("MC3D", rid, f"MC3D {rid}  {formula_s}"))
    return hits


def _mc3d_cif(record_id: str) -> bytes:
    """Turn one MC3D structure (lattice, species, Cartesian sites) into CIF text."""
    response = requests.get(
        _MC3D,
        params={
            "filter": f'id="{record_id}"',
            "response_fields": "lattice_vectors,species_at_sites,cartesian_site_positions",
            "page_limit": 1,
        },
        headers=_HEADERS,
        timeout=40,
    )
    response.raise_for_status()
    data = response.json().get("data") or []
    if not data:
        raise FileNotFoundError(f"MC3D id {record_id} not found")
    attrs = data[0]["attributes"]
    from pymatgen.core import Lattice, Structure
    from pymatgen.io.cif import CifWriter

    structure = Structure(
        Lattice(attrs["lattice_vectors"]),
        attrs["species_at_sites"],
        attrs["cartesian_site_positions"],
        coords_are_cartesian=True,
    )
    return str(CifWriter(structure)).encode("utf-8")


def _mp_key(api_key: str) -> str:
    """Use the visitor's key when one was typed; otherwise the key shipped with the app."""
    key = (api_key or "").strip() or _DEFAULT_MP_API_KEY
    if not key:
        raise ValueError("Materials Project needs an API key")
    return key


def _search_mp(mode, elems, formula, structure_id, space_group, api_key, limit) -> list[LatticeHit]:
    """Materials Project summary search through ``MPRester``."""
    api_key = _mp_key(api_key)
    try:
        from mp_api.client import MPRester
    except ImportError as exc:
        raise RuntimeError("pip install mp-api") from exc

    kwargs: dict[str, Any] = {
        "fields": ["material_id", "formula_pretty"],
        "chunk_size": limit,
        "num_chunks": 1,
    }
    if mode == "Elements":
        kwargs["elements"] = elems
        kwargs["num_elements"] = (len(elems), len(elems))
    elif mode == "Formula":
        kwargs["formula"] = formula.replace(" ", "")
    elif mode == "Structure ID":
        kwargs["material_ids"] = [structure_id.strip()]
    elif mode == "Space group + elements":
        kwargs["elements"] = elems
        kwargs["num_elements"] = (len(elems), len(elems))
        kwargs["spacegroup_number"] = int(space_group)
    else:
        raise ValueError(mode)

    with MPRester(api_key) as rester:
        docs = rester.materials.summary.search(**kwargs)
    hits = []
    for doc in list(docs)[:limit]:
        mid = str(getattr(doc, "material_id", None) or doc["material_id"])
        pretty = getattr(doc, "formula_pretty", None) or ""
        hits.append(LatticeHit("MP", mid, f"MP {mid}  {pretty}"))
    return hits


def _mp_cif(api_key: str, material_id: str) -> bytes:
    """Fetch one Materials Project structure and write it as a CIF."""
    from mp_api.client import MPRester
    from pymatgen.io.cif import CifWriter

    with MPRester(_mp_key(api_key)) as rester:
        structure = rester.get_structure_by_material_id(material_id)
    return str(CifWriter(structure)).encode("utf-8")


def _elements_from_formula(formula: str) -> list[str]:
    """Split a formula such as ``NaCl`` or ``Na Cl`` into element symbols."""
    text = formula.replace(",", " ")
    tokens = []
    for part in text.split():
        letters = "".join(ch for ch in part if ch.isalpha())
        if letters:
            # Split NaCl style tokens into element symbols of length 1–2.
            i = 0
            while i < len(letters):
                if i + 1 < len(letters) and letters[i + 1].islower():
                    tokens.append(letters[i : i + 2])
                    i += 2
                else:
                    tokens.append(letters[i])
                    i += 1
    return tokens
