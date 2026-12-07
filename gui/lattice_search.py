"""Fetch a parent lattice from public crystal databases.

COD query parameters follow the ICET-SQS GUI (MIT):

    Copyright (c) 2025 Miroslav Lebeda, IMPLANT Team, CTU Prague
    ``legacy_icet_sqs/`` — element search uses ``el1``… plus ``strictmin``/``strictmax``
    against https://www.crystallography.net/cod/result

This file is a short reimplementation for the RCCA job-pack GUI. It does not
copy the AFLOW client (that code stays in ``legacy_icet_sqs/``).
"""

from __future__ import annotations

from typing import Any

import requests

_COD = "https://www.crystallography.net/cod"
_HEADERS = {"User-Agent": "RCCA-Workflow/0.1 (structure search; research)"}


def search_cod_elements(elements: list[str], *, limit: int = 20) -> list[dict[str, Any]]:
    """Exact element-set search on the Crystallography Open Database."""
    elems = [e.strip() for e in elements if e.strip()]
    if not elems:
        raise ValueError("Enter at least one element symbol")
    params: dict[str, str] = {"format": "json", "detail": "1"}
    for i, el in enumerate(elems, start=1):
        params[f"el{i}"] = el
    params["strictmin"] = str(len(elems))
    params["strictmax"] = str(len(elems))
    response = requests.get(f"{_COD}/result", params=params, headers=_HEADERS, timeout=30)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        return []
    return data[:limit]


def fetch_cod_cif(file_id: str) -> bytes:
    response = requests.get(f"{_COD}/{file_id}.cif", headers=_HEADERS, timeout=30)
    response.raise_for_status()
    return response.content


def search_mp_formula(api_key: str, formula: str, *, limit: int = 10) -> list[dict[str, str]]:
    """Materials Project summary search. Requires the user's own API key."""
    try:
        from mp_api.client import MPRester
    except ImportError as exc:
        raise RuntimeError("Install mp-api to search Materials Project") from exc

    formula = formula.strip()
    if not formula:
        raise ValueError("Enter a formula such as W or MoNbTa")
    with MPRester(api_key.strip()) as rester:
        docs = rester.materials.summary.search(
            formula=formula,
            fields=["material_id", "formula_pretty", "symmetry"],
            num_chunks=1,
            chunk_size=limit,
        )
    rows = []
    for doc in list(docs)[:limit]:
        mid = getattr(doc, "material_id", None) or doc.get("material_id")
        pretty = getattr(doc, "formula_pretty", None) or doc.get("formula_pretty")
        rows.append({"material_id": str(mid), "formula": str(pretty)})
    return rows


def fetch_mp_cif(api_key: str, material_id: str) -> bytes:
    from mp_api.client import MPRester
    from pymatgen.io.cif import CifWriter

    with MPRester(api_key.strip()) as rester:
        structure = rester.get_structure_by_material_id(material_id)
    return CifWriter(structure).__str__().encode("utf-8")
