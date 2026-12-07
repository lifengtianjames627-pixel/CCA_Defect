"""Resolve tabGAP + eam/fs hybrid potential files (same contract as ex_scripts)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class PotentialRef:
    """How to find the potential: local POT_DIR now; API download later."""

    pot_dir: Optional[Path] = None
    api_id: Optional[str] = None
    family_name: str = ""


@dataclass(frozen=True)
class ResolvedPotential:
    """Concrete files locked for a job pack / stage run."""

    pot_dir: Path
    tabgap: Path
    eam_fs: Path
    content_hash: str
    pair_style: str = "hybrid/overlay tabgap eam/fs"
    pot_dir_label: str = ""

    def pot_dir_for_jobs(self) -> str:
        """Path written to manifests / POT_DIR for drivers (preserves POSIX cluster paths)."""
        return self.pot_dir_label or str(self.pot_dir)

    def to_dict(self, *, relative_to: Optional[Path] = None) -> dict:
        deferred = self.content_hash.startswith("deferred:")

        def rel(p: Path) -> str:
            if relative_to is None:
                return str(p)
            try:
                return str(p.resolve().relative_to(relative_to.resolve()))
            except ValueError:
                return str(p.resolve())

        if relative_to is None and deferred:
            base = self.pot_dir_for_jobs().rstrip("/")
            return {
                "pot_dir": self.pot_dir_for_jobs(),
                "tabgap": f"{base}/*.tabgap",
                "eam_fs": f"{base}/*.eam.fs",
                "content_hash": self.content_hash,
                "pair_style": self.pair_style,
                "deferred": True,
            }

        return {
            "pot_dir": self.pot_dir_for_jobs() if relative_to is None else rel(self.pot_dir),
            "tabgap": rel(self.tabgap),
            "eam_fs": rel(self.eam_fs),
            "content_hash": self.content_hash,
            "pair_style": self.pair_style,
        }

    def pair_coeff_block(self, *, types_comment: str = "") -> str:
        """LAMMPS pair_style / pair_coeff fragment used by Stages 2–3."""
        comment = f"  # {types_comment}" if types_comment else ""
        return (
            f"pair_style      {self.pair_style}\n"
            f"pair_coeff      * * tabgap {self.tabgap.as_posix()}{comment}\n"
            f"pair_coeff      * * eam/fs  {self.eam_fs.as_posix()}{comment}\n"
        )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pot_dir_from_ref(ref: PotentialRef) -> Path:
    if ref.pot_dir is None and ref.api_id:
        raise NotImplementedError(
            "API potential download is not implemented in v1; set pot_dir "
            "(same as ex_scripts POT_DIR)."
        )
    if ref.pot_dir is None:
        raise ValueError("PotentialRef.pot_dir is required (env POT_DIR)")
    return Path(ref.pot_dir).expanduser()


def _canonical_pot_dir_label(ref: PotentialRef) -> str:
    """User-facing POT_DIR string for job packs (avoid Windows rewriting `/home/...`)."""
    raw = str(ref.pot_dir).strip()
    posix = raw.replace("\\", "/")
    if posix.startswith("/"):
        return posix.rstrip("/")
    return raw.rstrip("/\\")


def _resolve_potential_local(pot_dir: Path) -> ResolvedPotential:
    resolved_dir = pot_dir.resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"POT_DIR does not exist: {resolved_dir}")

    tabgaps = sorted(resolved_dir.glob("*.tabgap"))
    eams = sorted(resolved_dir.glob("*.eam.fs"))
    if len(tabgaps) != 1 or len(eams) != 1:
        raise FileNotFoundError(
            f"{resolved_dir} must contain exactly one .tabgap and one .eam.fs "
            f"(found {len(tabgaps)} tabgap, {len(eams)} eam/fs)"
        )

    tabgap, eam_fs = tabgaps[0], eams[0]
    content_hash = hashlib.sha256(
        (_file_sha256(tabgap) + _file_sha256(eam_fs)).encode()
    ).hexdigest()

    return ResolvedPotential(
        pot_dir=resolved_dir,
        tabgap=tabgap,
        eam_fs=eam_fs,
        content_hash=content_hash,
        pot_dir_label=str(resolved_dir),
    )


def resolve_potential(ref: PotentialRef) -> ResolvedPotential:
    """
    Resolve potential files on this machine (strict — for ``run()`` on compute host).

    1. local ``POT_DIR`` with exactly one ``.tabgap`` and one ``.eam.fs``, or
    2. later: API download into ``potentials/<family>/<hash>/`` + lockfile.
    """
    return _resolve_potential_local(_pot_dir_from_ref(ref))


def resolve_potential_for_emit(ref: PotentialRef) -> ResolvedPotential:
    """
    Emit / pack generation.

    If ``POT_DIR`` is readable here, lock tabgap/eam paths and content hash.
    Otherwise record the directory path only (Streamlit Cloud / cross-OS paths);
    drivers glob ``*.tabgap`` / ``*.eam.fs`` when the job runs on the cluster.
    """
    pot_dir = _pot_dir_from_ref(ref)
    if pot_dir.is_dir():
        return _resolve_potential_local(pot_dir)

    label = _canonical_pot_dir_label(ref)
    path_key = label
    content_hash = "deferred:" + hashlib.sha256(path_key.encode()).hexdigest()[:24]
    return ResolvedPotential(
        pot_dir=pot_dir,
        tabgap=pot_dir / "*.tabgap",
        eam_fs=pot_dir / "*.eam.fs",
        content_hash=content_hash,
        pot_dir_label=label,
    )


def write_lockfile(resolved: ResolvedPotential, path: Path) -> None:
    """Persist resolved paths + hash next to a job pack."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(resolved.to_dict(relative_to=path.parent), indent=2) + "\n",
        encoding="utf-8",
    )
