"""Pictures you flagged for deletion.

Flagging is only a mark. Removing happens in two places:
  library   the exported copy is removed (by the app, or by the next export)
  scans     the scan itself is MOVED out of the scans folder into "deleted-scans" in the results
            folder, keeping its sub-folders, so a mistake can still be undone. Empty that folder
            yourself when you are sure. In Docker the scans are mounted read-only, so the move is
            done on the PC by "Family Album - remove flagged scans.bat" (or `farchive purge`).
A picture cut from an album page has no scan of its own: only its library copy goes, the page stays.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .analyze import parts_of
from .project import Project


def flagged(proj: Project) -> dict:
    """What a purge would touch: whole scans to move, and page pictures that only leave the library."""
    scans, parts = [], []
    for it in proj.items(("delete",)):
        (parts if it.get("kind") == "part" else scans).append(it["relpath"])
    return {"scans": sorted(scans), "parts": sorted(parts)}


def drop_library_copies(proj: Project) -> int:
    """Remove the exported copy of everything flagged. Returns how many files went."""
    n = 0
    for it in proj.items(("delete",)):
        prev = it.get("exported") or {}
        old = Path(prev["path"]) if prev.get("path") else None
        if old and old.exists() and proj.output in old.parents:
            old.unlink()
            n += 1
        if prev:
            it.pop("exported", None)
            proj.put(it)
    return n


def forget(proj: Project, relpaths: list[str]) -> int:
    """Drop the records of flagged scans whose file is really gone from the scans folder."""
    by_rel = {i["relpath"]: i for i in proj.items(("delete",))}
    n = 0
    for rel in relpaths:
        it = by_rel.get(rel)
        if not it or it.get("kind") == "part" or (proj.source / rel).exists():
            continue                                  # not flagged, or the scan is still there: keep the record
        for p in ([it] + parts_of(proj, rel)):
            prev = p.get("exported") or {}
            old = Path(prev["path"]) if prev.get("path") else None
            if old and old.exists() and proj.output in old.parents:
                old.unlink()
            for t in (proj.root / "thumbs").glob(f"{p['id']}_*.jpg"):
                t.unlink(missing_ok=True)
            proj.delete(p["id"])
        n += 1
    return n


def purge(proj: Project, progress=print) -> dict:
    """Move every flagged scan into <results>/deleted-scans and forget it. Needs write access to the scans."""
    drop_library_copies(proj)
    hold = proj.root / "deleted-scans"
    moved, failed = [], 0
    for rel in flagged(proj)["scans"]:
        src, dst = proj.source / rel, hold / rel
        try:
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            moved.append(rel)
        except OSError as e:
            progress(f"! {rel}: {e}")
            failed += 1
    return {"moved": forget(proj, moved), "failed": failed, "folder": str(hold)}
