"""Your own order for the library: folders in the order you want, pictures in the order you want inside
each, folder names of your choosing, and (once you approve) a running five-digit number in front of every
file name so that any program importing the library "by name" gets the pictures in that order.

The arrangement is kept with the project (meta "arrange") and applied by the export, which renames and
moves the existing library files rather than making them again:

    {"numbered": bool, "folders": [{"key": "1975 Wedding", "name": "01 The wedding", "ids": [item ids]}]}

"key" is the folder the export would use on its own (which depends on the chosen layout). Pictures that
are not in "ids" yet (approved later) follow at the end of their folder; folders not listed follow at the end.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from .project import Project, final_year, item_stem, source_relpath

EXT = {"jpg": ".jpg", "tiff": ".tif", "png": ".png"}
_BAD = re.compile(r'[<>:"|?*\x00-\x1f]')


def base_dest(item: dict, ext: str, layout: str) -> PurePosixPath:
    """Where the export puts a picture when left to itself, relative to the library folder."""
    rel = PurePosixPath(source_relpath(item))
    stem = item_stem(item)
    year, _ = final_year(item)
    if layout == "date" and year:
        return PurePosixPath(f"{year // 10 * 10}s") / str(year) / f"{year}_{stem}{ext}"
    if layout == "date":
        return PurePosixPath("undated") / rel.parent / f"{stem}{ext}"
    if layout == "source_year":                      # your scan folders, with a year folder inside each
        return rel.parent / (str(year) if year else "undated") / f"{stem}{ext}"
    return rel.parent / f"{stem}{ext}"               # "source": the same folders as the scans


def clean_folder(name: str, fallback: str) -> str:
    """A folder name (sub-folders with /) that is safe on Windows, macOS and Linux."""
    parts = []
    for part in str(name or "").replace("\\", "/").split("/"):
        part = _BAD.sub("", part).strip().rstrip(". ")
        if part and part not in (".", ".."):
            parts.append(part[:100])
    return "/".join(parts) or fallback


def _settings(proj: Project, fmt: str | None, layout: str | None) -> tuple[str, str]:
    s = proj.get_meta("settings") or {}
    return fmt or s.get("format") or "jpg", layout or s.get("layout") or "source"


def arranged(proj: Project, fmt: str | None = None, layout: str | None = None) -> dict:
    """The library as it will be written: folders in order, each with its pictures in order.

    Returns {"numbered", "folders": [{"key", "name", "items": [{"item", "file", "number"}]}]}; "file" is
    the final file name (with its number when numbering is on), "number" counts from 1 through the library.
    """
    fmt, layout = _settings(proj, fmt, layout)
    arr = proj.get_meta("arrange") or {}
    groups: dict[str, list[tuple[dict, PurePosixPath]]] = {}
    for it in proj.items(("approved", "original")):
        copy_file = it["status"] == "original" and not it.get("region")
        ext = Path(source_relpath(it)).suffix.lower() if copy_file else EXT[fmt]
        d = base_dest(it, ext, layout)
        groups.setdefault(d.parent.as_posix(), []).append((it, d))
    saved = [f for f in arr.get("folders", []) if f.get("key") in groups]
    listed = {f["key"] for f in saved}
    order = saved + [{"key": k} for k in sorted(groups, key=str.lower) if k not in listed]
    numbered = bool(arr.get("numbered"))
    folders, n, used = [], 0, set()
    for f in order:
        members = groups[f["key"]]
        pos = {iid: k for k, iid in enumerate(f.get("ids") or [])}
        members.sort(key=lambda m: (0, pos[m[0]["id"]]) if m[0]["id"] in pos
                     else (1, final_year(m[0])[0] or 9999, m[1].name.lower()))
        default = f["key"] if f["key"] != "." else ""
        name = clean_folder(f.get("name"), default) if f.get("name") else default
        rows = []
        for it, d in members:
            n += 1
            file = f"{n:05d}_{d.name}" if numbered else d.name
            while (name.lower(), file.lower()) in used:        # two scans with the same name end up together
                file = f"{Path(file).stem}_{it['id'][:4]}{Path(file).suffix}"
            used.add((name.lower(), file.lower()))
            rows.append({"item": it, "file": file, "number": n})
        folders.append({"key": f["key"], "name": name, "items": rows})
    return {"numbered": numbered, "folders": folders}


def destinations(proj: Project, fmt: str | None = None, layout: str | None = None) -> dict[str, tuple[Path, int]]:
    """item id -> (full path of its library file, its running number)."""
    out = {}
    for f in arranged(proj, fmt, layout)["folders"]:
        for r in f["items"]:
            out[r["item"]["id"]] = (proj.output / f["name"] / r["file"] if f["name"] else proj.output / r["file"],
                                    r["number"])
    return out


def save(proj: Project, folders: list[dict], numbered: bool | None = None) -> None:
    arr = proj.get_meta("arrange") or {}
    arr["folders"] = [{"key": str(f["key"]), "name": clean_folder(f.get("name"), ""), "ids": [str(i) for i in f.get("ids") or []]}
                      for f in folders if f.get("key") is not None]
    if numbered is not None:
        arr["numbered"] = bool(numbered)
    proj.set_meta("arrange", arr)


def look(item: dict) -> str:
    """Changes when you adjust a picture (crop, rotation, enhancement, caption), so a stale library copy shows."""
    return hashlib.sha1(json.dumps([item["recipe"], item["status"], item.get("caption") or ""],
                                   sort_keys=True).encode()).hexdigest()[:16]


def stale_ids(proj: Project) -> list[str]:
    """Approved pictures that have a library copy which no longer shows your latest adjustments."""
    out = []
    for it in proj.items(("approved", "original")):
        done = it.get("exported") or {}
        if done.get("path") and (done.get("stale") or done.get("look", look(it)) != look(it)):
            out.append(it["id"])
    return out


def pending_changes(proj: Project) -> int:
    """How many library files are not yet as the arrangement says: to rename, move, write, or make again
    because you adjusted the picture since the library was last built."""
    n = 0
    for f in arranged(proj)["folders"]:
        for r in f["items"]:
            want = proj.output / f["name"] / r["file"] if f["name"] else proj.output / r["file"]
            done = r["item"].get("exported") or {}
            if done.get("path") != str(want) or done.get("stale") or done.get("look", look(r["item"])) != look(r["item"]):
                n += 1
    return n
