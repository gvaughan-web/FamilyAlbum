"""Step 3: write the organised library from originals + approved recipes.

Safe to run as often as you like. It only ever writes inside the library
folder; change a decision in the review screen and export again.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from .arrange import destinations, look
from .faces import load_faces
from .imaging import apply_recipe, icc_profile, load_image, save_image
from .pages import extract_region
from .project import Project, final_year, item_stem, source_relpath


def _tag(path: Path, year: int | None, people: list[str], src: Path, caption: str = "") -> None:
    """Stamp the year and names into the copy so photo apps sort and search it."""
    cmd = ["exiftool", "-q", "-overwrite_original", "-m"]
    if year:
        cmd += [f"-DateTimeOriginal={year}:01:01 00:00:00", f"-XMP:DateCreated={year}"]
    for p in people:
        cmd += [f"-XMP:PersonInImage+={p}", f"-XMP:Subject+={p}"]
    if caption:
        cmd += [f"-XMP:Description={caption}", f"-EXIF:ImageDescription={caption}"]
    cmd += [f"-XMP:PreservedFileName={src.name}", str(path)]
    subprocess.run(cmd, check=False, capture_output=True)


LAYOUTS = ("source", "source_year", "date")


def export(proj: Project, fmt: str = "jpg", layout: str | None = None, quality: int = 95,
           progress=print, only: list[str] | None = None) -> dict:
    """Write or refresh the library. Only pictures that are new or that you changed are written again;
    when only the folder layout changed, the existing files are moved instead of made again.

    only: look at just these pictures (the ones you adjusted) and leave every other file alone, without
    even checking it; the manifest is still written in full."""
    layout = layout or (proj.get_meta("settings") or {}).get("layout") or "source"
    if layout not in LAYOUTS:
        raise SystemExit(f"Unknown library layout '{layout}'.")
    settings = proj.get_meta("settings") or {}
    if settings.get("format") != fmt:                 # remembered, so the Order page shows the right names
        proj.set_meta("settings", dict(settings, format=fmt))
    where = destinations(proj, fmt, layout)           # your folder names, your order, the running numbers
    exiftool = shutil.which("exiftool")
    people_by_item: dict[str, set] = {}
    for f in load_faces(proj):
        if f["person"]:
            people_by_item.setdefault(f["item"], set()).add(f["person"])
    proj.output.mkdir(parents=True, exist_ok=True)
    items = proj.items(("approved", "original"))
    rows, counts = [], {"written": 0, "unchanged": 0, "moved": 0, "failed": 0}
    last: dict = {"path": None, "img": None}

    def source_image(it: dict, src: Path):
        """The picture as scanned: the whole file, or its part of an album page (pages are read once)."""
        if last["path"] != src:
            last.update(path=src, img=load_image(src))
        return extract_region(last["img"], it["region"]) if it.get("region") else last["img"]

    for n, it in enumerate(items, 1):
        src = proj.source / source_relpath(it)
        keep_original = it["status"] == "original"
        copy_file = keep_original and not it.get("region")
        dest, order = where[it["id"]]
        year, year_src = final_year(it)
        people = sorted(people_by_item.get(it["id"], []))
        caption = it.get("caption") or ""
        content = hashlib.sha1(json.dumps([it["sig"], it["status"], it["recipe"], dest.suffix, fmt, quality, year,
                                           people, caption, it.get("region")], sort_keys=True).encode()).hexdigest()
        sig = hashlib.sha1((content + str(dest)).encode()).hexdigest()
        prev = it.get("exported") or {}
        if only is not None and it["id"] not in only:      # not one of the adjusted pictures: as it is
            if prev.get("path"):
                rows.append([order, it["relpath"], str(Path(prev["path"]).relative_to(proj.output)), it["status"],
                             year or "", year_src, "; ".join(people), caption, json.dumps(it["recipe"])])
            continue
        try:
            old = Path(prev["path"]) if prev.get("path") else None
            if only is not None and old and old.exists() and proj.output in old.parents:
                dest = old                                 # keep its place and name: renames wait for Approve
                sig = hashlib.sha1((content + str(dest)).encode()).hexdigest()
            if prev.get("sig") == sig and dest.exists() and not prev.get("stale"):
                counts["unchanged"] += 1
            elif prev.get("content") == content and old and old != dest and old.exists() \
                    and proj.output in old.parents and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)       # same picture, new place: just move it
                shutil.move(str(old), str(dest))
                it["exported"] = {"sig": sig, "content": content, "path": str(dest), "look": look(it)}
                proj.put(it)
                counts["moved"] += 1
            else:
                if old and old != dest and old.exists() and proj.output in old.parents:
                    old.unlink()
                dest.parent.mkdir(parents=True, exist_ok=True)
                if copy_file:
                    shutil.copy2(src, dest)
                else:
                    img = source_image(it, src)
                    save_image(img if keep_original else apply_recipe(img, it["recipe"]), dest,
                               quality=quality, icc=icc_profile(src))
                if exiftool:
                    _tag(dest, year, people, src, caption)
                it["exported"] = {"sig": sig, "content": content, "path": str(dest), "look": look(it)}
                proj.put(it)
                counts["written"] += 1
        except Exception as e:
            progress(f"  ! {it['relpath']}: {e}")
            counts["failed"] += 1
            continue
        rows.append([order, it["relpath"], str(dest.relative_to(proj.output)), it["status"],
                     year or "", year_src, "; ".join(people), caption, json.dumps(it["recipe"])])
        progress(f"exported {len(rows)}/{len(items)}" if only is None else f"updated {it['relpath']}")
    # remove library copies of pictures that are no longer approved
    for it in (proj.items(("pending", "excluded", "delete")) if only is None else []):
        prev = it.get("exported") or {}
        old = Path(prev["path"]) if prev.get("path") else None
        if old and old.exists() and proj.output in old.parents:
            old.unlink()
        if prev:
            it.pop("exported", None)
            proj.put(it)
    for d in (sorted((p for p in proj.output.rglob("*") if p.is_dir()), reverse=True) if only is None else []):
        if not any(d.iterdir()):
            d.rmdir()   # tidy folders left empty when a year changed
    with open(proj.output / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["order", "original", "library_file", "decision", "year", "year_from", "people", "caption", "recipe"])
        w.writerows(sorted(rows, key=lambda r: r[0]))
    counts["exiftool"] = bool(exiftool)
    return counts
