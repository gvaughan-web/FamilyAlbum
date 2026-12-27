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

from .faces import load_faces
from .imaging import apply_recipe, icc_profile, load_image, save_image
from .pages import extract_region
from .project import Project, final_year, item_stem, source_relpath


def _dest(proj: Project, item: dict, ext: str, layout: str) -> Path:
    rel = PurePosixPath(source_relpath(item))
    stem = item_stem(item)
    year, _ = final_year(item)
    if layout == "date" and year:
        return proj.output / f"{year // 10 * 10}s" / str(year) / f"{year}_{stem}{ext}"
    if layout == "date":
        return proj.output / "undated" / rel.parent / f"{stem}{ext}"
    return proj.output / rel.parent / f"{stem}{ext}"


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


def export(proj: Project, fmt: str = "jpg", layout: str = "date", quality: int = 95,
           progress=print) -> dict:
    ext = {"jpg": ".jpg", "tiff": ".tif", "png": ".png"}[fmt]
    exiftool = shutil.which("exiftool")
    people_by_item: dict[str, set] = {}
    for f in load_faces(proj):
        if f["person"]:
            people_by_item.setdefault(f["item"], set()).add(f["person"])
    proj.output.mkdir(parents=True, exist_ok=True)
    items = proj.items(("approved", "original"))
    rows, counts, used = [], {"written": 0, "unchanged": 0, "failed": 0}, set()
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
        dest = _dest(proj, it, src.suffix.lower() if copy_file else ext, layout)
        while dest in used:  # two scans with the same name in different folders
            dest = dest.with_name(dest.stem + "_" + it["id"][:4] + dest.suffix)
        used.add(dest)
        year, year_src = final_year(it)
        people = sorted(people_by_item.get(it["id"], []))
        caption = it.get("caption") or ""
        sig = hashlib.sha1(json.dumps([it["sig"], it["status"], it["recipe"], str(dest), fmt, quality, year,
                                       people, caption, it.get("region")], sort_keys=True).encode()).hexdigest()
        prev = it.get("exported") or {}
        try:
            if prev.get("sig") == sig and dest.exists():
                counts["unchanged"] += 1
            else:
                old = Path(prev["path"]) if prev.get("path") else None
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
                it["exported"] = {"sig": sig, "path": str(dest)}
                proj.put(it)
                counts["written"] += 1
        except Exception as e:
            progress(f"  ! {it['relpath']}: {e}")
            counts["failed"] += 1
            continue
        rows.append([it["relpath"], str(dest.relative_to(proj.output)), it["status"],
                     year or "", year_src, "; ".join(people), caption, json.dumps(it["recipe"])])
        progress(f"exported {n}/{len(items)}")
    # remove library copies of pictures that are no longer approved
    for it in proj.items(("pending", "excluded")):
        prev = it.get("exported") or {}
        old = Path(prev["path"]) if prev.get("path") else None
        if old and old.exists() and proj.output in old.parents:
            old.unlink()
        if prev:
            it.pop("exported", None)
            proj.put(it)
    for d in sorted((p for p in proj.output.rglob("*") if p.is_dir()), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()   # tidy folders left empty when a year changed
    with open(proj.output / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["original", "library_file", "decision", "year", "year_from", "people", "caption", "recipe"])
        w.writerows(rows)
    counts["exiftool"] = bool(exiftool)
    return counts
