"""Step 1: look at every scan and propose a recipe. Nothing is applied yet."""
from __future__ import annotations

import datetime
import re

from .imaging import color_shift, apply_geometry, detect_crop, load_image, make_proxy, recipe_rotate
from .project import Project, blank_recipe, item_id

# Raise this when the proposals get better. Pictures not yet reviewed are then re-proposed
# on the next "analyse" (quickly, from their working copies); reviewed ones keep your decision.
ANALYSIS_VERSION = 2

_YEAR = re.compile(r"(?<!\d)(18[5-9]\d|19\d\d|20\d\d)(?!\d)")


def year_from_path(relpath: str) -> int | None:
    """Pick up a year written in a folder or file name, e.g. 'Slides/1974 Cornwall/'."""
    newest = datetime.date.today().year - 1   # ignore scan dates stamped by the scanner
    parts = relpath.replace("\\", "/").split("/")
    for part in list(reversed(parts[:-1])) + [parts[-1]]:
        years = [int(y) for y in _YEAR.findall(part) if int(y) < newest]
        if years:
            return years[0]
    return None


def propose(proxy_img, engine=None, known: tuple[int, list[str]] | None = None) -> tuple[dict, list[str]]:
    """known = (rotation, flags) from an earlier analysis: reuse them and skip the slow face check."""
    recipe = blank_recipe()
    angle, crop, flags = detect_crop(proxy_img)
    recipe["angle"], recipe["crop"] = angle, crop
    if known is not None:
        deg, old_flags = known
        flags += [f for f in old_flags if f in ("no_faces", "orientation_uncertain", "rotated")]
        for _ in range(deg // 90):
            recipe = recipe_rotate(recipe, clockwise=True)
    elif engine is not None:
        deg, sure, _ = engine.orientation(proxy_img)
        if sure == "none":
            flags.append("no_faces")
        elif sure == "unsure":
            flags.append("orientation_uncertain")
        for _ in range(deg // 90):
            recipe = recipe_rotate(recipe, clockwise=True)
        if deg:
            flags.append("rotated")
    else:
        flags.append("no_faces")
    if color_shift(apply_geometry(proxy_img, recipe)) > 0.45:
        flags.append("strong_color_fix")
    return recipe, flags


def analyze(proj: Project, use_faces: bool = True, force: bool = False, progress=print) -> dict:
    files = proj.source_files()
    engine = None
    if use_faces:
        from .faces import FaceEngine
        engine = FaceEngine(recognise=False)
    counts = {"new": 0, "skipped": 0, "failed": 0, "improved": 0}
    for n, path in enumerate(files, 1):
        rel = path.relative_to(proj.source).as_posix()
        iid = item_id(rel)
        st = path.stat()
        sig = [st.st_size, int(st.st_mtime)]
        old = proj.get(iid)
        if old and old.get("sig") == sig and not force:
            untouched = old["status"] == "pending" and old["recipe"] == old["proposed"]
            if old.get("av", 1) < ANALYSIS_VERSION and untouched and proj.proxy_path(iid).exists():
                try:
                    recipe, flags = propose(load_image(proj.proxy_path(iid)),
                                            known=(int(old["proposed"].get("rot", 0)), old.get("flags", [])))
                    old.update(proposed=recipe, recipe=recipe, flags=flags)
                    counts["improved"] += 1
                except Exception as e:
                    progress(f"! {rel}: {e}")
            else:
                counts["skipped"] += 1
            old["av"] = ANALYSIS_VERSION
            proj.put(old)
            progress(f"analysed {n}/{len(files)}")
            continue
        try:
            w, h, bits = make_proxy(path, proj.proxy_path(iid))
            recipe, flags = propose(load_image(proj.proxy_path(iid)), engine)
        except Exception as e:
            progress(f"  ! {rel}: {e}")
            counts["failed"] += 1
            continue
        item = {"id": iid, "relpath": rel, "status": "pending", "sig": sig,
                "w": w, "h": h, "bits": bits, "proposed": recipe, "recipe": recipe,
                "flags": flags, "year_hint": year_from_path(rel), "av": ANALYSIS_VERSION}
        if old and old["status"] != "pending" and not force:
            # the file changed on disk but you already reviewed it: keep your decision
            item.update(status=old["status"], recipe=old["recipe"], year_user=old.get("year_user"))
        proj.put(item)
        counts["new"] += 1
        progress(f"analysed {n}/{len(files)}")
    return counts
