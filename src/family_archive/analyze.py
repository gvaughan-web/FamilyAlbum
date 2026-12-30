"""Step 1: look at every scan and propose a recipe. Nothing is applied yet."""
from __future__ import annotations

import json

import datetime
import re

import cv2

from .imaging import (color_shift, apply_geometry, detect_crop, icc_profile, load_image, recipe_rotate,
                      write_proxy)
from .learning import apply_prefs, learn
from .pages import caption_year, extract_region, looks_patterned, split_page, split_plain, uncovered
from .project import Project, blank_recipe, item_id

# Raise this when the proposals get better. Pictures not yet reviewed are then re-proposed
# on the next "analyse" (quickly, from their working copies); reviewed ones keep your decision.
ANALYSIS_VERSION = 7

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


def propose(proxy_img, engine=None, known: tuple[int, list[str]] | None = None,
            prefs: dict | None = None) -> tuple[dict, list[str]]:
    """known = (rotation, flags) from an earlier analysis: reuse them and skip the slow face check.
    prefs = what was learned from your corrections (see learning.py)."""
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
    return apply_prefs(recipe, prefs), flags


def _face_boxes(engine):
    """Face finder for the page splitter: boxes in the coordinates of the image it is given."""
    if engine is None:
        return None

    def find(sm):
        scale = min(1.0, 1600 / max(sm.shape[:2]))
        small = cv2.resize(sm, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else sm
        return [[float(v) / scale for v in f.bbox] for f in engine.detect(small) if float(f.confidence) > 0.6]
    return find


def store_page(proj: Project, rel: str, iid: str, sig: list, img, parts: list[dict], engine,
               prof, dims: tuple[int, int, int], force: bool, prefs: dict | None = None,
               manual: bool = False) -> int:
    """Record an album page and one item per picture on it. Returns how many pictures were (re)proposed.

    manual: the split was drawn by hand; it replaces any earlier pictures and is never redone automatically.
    """
    w, h, bits = dims
    page = {"id": iid, "relpath": rel, "status": "excluded", "sig": sig, "w": w, "h": h, "bits": bits,
            "kind": "page", "parts": len(parts), "proposed": blank_recipe(), "recipe": blank_recipe(),
            "flags": ["album_page"], "year_hint": year_from_path(rel), "av": ANALYSIS_VERSION}
    if manual:
        page["manual_split"] = page["checked"] = True
    try:
        page["missed"] = uncovered(img, [p["region"] for p in parts])
    except Exception:
        page["missed"] = []
    proj.put(page)
    done = 0
    for n, part in enumerate(parts, 1):
        srel = f"{rel}#{n}"
        sid = item_id(srel)
        prev = proj.get(sid)
        same = part.get("same")
        if same:                                                  # this box did not move: keep everything about it
            write_proxy(extract_region(img, same["region"]), proj.proxy_path(sid), prof)
            if same["id"] != sid:
                same = {k: v for k, v in same.items() if k != "faces_sig"}    # faces are found again under its new number
                with proj.lock:
                    proj.db.execute("DELETE FROM faces WHERE item=?", (sid,))
            proj.put(dict(same, id=sid, relpath=srel))
            continue
        if prev and not force and (prev["status"] != "pending" or prev["recipe"] != prev["proposed"]
                                   or prev.get("caption_edited")):
            continue                                              # you already worked on this one: leave it
        patch = extract_region(img, part["region"])
        pw, ph, _ = write_proxy(patch, proj.proxy_path(sid), prof)
        recipe, flags = propose(load_image(proj.proxy_path(sid)), engine, prefs=prefs)
        year = caption_year(part.get("caption", ""))
        item = {"id": sid, "relpath": srel, "status": "pending", "sig": sig, "w": pw, "h": ph, "bits": bits,
                "kind": "part", "src": rel, "region": part["region"], "caption": part.get("caption", ""),
                "proposed": recipe, "recipe": recipe, "flags": flags,
                "year_hint": year or year_from_path(rel), "year_from": "caption" if year else None,
                "av": ANALYSIS_VERSION, "pv": (prefs or {}).get("rev")}
        item.update(part.get("keep") or {})
        proj.put(item)
        done += 1
    n = len(parts) + 1                                            # pictures from an earlier, different split
    while True:
        stale = proj.get(item_id(f"{rel}#{n}"))
        if not stale:
            break
        if force or (stale["status"] == "pending" and stale["recipe"] == stale["proposed"]):
            proj.delete(stale["id"])
        n += 1
    return done


def parts_of(proj: Project, rel: str) -> list[dict]:
    """The pictures cut from one album page, in order."""
    out, n = [], 1
    while True:
        p = proj.get(item_id(f"{rel}#{n}"))
        if not p:
            return out
        out.append(p)
        n += 1


def untouched(it: dict) -> bool:
    """Still exactly the automatic proposal: nothing you decided or adjusted would be lost by redoing it."""
    return it["status"] == "pending" and it["recipe"] == it["proposed"] and not it.get("caption_edited")


def reprocess(proj: Project, ids: list[str], use_faces: bool = True, progress=print, pages: bool = True) -> dict:
    """Run the automatic work again on the pictures you picked, whatever their state, and put them back
    in "to review". Whole scans are checked for separate pictures again (page split); single pictures and
    pictures cut from a page get a new rotation, crop and enhancement proposal."""
    engine = None
    if use_faces:
        from .faces import FaceEngine
        engine = FaceEngine(recognise=False)
    prefs = learn(proj)
    counts = {"pictures": 0, "pages": 0, "failed": 0}
    for n, iid in enumerate(ids, 1):
        it = proj.get(iid)                                  # read now: an earlier page in the list may have replaced it
        if not it:
            continue
        rel = it["relpath"]
        if it.get("kind") == "page" and not pages:
            continue
        try:
            if it.get("kind") != "part" and pages:
                path = proj.source / rel
                img = load_image(path)
                found = split_page(img, _face_boxes(engine)) if looks_patterned(img) else split_plain(img)
                if found:
                    store_page(proj, rel, iid, it.get("sig"), img, found, engine, icc_profile(path),
                               (it.get("w"), it.get("h"), it.get("bits")), force=True, prefs=prefs)
                    counts["pages"] += 1
                    progress(f"processed {n}/{len(ids)}")
                    continue
                del img
            if it.get("kind") == "page":                    # no separate pictures found: it is one picture again
                for p in parts_of(proj, rel):
                    proj.delete(p["id"])
                for k in ("kind", "parts", "manual_split", "checked", "missed"):
                    it.pop(k, None)
            recipe, flags = propose(load_image(proj.proxy_path(iid)), engine, prefs=prefs)
            it.update(proposed=recipe, recipe=json.loads(json.dumps(recipe)), flags=flags, status="pending",
                      av=ANALYSIS_VERSION, pv=prefs["rev"])
            proj.put(it)
            counts["pictures"] += 1
        except Exception as e:
            progress(f"! {rel}: {e}")
            counts["failed"] += 1
        progress(f"processed {n}/{len(ids)}")
    return counts


def analyze(proj: Project, use_faces: bool = True, force: bool = False, progress=print,
            pages: str = "auto", recheck: bool = False) -> dict:
    """pages: "auto" splits scans of patterned album pages into their pictures, "always" also tries
    plain album paper, "never" treats every scan as one picture.
    recheck: propose again for every picture you have not approved or adjusted, even if nothing changed."""
    files = proj.source_files()
    engine = None
    if use_faces:
        from .faces import FaceEngine
        engine = FaceEngine(recognise=False)
    counts = {"new": 0, "skipped": 0, "failed": 0, "improved": 0, "pages": 0}
    prefs = learn(proj)                 # what your corrections so far say about your preferences

    def try_split(path, img=None):
        """Returns (full image, pictures found) when this scan is an album page, else (img, None)."""
        if pages == "never":
            return img, None
        img = load_image(path) if img is None else img
        if pages == "always" or looks_patterned(img):
            return img, split_page(img, _face_boxes(engine))
        return img, split_plain(img)                 # several prints on plain paper, such as a black album page

    for n, path in enumerate(files, 1):
        rel = path.relative_to(proj.source).as_posix()
        iid = item_id(rel)
        st = path.stat()
        sig = [st.st_size, int(st.st_mtime)]
        old = proj.get(iid)
        if old and old.get("sig") == sig and not force:
            is_page = old.get("kind") == "page"
            fresh = untouched(old) and not is_page
            stale_prefs = fresh and old.get("pv") != prefs["rev"] and (
                prefs.get("enhance") or prefs.get("crop_inset") or old.get("pv"))
            stale = old.get("av", 1) < ANALYSIS_VERSION or recheck
            if old.get("manual_split") or old.get("checked"):
                counts["skipped"] += 1                              # you split or checked this page yourself: leave it
            elif is_page and stale and not all(untouched(p) for p in parts_of(proj, rel)):
                counts["skipped"] += 1                              # you have worked on its pictures: leave the split
            elif not stale and stale_prefs and proj.proxy_path(iid).exists():
                recipe, flags = propose(load_image(proj.proxy_path(iid)), prefs=prefs,
                                        known=(int(old["proposed"].get("rot", 0)), old.get("flags", [])))
                old.update(proposed=recipe, recipe=recipe, flags=flags, pv=prefs["rev"])
                counts["improved"] += 1
            elif stale and (fresh or is_page) and proj.proxy_path(iid).exists():
                try:
                    proxy_img = load_image(proj.proxy_path(iid))
                    img, parts = try_split(path)
                    if parts:
                        counts["improved"] += store_page(proj, rel, iid, sig, img, parts, engine, icc_profile(path),
                                                         (old.get("w"), old.get("h"), old.get("bits")), force, prefs)
                        counts["pages"] += 1
                        progress(f"analysed {n}/{len(files)}")
                        continue
                    if not is_page:
                        recipe, flags = propose(proxy_img, prefs=prefs,
                                                known=(int(old["proposed"].get("rot", 0)), old.get("flags", [])))
                        old.update(proposed=recipe, recipe=recipe, flags=flags, pv=prefs["rev"])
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
            img = load_image(path)
            prof = icc_profile(path)
            w, h, bits = write_proxy(img, proj.proxy_path(iid), prof)
            proxy_img = load_image(proj.proxy_path(iid))
            reviewed = bool(old) and old["status"] in ("approved", "original") and not force
            parts = None if reviewed else try_split(path, img)[1]
            if parts:
                counts["new"] += store_page(proj, rel, iid, sig, img, parts, engine, prof, (w, h, bits), force, prefs)
                counts["pages"] += 1
                progress(f"analysed {n}/{len(files)}")
                continue
            del img
            recipe, flags = propose(proxy_img, engine, prefs=prefs)
        except Exception as e:
            progress(f"! {rel}: {e}")
            counts["failed"] += 1
            continue
        item = {"id": iid, "relpath": rel, "status": "pending", "sig": sig,
                "w": w, "h": h, "bits": bits, "proposed": recipe, "recipe": recipe,
                "flags": flags, "year_hint": year_from_path(rel), "av": ANALYSIS_VERSION, "pv": prefs["rev"]}
        if old and old["status"] != "pending" and not force:
            # the file changed on disk but you already reviewed it: keep your decision
            item.update(status=old["status"], recipe=old["recipe"], year_user=old.get("year_user"))
        proj.put(item)
        counts["new"] += 1
        progress(f"analysed {n}/{len(files)}")
    return counts
