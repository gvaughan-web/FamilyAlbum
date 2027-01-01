"""Step 2: the review screen. Runs only on your own machine (127.0.0.1)."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
from flask import Flask, abort, jsonify, request, send_file, send_from_directory, Response

from .dates import estimate_years
from .analyze import ANALYSIS_VERSION, _face_boxes, parts_of, propose, store_page, untouched
from . import arrange
from .dupes import duplicates_view
from .export import LAYOUTS
from .video import video_options
from .trash import drop_library_copies, flagged, forget
from .faces import SPLIT, clusters_view, merge_clusters
from .imaging import icc_profile
from .jobs import Jobs, log
from .learning import correction_report, describe, learn
from .pages import caption_year, split_page
from .imaging import apply_geometry, apply_recipe, load_image, recipe_flip, recipe_rotate, resize_max
from . import __version__
from .project import ATTENTION, STATUSES, Project, final_year, item_id

STATIC = Path(__file__).parent / "static"


def _encode(img, size: int) -> bytes:
    return cv2.imencode(".jpg", resize_max(img, size), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def _respond(data: bytes, versioned: bool) -> Response:
    """A URL that carries the picture's current revision never changes, so the browser may keep it."""
    resp = Response(data, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "private, max-age=31536000, immutable" if versioned else "no-store"
    return resp


def _rev(it: dict) -> str:
    """Changes whenever the result picture would change."""
    return hashlib.sha1(json.dumps([it["status"] == "original", it["recipe"], it.get("sig")],
                                   sort_keys=True).encode()).hexdigest()[:10]


def _public(it: dict) -> dict:
    year, src = final_year(it)
    return {"id": it["id"], "relpath": it["relpath"], "status": it["status"], "rev": _rev(it),
            "folder": str(PurePosixPath(it["relpath"]).parent),
            "flags": it.get("flags", []), "recipe": it["recipe"],
            "attention": bool(ATTENTION & set(it.get("flags", []))),
            "edited": it["recipe"] != it["proposed"],
            "year": year, "year_from": src, "year_user": it.get("year_user"),
            "caption": it.get("caption") or "", "kind": it.get("kind") or "", "parts": it.get("parts"),
            "note": it.get("note") or "", "src": it.get("src") or "", "manual_split": bool(it.get("manual_split")),
            "w": it.get("w"), "h": it.get("h"), "bits": it.get("bits")}


def create_app(proj: Project) -> Flask:
    app = Flask(__name__, static_folder=None)
    jobs = Jobs(proj)
    found = {"t": 0.0, "n": 0}

    def scans_found() -> int:
        """How many image files are in the scans folder (counted at most every 20 seconds)."""
        if time.time() - found["t"] > 20:
            found["n"], found["t"] = len(proj.source_files()), time.time()
        return found["n"]

    @app.get("/api/status")
    def status():
        items = proj.items()
        count = Counter(i["status"] for i in items)
        with proj.lock:
            faces, named = proj.db.execute(
                "SELECT COUNT(*), COUNT(person) FROM faces").fetchone()
        exported = sum(1 for i in items if i.get("exported"))
        videos = sorted(p.name for p in proj.output.glob("*.mp4") if not p.name.endswith(".part.mp4")) if proj.output.exists() else []
        music_dir = proj.root / "music"
        music = sorted(p.name for p in music_dir.iterdir()
                       if p.suffix.lower() in (".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg")) \
            if music_dir.is_dir() else []
        return jsonify({
            "version": __version__, "scans_found": scans_found(), "analysed": len(items),
            "pending": count["pending"], "approved": count["approved"], "original": count["original"],
            "excluded": count["excluded"],
            "attention": sum(1 for i in items if i["status"] == "pending" and ATTENTION & set(i.get("flags", []))),
            "recheck": sum(1 for i in items if i.get("av", 1) < ANALYSIS_VERSION and i["status"] == "pending"
                           and i["recipe"] == i["proposed"]),
            "learned": describe(proj.get_meta("prefs")), "settings": proj.get_meta("settings") or {},
            "video": video_options(proj),
            "redo": sum(1 for i in items if i.get("kind") != "page" and untouched(i)),
            "pages": sum(1 for i in items if i.get("kind") == "page"),
            "pages_look": sum(1 for i in items if i.get("kind") == "page" and i.get("missed") and not i.get("checked")),
            "pages_open": sum(1 for i in items if i.get("kind") == "page" and (
                not i.get("checked") or any(p["status"] == "pending" for p in parts_of(proj, i["relpath"])))),
            "delete": count["delete"], "qc": proj.get_meta("qc"),
            "dupes": len(duplicates_view(proj)), "dupes_searched": proj.get_meta("dupes") is not None,
            "faces": faces, "faces_named": named, "people": sorted(proj.people()),
            "exported": exported, "videos": videos, "music": music,
            "tools": {"ffmpeg": bool(shutil.which("ffmpeg")), "exiftool": bool(shutil.which("exiftool"))},
            "job": jobs.snapshot()})

    @app.get("/api/job")
    def job():
        return jsonify(jobs.snapshot())

    @app.post("/api/job")
    def start_job():
        body = request.get_json(force=True) or {}
        try:
            found["t"] = 0.0
            return jsonify(jobs.start(body.get("kind", ""), body))
        except (RuntimeError, ValueError) as e:
            return jsonify({"error": str(e)}), 409

    @app.post("/api/job/stop")
    def stop_job():
        jobs.stop()
        return jsonify(jobs.snapshot())

    @app.get("/library/<path:rel>")
    def library(rel):
        return send_from_directory(proj.output, rel, conditional=True)

    engine_box: dict = {}

    def face_engine():
        """Face detector for single-picture re-runs, loaded the first time it is needed."""
        if "e" not in engine_box:
            try:
                from .faces import FaceEngine
                engine_box["e"] = FaceEngine(recognise=False)
            except BaseException as e:                      # no models / no network: carry on without
                log("app", f"Face check unavailable: {e}")
                engine_box["e"] = None
        return engine_box["e"]

    def part_items(rel: str) -> list[dict]:
        return parts_of(proj, rel)

    def frac_box(p: dict, w: int, h: int) -> list[float]:
        cx, cy, rw, rh, _ = p["region"]
        return [max(0, (cx - rw / 2) / w), max(0, (cy - rh / 2) / h), min(1, (cx + rw / 2) / w), min(1, (cy + rh / 2) / h)]

    @app.get("/api/pages")
    def pages_list():
        """Every album page with where its pictures were cut, and anything that looks like a missed picture."""
        out = []
        for it in proj.items():
            if it.get("kind") != "page":
                continue
            w, h = it.get("w") or 1, it.get("h") or 1
            ps = part_items(it["relpath"])
            out.append({"id": it["id"], "relpath": it["relpath"], "rev": _rev(it), "w": w, "h": h,
                        "manual": bool(it.get("manual_split")), "checked": bool(it.get("checked")),
                        "missed": it.get("missed") or [],
                        "parts": [{"id": p["id"], "rev": _rev(p), "box": frac_box(p, w, h), "status": p["status"],
                                   "caption": p.get("caption") or ""} for p in ps]})
        out.sort(key=lambda p: p["relpath"])
        return jsonify(out)

    @app.post("/api/page/<iid>/checked")
    def page_checked(iid):
        it = item_or_404(iid)
        it["checked"] = bool((request.get_json(force=True) or {}).get("checked", True))
        proj.put(it)
        return jsonify({"checked": it["checked"]})

    @app.post("/api/page/<iid>/approve")
    def page_approve(iid):
        """The page is right as it is: approve every picture on it that is still waiting, and mark it checked."""
        it = item_or_404(iid)
        n = 0
        for p in part_items(it["relpath"]):
            if p["status"] == "pending":
                p["status"] = "approved"
                proj.put(p)
                n += 1
        it["checked"] = True
        proj.put(it)
        return jsonify({"approved": n})

    @app.post("/api/items/status")
    def many_status():
        """One decision for many pictures at once (quick approval, mass select)."""
        body = request.get_json(force=True) or {}
        status = body.get("status")
        if status not in STATUSES:
            return jsonify({"error": "Unknown decision."}), 400
        out = []
        for iid in body.get("ids") or []:
            it = proj.get(str(iid))
            if not it or it.get("kind") == "page":          # a page is not a picture: its pictures carry the decisions
                continue
            it["status"] = status
            proj.put(it)
            out.append(_public(it))
        if out:
            log("review", f"{len(out)} pictures set to {status}")
        return jsonify({"items": out})

    def arrange_view():
        a = arrange.arranged(proj)
        return {"numbered": a["numbered"], "todo": arrange.pending_changes(proj),
                "layout": (proj.get_meta("settings") or {}).get("layout") or "source",
                "folders": [{"key": f["key"], "name": f["name"],
                             "items": [{"id": r["item"]["id"], "rev": _rev(r["item"]), "file": r["file"],
                                        "number": r["number"], "year": final_year(r["item"])[0],
                                        "caption": r["item"].get("caption") or ""} for r in f["items"]]}
                            for f in a["folders"]]}

    @app.get("/api/arrange")
    def arrange_get():
        """The library in your order: folders, and the pictures in each, numbered from 1."""
        return jsonify(arrange_view())

    @app.post("/api/arrange")
    def arrange_set():
        """Save the order and folder names. Files change only when the library is built again."""
        body = request.get_json(force=True) or {}
        try:
            if isinstance(body.get("folders"), list):
                arrange.save(proj, body["folders"], body.get("numbered"))
            elif "numbered" in body:
                arrange.save(proj, (proj.get_meta("arrange") or {}).get("folders", []), body["numbered"])
            kept = proj.get_meta("arrange") or {}
        except Exception as e:                           # say so: the page must not go on as if it were saved
            log("review", f"! could not save the order: {e}")
            return jsonify({"error": f"The order could not be saved: {e}"}), 500
        # a short answer, so saving stays quick however big the library is; the page checks the count
        return jsonify({"ok": True, "pictures": sum(len(f.get("ids") or []) for f in kept.get("folders", [])),
                        "folders": len(kept.get("folders", [])), "numbered": bool(kept.get("numbered"))})

    @app.post("/api/export/changed")
    def export_changed():
        """Make again only the library copies of pictures you adjusted since the library was built."""
        ids = arrange.stale_ids(proj)
        if not ids:
            return jsonify({"changed": 0})
        if jobs.running():
            return jsonify({"changed": len(ids), "busy": True})
        jobs.start("export", {"ids": ids})
        return jsonify({"changed": len(ids), "started": True})

    @app.get("/api/trash")
    def trash_list():
        """What is flagged for deletion. Read by the PC-side helper that moves the scans away."""
        return jsonify(flagged(proj))

    @app.post("/api/trash/library")
    def trash_library():
        return jsonify({"removed": drop_library_copies(proj)})

    @app.post("/api/trash/removed")
    def trash_removed():
        """The helper has moved these scans out of the scans folder: forget them (only if really gone)."""
        files = [str(f) for f in (request.get_json(force=True) or {}).get("files") or []]
        n = forget(proj, files)
        log("review", f"{n} flagged scans removed from the project")
        return jsonify({"forgotten": n})

    @app.get("/api/duplicates")
    def duplicates():
        return jsonify({"searched": proj.get_meta("dupes") is not None,
                        "groups": [[_public(i) for i in g] for g in duplicates_view(proj)]})

    @app.post("/api/duplicates/ignore")
    def duplicates_ignore():
        """These pictures are not duplicates of each other: do not show the group again."""
        ids = sorted(str(i) for i in (request.get_json(force=True) or {}).get("ids") or [])
        ignored = proj.get_meta("dupes_ignored") or []
        if len(ids) > 1 and ids not in ignored:
            ignored.append(ids)
            proj.set_meta("dupes_ignored", ignored)
        return jsonify({"ok": True})

    @app.get("/api/settings")
    def get_settings():
        return jsonify(proj.get_meta("settings") or {})

    @app.post("/api/settings")
    def set_settings():
        s = proj.get_meta("settings") or {}
        body = request.get_json(force=True) or {}
        if "recheck_on_start" in body:
            s["recheck_on_start"] = bool(body["recheck_on_start"])
        if body.get("layout") in LAYOUTS:
            s["layout"] = body["layout"]
        if isinstance(body.get("video"), dict):
            s["video"] = video_options(proj, body["video"])
        proj.set_meta("settings", s)
        return jsonify(s)

    def item_or_404(iid: str) -> dict:
        it = proj.get(iid)
        if not it:
            abort(404)
        return it

    @app.get("/")
    def index():
        return send_file(STATIC / "index.html")

    @app.get("/api/items")
    def items():
        return jsonify([_public(i) for i in proj.items()])

    @app.post("/api/item/<iid>")
    def update(iid):
        it = item_or_404(iid)
        body = request.get_json(force=True) or {}
        op = body.get("op")
        was = arrange.look(it)
        if op == "rot_cw":
            it["recipe"] = recipe_rotate(it["recipe"], True)
        elif op == "rot_ccw":
            it["recipe"] = recipe_rotate(it["recipe"], False)
        elif op == "flip":
            it["recipe"] = recipe_flip(it["recipe"])
        elif op == "reset":
            it["recipe"] = json.loads(json.dumps(it["proposed"]))
        elif op == "reanalyse":
            # run the automatic crop, rotation check and enhancement on this one picture again
            recipe, flags = propose(load_image(proj.proxy_path(iid)), face_engine(), prefs=proj.get_meta("prefs"))
            keep = [f for f in it.get("flags", []) if f == "album_page"]
            it.update(proposed=recipe, recipe=json.loads(json.dumps(recipe)), flags=keep + flags, av=ANALYSIS_VERSION)
            if it.get("kind") != "page":
                it["status"] = "pending"
            log("review", f"re-ran automatic processing on {it['relpath']}")
        if "note" in body:
            it["note"] = " ".join(str(body["note"]).split())[:500]
        if "recipe" in body:
            r, new = it["recipe"], body["recipe"]
            if "angle" in new:
                r["angle"] = max(-15.0, min(15.0, float(new["angle"])))
            if "crop" in new:
                c = [max(0.0, min(1.0, float(v))) for v in new["crop"]]
                r["crop"] = [min(c[0], c[2]), min(c[1], c[3]), max(c[0], c[2]), max(c[1], c[3])]
            if "enhance" in new:
                e = dict(r.get("enhance") or {})
                e.update({k: new["enhance"][k] for k in ("strength", "color", "contrast")
                          if k in new["enhance"]})
                e["strength"] = max(0.0, min(1.0, float(e.get("strength", 0))))
                r["enhance"] = e
        if body.get("status") in STATUSES:
            it["status"] = body["status"]
        if "caption" in body:
            it["caption"] = " ".join(str(body["caption"]).split())[:300]
            it["caption_edited"] = True
            year = caption_year(it["caption"])
            if year and (it.get("year_from") == "caption" or not it.get("year_hint")):
                it["year_hint"], it["year_from"] = year, "caption"
        if "year_user" in body:
            y = body["year_user"]
            it["year_user"] = int(y) if y and 1820 <= int(y) <= 2100 else None
        if it.get("exported") and (arrange.look(it) != was or "year_user" in body):
            it["exported"]["stale"] = True               # its library copy no longer shows what you see here
        proj.put(it)
        return jsonify(_public(it))

    @app.get("/api/item/<iid>/parts")
    def parts(iid):
        """Where this scan's pictures sit on it, as fractions of the scan (for the split editor)."""
        it = item_or_404(iid)
        w, h = it.get("w") or 1, it.get("h") or 1
        return jsonify([frac_box(p, w, h) for p in part_items(it["relpath"])])

    @app.post("/api/item/<iid>/split")
    def split_scan(iid):
        """Split a scan into pictures: by hand (boxes drawn in the review screen) or automatically again."""
        it = item_or_404(iid)
        if it.get("kind") == "part":
            return jsonify({"error": "This is already one picture from a page. Open its page to change the split."}), 400
        if jobs.running():
            return jsonify({"error": "Wait for the running task to finish, then try again."}), 409
        body = request.get_json(force=True) or {}
        path = proj.source / it["relpath"]
        try:
            img = load_image(path)
        except Exception as e:
            return jsonify({"error": f"Could not read the scan: {e}"}), 400
        H, W = img.shape[:2]
        old = part_items(it["relpath"])
        if body.get("auto"):
            found = split_page(img, _face_boxes(face_engine()))
            if not found:
                return jsonify({"error": "No separate pictures found automatically. Draw the boxes by hand."}), 400
            new, manual = found, False
        else:
            new = []
            for b in body.get("boxes", []):
                x0, y0, x1, y1 = [max(0.0, min(1.0, float(v))) for v in b]
                x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
                if (x1 - x0) * W < 40 or (y1 - y0) * H < 40:
                    continue
                part = {"region": [round((x0 + x1) / 2 * W, 1), round((y0 + y1) / 2 * H, 1),
                                   round((x1 - x0) * W, 1), round((y1 - y0) * H, 1), 0.0], "caption": ""}
                best, best_iou = None, 0.5              # the same picture as before keeps its caption, year and note
                for p in old:
                    cx, cy, rw, rh, _ = p["region"]
                    ix = max(0, min(x1 * W, cx + rw / 2) - max(x0 * W, cx - rw / 2))
                    iy = max(0, min(y1 * H, cy + rh / 2) - max(y0 * H, cy - rh / 2))
                    iou = ix * iy / ((x1 - x0) * W * (y1 - y0) * H + rw * rh - ix * iy + 1)
                    if iou > best_iou:
                        best, best_iou = p, iou
                if best:
                    ox0, oy0, ox1, oy1 = frac_box(best, W, H)
                    if max(abs(ox0 - x0), abs(oy0 - y0), abs(ox1 - x1), abs(oy1 - y1)) < 0.004 and not best.get("_used"):
                        best["_used"] = True                 # not moved: your review of it stays exactly as it is
                        part = {"region": best["region"], "caption": best.get("caption") or "",
                                "same": {k: v for k, v in best.items() if k != "_used"}}
                        new.append(part)
                        continue
                    part["caption"] = best.get("caption") or ""
                    part["keep"] = {k: best[k] for k in ("year_user", "note", "caption_edited") if best.get(k)}
                new.append(part)
            new.sort(key=lambda p: (round(p["region"][1] / (0.12 * H)), p["region"][0]))
            manual = True
        if not new:                                     # no boxes: it is one picture after all
            for p in old:
                proj.delete(p["id"])
            for k in ("kind", "parts", "manual_split"):
                it.pop(k, None)
            it["flags"] = [f for f in it.get("flags", []) if f != "album_page"]
            it["status"] = "pending"
            proj.put(it)
            log("review", f"{it['relpath']} is one picture again")
            return jsonify({"pictures": 0})
        n = store_page(proj, it["relpath"], iid, it.get("sig"), img, new, face_engine(), icc_profile(path),
                       (W, H, it.get("bits")), force=True, prefs=proj.get_meta("prefs"), manual=manual)
        log("review", f"{it['relpath']} split {'by hand' if manual else 'automatically'} into {n} pictures")
        return jsonify({"pictures": n})

    @app.post("/api/learn")
    def relearn():
        return jsonify({"text": describe(learn(proj))})

    @app.post("/api/feedback")
    def feedback():
        out, n = correction_report(proj)
        log("app", f"correction report with {n} cases saved to {out}")
        return jsonify({"cases": n, "file": out.name, "folder": "feedback", "link": f"/feedback/{out.name}"})

    @app.get("/feedback/<name>")
    def feedback_file(name):
        return send_from_directory(proj.root / "feedback", name, as_attachment=True)

    @app.post("/api/bulk")
    def bulk():
        folder = (request.get_json(silent=True) or {}).get("folder")
        n = 0
        for it in proj.items(("pending",)):
            if folder and str(PurePosixPath(it["relpath"]).parent) != folder:
                continue
            if not (ATTENTION & set(it.get("flags", []))):
                it["status"] = "approved"
                proj.put(it)
                n += 1
        return jsonify({"approved": n})

    thumbs = proj.root / "thumbs"
    thumbs.mkdir(exist_ok=True)

    @app.get("/img/<iid>/<kind>")
    def img(iid, kind):
        it = item_or_404(iid)
        size = max(64, min(int(request.args.get("s", 1100)), 1600))
        rev = _rev(it)
        versioned = request.args.get("v") == rev
        if kind == "after" and size <= 720:
            # grid thumbnails: rendered once, kept on disk until the recipe changes
            cached = thumbs / f"{iid}_{rev}_{size}.jpg"
            if cached.exists():
                return _respond(cached.read_bytes(), versioned)
        src = load_image(proj.proxy_path(iid))
        if kind == "before":
            return _respond(_encode(src, size), versioned)
        if kind == "frame":      # turned and straightened, not yet cropped: for the crop editor
            return _respond(_encode(apply_geometry(src, it["recipe"], crop=False), size), versioned)
        if kind != "after":
            abort(404)
        data = _encode(src if it["status"] == "original" else apply_recipe(src, it["recipe"]), size)
        if size <= 720:
            for old in thumbs.glob(f"{iid}_*.jpg"):
                if not old.name.startswith(f"{iid}_{rev}_"):     # copies of an earlier version of this picture
                    old.unlink(missing_ok=True)
            cached.write_bytes(data)
        return _respond(data, versioned)

    # ---- people --------------------------------------------------------
    @app.get("/api/people")
    def people():
        return jsonify({"clusters": clusters_view(proj), "people": proj.people()})

    @app.post("/api/cluster/<int:cid>")
    def name_cluster(cid):
        body = request.get_json(force=True)
        name = (body.get("name") or "").strip() or None
        cids = [int(c) for c in body.get("clusters") or [cid]]   # a person can be several groups
        with proj.lock:
            proj.db.execute(f"UPDATE faces SET person=? WHERE cluster IN ({','.join('?' * len(cids))})", [name] + cids)
            proj.db.commit()
        if name and name not in proj.people():
            proj.set_person(name, None)
        return jsonify({"ok": True})

    @app.post("/api/people/merge")
    def merge_people():
        """Several face groups are one person (the baby and the grown-up): make them one identity."""
        body = request.get_json(force=True) or {}
        cids = sorted({int(c) for c in body.get("clusters") or []})
        if len(cids) < 2:
            return jsonify({"error": "Select at least two groups to merge."}), 400
        r = merge_clusters(proj, cids, (body.get("name") or "").strip() or None)
        if r.get("ok"):
            log("review", f"merged {len(cids)} face groups into {r['name'] or 'one unnamed person'}")
        return jsonify(r), (200 if r.get("ok") else 400)

    @app.post("/api/person")
    def person():
        body = request.get_json(force=True)
        by = body.get("birth_year")
        proj.set_person(body["name"].strip(), int(by) if by else None)
        return jsonify({"ok": True})

    @app.post("/api/face/<int:fid>/split")
    def split(fid):
        """Take one wrong face out of a group."""
        with proj.lock:
            proj.db.execute("UPDATE faces SET person=NULL, cluster=? WHERE id=?", (SPLIT + fid, fid))
            proj.db.commit()
        return jsonify({"ok": True})

    @app.post("/api/dates")
    def dates():
        return jsonify({"changed": estimate_years(proj)})

    @app.get("/face/<int:fid>")
    def face(fid):
        p = proj.face_path(fid)
        if not p.exists():
            abort(404)
        return send_file(p, mimetype="image/jpeg", max_age=86400)

    app.jobs = jobs
    return app


def serve(proj: Project, port: int = 8765, open_browser: bool = True, host: str = "127.0.0.1") -> None:
    """host stays 127.0.0.1 unless running in a container, where the published port decides who can reach it."""
    app = create_app(proj)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)   # no line per thumbnail; tasks log themselves
    url = f"http://localhost:{port}"
    log("app", f"Family Album {__version__} is running. Open {url}")
    log("app", f"Scans: {proj.source}   Project: {proj.root}   Library: {proj.output}")
    if (proj.get_meta("settings") or {}).get("recheck_on_start") and proj.items():
        log("app", "Re-checking unapproved pictures, as set on the Home page")
        app.jobs.start("recheck", {})
    if open_browser:
        import threading, webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True)
