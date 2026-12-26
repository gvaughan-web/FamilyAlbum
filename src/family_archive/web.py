"""Step 2: the review screen. Runs only on your own machine (127.0.0.1)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import cv2
from flask import Flask, abort, jsonify, request, send_file, Response

from .dates import estimate_years
from .faces import SPLIT, clusters_view
from .imaging import apply_geometry, apply_recipe, load_image, recipe_flip, recipe_rotate, resize_max
from .project import ATTENTION, STATUSES, Project, final_year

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
            "w": it.get("w"), "h": it.get("h"), "bits": it.get("bits")}


def create_app(proj: Project) -> Flask:
    app = Flask(__name__, static_folder=None)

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
        if op == "rot_cw":
            it["recipe"] = recipe_rotate(it["recipe"], True)
        elif op == "rot_ccw":
            it["recipe"] = recipe_rotate(it["recipe"], False)
        elif op == "flip":
            it["recipe"] = recipe_flip(it["recipe"])
        elif op == "reset":
            it["recipe"] = json.loads(json.dumps(it["proposed"]))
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
        if "year_user" in body:
            y = body["year_user"]
            it["year_user"] = int(y) if y and 1820 <= int(y) <= 2100 else None
        proj.put(it)
        return jsonify(_public(it))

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
        if kind == "after" and size <= 400:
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
        if size <= 400:
            for old in thumbs.glob(f"{iid}_*.jpg"):
                old.unlink(missing_ok=True)
            cached.write_bytes(data)
        return _respond(data, versioned)

    # ---- people --------------------------------------------------------
    @app.get("/api/people")
    def people():
        return jsonify({"clusters": clusters_view(proj), "people": proj.people()})

    @app.post("/api/cluster/<int:cid>")
    def name_cluster(cid):
        name = (request.get_json(force=True).get("name") or "").strip() or None
        with proj.lock:
            proj.db.execute("UPDATE faces SET person=? WHERE cluster=?", (name, cid))
            proj.db.commit()
        if name and name not in proj.people():
            proj.set_person(name, None)
        return jsonify({"ok": True})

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

    return app


def serve(proj: Project, port: int = 8765, open_browser: bool = True, host: str = "127.0.0.1") -> None:
    """host stays 127.0.0.1 unless running in a container, where the published port decides who can reach it."""
    app = create_app(proj)
    url = f"http://127.0.0.1:{port}"
    print(f"Review screen: {url}   (Ctrl+C to stop)", flush=True)
    if open_browser:
        import threading, webbrowser
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, threaded=True)
