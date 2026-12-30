"""Faces: which way up a picture is, who is in it, and roughly how old they look.

All of this runs locally through the open source `uniface` library (ONNX
Runtime). Model files are downloaded once on first use and cached.
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .imaging import apply_geometry, load_image, resize_max
from .project import Project

SAME_PERSON = 0.40   # cosine similarity above which two faces are grouped
SPLIT = 10_000_000   # cluster ids at or above this were separated by hand
SUGGEST = 0.38       # similarity to a named person needed to suggest that name


class FaceEngine:
    def __init__(self, recognise: bool = True):
        try:
            from uniface import SCRFD, AgeGender, ArcFace
            from uniface.constants import ArcFaceWeights
        except ImportError as e:  # pragma: no cover
            raise SystemExit("Face features need the `uniface` package: pip install 'uniface[cpu]'") from e
        self.det = SCRFD()
        self.rec = ArcFace(model_name=ArcFaceWeights.RESNET) if recognise else None
        self.age = AgeGender() if recognise else None

    def detect(self, img: np.ndarray, min_size: int = 0) -> list:
        faces = self.det.detect(img)
        return [f for f in faces if min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]) >= min_size]

    @staticmethod
    def _tilt(face) -> float:
        """Angle of the face's 'up' direction: 0 = upright."""
        lm = np.asarray(face.landmarks, dtype=float)
        v = lm[:2].mean(axis=0) - lm[3:5].mean(axis=0)   # mouth -> eyes
        return float(np.degrees(np.arctan2(v[0], -v[1])))

    def orientation(self, img: np.ndarray) -> tuple[int, str, int]:
        """Work out which quarter turn makes the faces upright.

        Returns (clockwise degrees to apply, "sure" | "unsure" | "none", faces found).
        The detector finds sideways faces too, so each of the four turns is
        scored by how many confident, upright faces it shows.
        """
        small = resize_max(img, 1280)
        scores, counts = [], []
        for deg in (0, 90, 180, 270):
            turned = np.ascontiguousarray(np.rot90(small, -deg // 90))  # clockwise
            ok = [f for f in self.detect(turned, min_size=24) if abs(self._tilt(f)) < 35]
            scores.append(sum(float(f.confidence) for f in ok))
            counts.append(len(ok))
        best = int(np.argmax(scores))
        if scores[best] < 0.55:
            return 0, "none", 0
        runner = max(s for i, s in enumerate(scores) if i != best)
        sure = scores[best] - runner >= 0.18 * scores[best]
        if not sure and scores[0] >= 0.85 * scores[best]:
            best = 0  # when in doubt, leave it as scanned
        return best * 90, ("sure" if sure else "unsure"), counts[best]

    def describe(self, img: np.ndarray, min_size: int = 36) -> list[dict]:
        out = []
        for f in self.detect(img, min_size=min_size):
            if float(f.confidence) < 0.6:
                continue
            emb = self.rec.get_normalized_embedding(img, f.landmarks).ravel().astype(np.float32)
            try:
                age = int(self.age.predict(img, f).age)
            except Exception:
                age = None
            out.append({"bbox": [float(v) for v in f.bbox], "conf": float(f.confidence),
                        "landmarks": np.asarray(f.landmarks, float).round(1).tolist(),
                        "age": age, "emb": emb})
        return out


def scan_faces(proj: Project, engine: FaceEngine | None = None, progress=print) -> int:
    """Detect faces in every picture that is not excluded, using the reviewed orientation."""
    engine = engine or FaceEngine()
    items = [i for i in proj.items() if i["status"] not in ("excluded", "delete")]
    n = 0
    for k, it in enumerate(items, 1):
        sig = json.dumps([it["recipe"]["rot"], it["recipe"]["flip"], it["recipe"]["crop"]])
        if it.get("faces_sig") == sig:
            progress(f"faces {k}/{len(items)}")
            continue
        with proj.lock:
            old = {tuple(np.round(json.loads(d)["bbox"])): p for d, p in proj.db.execute(
                "SELECT data, person FROM faces WHERE item=?", (it["id"],))}
            proj.db.execute("DELETE FROM faces WHERE item=?", (it["id"],))
        img = apply_geometry(load_image(proj.proxy_path(it["id"])), it["recipe"])
        for f in engine.describe(img):
            emb = f.pop("emb")
            person = old.get(tuple(np.round(f["bbox"])))
            with proj.lock:
                cur = proj.db.execute("INSERT INTO faces(item, data, emb, cluster, person) VALUES(?,?,?,?,?)",
                                      (it["id"], json.dumps(f), emb.tobytes(), -1, person))
                fid = cur.lastrowid
            x0, y0, x1, y1 = f["bbox"]
            pad = 0.35 * max(x1 - x0, y1 - y0)
            h, w = img.shape[:2]
            crop = img[int(max(0, y0 - pad)):int(min(h, y1 + pad)), int(max(0, x0 - pad)):int(min(w, x1 + pad))]
            if crop.size:
                cv2.imencode(".jpg", resize_max(crop, 200))[1].tofile(str(proj.face_path(fid)))
            n += 1
        it["faces_sig"] = sig
        proj.put(it)
        progress(f"faces {k}/{len(items)}")
    with proj.lock:
        proj.db.commit()
    cluster_faces(proj)
    return n


def load_faces(proj: Project) -> list[dict]:
    with proj.lock:
        rows = proj.db.execute("SELECT id, item, data, emb, cluster, person FROM faces").fetchall()
    out = []
    for fid, item, data, emb, cluster, person in rows:
        d = json.loads(data)
        d.update(id=fid, item=item, emb=np.frombuffer(emb, np.float32), cluster=cluster, person=person)
        out.append(d)
    return out


def cluster_faces(proj: Project) -> int:
    """Group faces that look like the same person. Names already given are kept."""
    faces = [f for f in load_faces(proj) if f["cluster"] < SPLIT]  # leave hand-split faces alone
    if not faces:
        return 0
    embs = np.stack([f["emb"] for f in faces])
    if len(faces) == 1:
        labels = np.array([1])
    else:
        from scipy.cluster.hierarchy import fcluster, linkage
        labels = fcluster(linkage(embs, method="average", metric="cosine"),
                          t=1 - SAME_PERSON, criterion="distance")
    with proj.lock:
        proj.db.executemany("UPDATE faces SET cluster=? WHERE id=?",
                            [(int(c), f["id"]) for c, f in zip(labels, faces)])
        proj.db.commit()
    return int(labels.max())


def clusters_view(proj: Project) -> list[dict]:
    """Clusters for the People page, biggest first, with a suggested name where one fits."""
    faces = load_faces(proj)
    named: dict[str, list[np.ndarray]] = {}
    for f in faces:
        if f["person"]:
            named.setdefault(f["person"], []).append(f["emb"])
    centroids = {n: np.mean(v, axis=0) for n, v in named.items()}
    groups: dict[int, list[dict]] = {}
    for f in faces:
        groups.setdefault(f["cluster"], []).append(f)
    out = []
    for cid, fs in groups.items():
        names = [f["person"] for f in fs if f["person"]]
        name = max(set(names), key=names.count) if names else ""
        suggestion = ""
        if not name and centroids:
            c = np.mean([f["emb"] for f in fs], axis=0)
            c /= np.linalg.norm(c) + 1e-9
            sims = {n: float(c @ (v / (np.linalg.norm(v) + 1e-9))) for n, v in centroids.items()}
            best = max(sims, key=sims.get)
            if sims[best] >= SUGGEST:
                suggestion = best
        ages = [f["age"] for f in fs if f["age"] is not None]
        out.append({"cluster": cid, "clusters": [cid], "name": name, "suggestion": suggestion, "count": len(fs),
                    "ages": [min(ages), max(ages)] if ages else None, "_faces": fs})
    # one card per person: every group carrying the same name is one identity, baby pictures and all
    merged: dict[str, dict] = {}
    cards = []
    for c in sorted(out, key=lambda c: -c["count"]):
        first = merged.get(c["name"]) if c["name"] else None
        if first is None:
            cards.append(c)
            if c["name"]:
                merged[c["name"]] = c
            continue
        first["clusters"] += c["clusters"]
        first["count"] += c["count"]
        first["_faces"] = first["_faces"] + c["_faces"]
        if c["ages"]:
            a = first["ages"] or c["ages"]
            first["ages"] = [min(a[0], c["ages"][0]), max(a[1], c["ages"][1])]
    for c in cards:
        fs = c.pop("_faces")
        if len(c["clusters"]) > 1:                          # show the range of ages, youngest first
            fs = sorted(fs, key=lambda f: (f["age"] is None, f["age"] or 0, -f["conf"]))
            step = max(1, len(fs) // 24)
            fs = fs[::step][:24]
        else:
            fs = sorted(fs, key=lambda f: -f["conf"])[:24]
        c["faces"] = [{"id": f["id"], "item": f["item"], "person": f["person"]} for f in fs]
    cards.sort(key=lambda c: (-c["count"], c["cluster"]))
    return cards


def merge_clusters(proj: Project, cids: list[int], name: str | None) -> dict:
    """Make several face groups one person. Returns {"error", "names"} when they carry different names
    and none was chosen. The merged group survives later face searches."""
    marks = ",".join("?" * len(cids))
    with proj.lock:
        rows = proj.db.execute(f"SELECT id, person FROM faces WHERE cluster IN ({marks})", cids).fetchall()
    if len(rows) < 1:
        return {"error": "Nothing to merge."}
    names = sorted({r[1] for r in rows if r[1]})
    if not name:
        if len(names) > 1:
            return {"error": "These groups have different names. Choose which name to keep.", "names": names}
        name = names[0] if names else None
    target = 2 * SPLIT + min(r[0] for r in rows)
    with proj.lock:
        proj.db.execute(f"UPDATE faces SET cluster=?, person=? WHERE cluster IN ({marks})", [target, name] + cids)
        if name:
            known = dict(proj.db.execute("SELECT name, birth_year FROM people").fetchall())
            birth = known.get(name) or next((known[n] for n in names if known.get(n)), None)
            proj.db.execute("INSERT OR REPLACE INTO people(name, birth_year) VALUES(?, ?)", (name, birth))
            for old in names:
                if old != name and not proj.db.execute("SELECT 1 FROM faces WHERE person=? LIMIT 1", (old,)).fetchone():
                    proj.db.execute("DELETE FROM people WHERE name=?", (old,))
        proj.db.commit()
    return {"ok": True, "name": name or "", "faces": len(rows), "cluster": target}
