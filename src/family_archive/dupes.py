"""Find pictures that show the same photograph: a print scanned twice, a slide and its print, copies of a file.

Each picture (as it will be exported: turned, straightened, cropped) is reduced to a small grey
fingerprint. Two pictures whose fingerprints correlate strongly are proposed as duplicates. Nothing is
removed: you choose which to keep, the others are marked "left out".
"""
from __future__ import annotations

import json

import cv2
import numpy as np

from .imaging import apply_geometry, load_image, to_8bit
from .project import Project

SIDE = 24
FINE = 64
ALIKE = 0.50          # coarse likeness (overall light and dark) from which a pair is looked at closely
SAME = 0.84           # likeness of the detail, after sliding one picture over the other, to call it a duplicate


def _key(it: dict) -> str:
    return json.dumps([it["recipe"].get(k) for k in ("rot", "flip", "angle", "crop")] + [it.get("sig")])


def fingerprint(img: np.ndarray) -> np.ndarray:
    """A coarse print (SIDE x SIDE, zero mean, unit length) followed by a finer one (FINE x FINE grey levels)."""
    g = cv2.cvtColor(to_8bit(img), cv2.COLOR_BGR2GRAY) if img.ndim == 3 else to_8bit(img)
    h, w = g.shape
    g = g[int(h * 0.06):max(int(h * 0.94), 1), int(w * 0.06):max(int(w * 0.94), 1)]     # borders differ between scans
    v = cv2.resize(g, (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    v -= v.mean()
    n = float(np.linalg.norm(v))
    v = v / n if n > 1e-3 else np.zeros_like(v)
    fine = cv2.resize(g, (FINE, FINE), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return np.concatenate([v, fine])


def same_detail(a: np.ndarray, b: np.ndarray) -> bool:
    """Do the fine prints agree once one is slid over the other? Two scans of a print are never cropped alike."""
    a, b = a.reshape(FINE, FINE), b.reshape(FINE, FINE)
    m = FINE // 8
    best = 0.0
    for big, small in ((a, b), (b, a)):
        t = small[m:-m, m:-m]
        if t.std() < 2.0 or big.std() < 2.0:
            return False                              # a blank picture matches anything
        best = max(best, float(cv2.matchTemplate(big, t, cv2.TM_CCOEFF_NORMED).max()))
    return best >= SAME


def find_duplicates(proj: Project, progress=print) -> int:
    """Fingerprint every picture (kept between runs) and store the groups of look-alikes. Returns the group count."""
    store = proj.root / "dupes.npz"
    known: dict[str, tuple[str, np.ndarray]] = {}
    if store.exists():
        try:
            z = np.load(store, allow_pickle=False)
            if z["vecs"].shape[1] == SIDE * SIDE + FINE * FINE:
                known = {i: (k, v) for i, k, v in zip(z["ids"].tolist(), z["keys"].tolist(), z["vecs"])}
        except Exception:
            known = {}
    items = [i for i in proj.items() if i.get("kind") != "page" and proj.proxy_path(i["id"]).exists()]
    ids, keys, vecs = [], [], []
    for n, it in enumerate(items, 1):
        key = _key(it)
        if it["id"] in known and known[it["id"]][0] == key:
            vec = known[it["id"]][1]
        else:
            try:
                vec = fingerprint(apply_geometry(load_image(proj.proxy_path(it["id"])), it["recipe"]))
            except Exception as e:
                progress(f"! {it['relpath']}: {e}")
                continue
        ids.append(it["id"]); keys.append(key); vecs.append(vec)
        progress(f"compared {n}/{len(items)}")
    if ids:
        np.savez(store, ids=np.array(ids), keys=np.array(keys), vecs=np.stack(vecs).astype(np.float32))
    groups = _groups(ids, np.stack(vecs) if vecs else np.zeros((0, SIDE * SIDE + FINE * FINE), np.float32))
    proj.set_meta("dupes", {"groups": groups})
    return len(groups)


def _groups(ids: list[str], vecs: np.ndarray) -> list[list[str]]:
    parent = list(range(len(ids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    coarse, fine = vecs[:, :SIDE * SIDE], vecs[:, SIDE * SIDE:]
    for start in range(0, len(ids), 512):                       # in blocks, so thousands of pictures stay cheap
        sims = coarse[start:start + 512] @ coarse.T
        for a, b in zip(*np.nonzero(sims >= ALIKE)):
            a += start
            if a < b and find(int(a)) != find(int(b)) and same_detail(fine[a], fine[b]):
                parent[find(int(a))] = find(int(b))
    out: dict[int, list[str]] = {}
    for k, i in enumerate(ids):
        out.setdefault(find(k), []).append(i)
    return [g for g in out.values() if len(g) > 1]


def duplicates_view(proj: Project) -> list[list[dict]]:
    """Groups still worth a look: at least two pictures that are not left out, and not dismissed by you."""
    data = proj.get_meta("dupes") or {}
    ignored = {tuple(g) for g in (proj.get_meta("dupes_ignored") or [])}
    out = []
    for g in data.get("groups", []):
        its = [i for i in (proj.get(x) for x in g) if i]
        if tuple(sorted(i["id"] for i in its)) in ignored or sum(i["status"] not in ("excluded", "delete") for i in its) < 2:
            continue
        its.sort(key=lambda i: (i["status"] in ("excluded", "delete"), -(i.get("w") or 0) * (i.get("h") or 0), i["relpath"]))
        out.append(its)
    out.sort(key=lambda g: g[0]["relpath"])
    return out
