"""Learning from your corrections.

The detectors are fixed rules, so they do not change by themselves. Two things do adapt:

1. Preferences, worked out from pictures you adjusted and then approved, and applied to every
   new proposal in this project:
     * how strong you like the enhancement, and whether you keep colour and contrast fixes on
     * whether you usually trim a little tighter or looser than the proposed crop
2. A correction report: the proposals you had to change, with small copies of those pictures,
   saved as a zip you can send to whoever maintains the detectors so the rules can be improved.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import statistics
import zipfile
from pathlib import Path

import cv2

from .imaging import load_image, resize_max
from .project import Project, item_id

MIN_SAMPLES = 5


def learn(proj: Project) -> dict:
    """Work out preferences from approved pictures whose recipe you changed. Stored with the project."""
    approved = proj.items(("approved",))
    edited = [i for i in approved if i["recipe"] != i["proposed"]]
    prefs: dict = {"approved": len(approved), "corrected": len(edited)}
    enh = [i["recipe"]["enhance"] for i in edited if i["recipe"].get("enhance") != i["proposed"].get("enhance")]
    if len(enh) >= MIN_SAMPLES:
        prefs["enhance"] = {
            "strength": round(round(statistics.median(e.get("strength", 0.8) for e in enh) / 0.05) * 0.05, 2),
            "color": sum(1 for e in enh if e.get("color", True)) * 2 >= len(enh),
            "contrast": sum(1 for e in enh if e.get("contrast", True)) * 2 >= len(enh)}
    deltas = []
    for i in edited:
        p, r = i["proposed"], i["recipe"]
        if (p.get("rot"), bool(p.get("flip"))) != (r.get("rot"), bool(r.get("flip"))) or p["crop"] == r["crop"]:
            continue
        pc, rc = p["crop"], r["crop"]
        # positive = you trimmed further in than proposed; only sides the proposal had cropped, small nudges only
        for d, cropped in ((rc[0] - pc[0], pc[0] > 0), (rc[1] - pc[1], pc[1] > 0),
                           (pc[2] - rc[2], pc[2] < 1), (pc[3] - rc[3], pc[3] < 1)):
            if cropped and abs(d) <= 0.06:
                deltas.append(d)
    if len(deltas) >= 4 * MIN_SAMPLES:
        inset = statistics.median(deltas)
        if abs(inset) >= 0.002:
            prefs["crop_inset"] = round(max(-0.03, min(0.03, inset)), 4)
    crops = sum(1 for i in edited if i["recipe"]["crop"] != i["proposed"]["crop"])
    turns = sum(1 for i in edited if i["recipe"].get("rot") != i["proposed"].get("rot"))
    prefs["crop_changed"], prefs["rotation_changed"] = crops, turns
    prefs["rev"] = hashlib.sha1(json.dumps([prefs.get("enhance"), prefs.get("crop_inset")],
                                           sort_keys=True).encode()).hexdigest()[:8]
    proj.set_meta("prefs", prefs)
    return prefs


def apply_prefs(recipe: dict, prefs: dict | None) -> dict:
    """Shape an automatic proposal by what was learned."""
    if not prefs:
        return recipe
    r = json.loads(json.dumps(recipe))
    if prefs.get("enhance"):
        r["enhance"] = dict(prefs["enhance"])
    inset = prefs.get("crop_inset")
    if inset:
        x0, y0, x1, y1 = r["crop"]
        x0, y0 = (x0 + inset if x0 > 0 else x0), (y0 + inset if y0 > 0 else y0)
        x1, y1 = (x1 - inset if x1 < 1 else x1), (y1 - inset if y1 < 1 else y1)
        if x1 - x0 > 0.2 and y1 - y0 > 0.2:
            r["crop"] = [round(max(0.0, x0), 4), round(max(0.0, y0), 4), round(min(1.0, x1), 4), round(min(1.0, y1), 4)]
    return r


def describe(prefs: dict | None) -> str:
    if not prefs or not prefs.get("approved"):
        return "Nothing learned yet: approve some pictures first."
    bits = []
    if prefs.get("enhance"):
        e = prefs["enhance"]
        off = [n for n, k in (("colour fix", "color"), ("contrast", "contrast")) if not e[k]]
        bits.append(f"enhancement at {round(e['strength'] * 100)}%" + (f" with {' and '.join(off)} off" if off else ""))
    if prefs.get("crop_inset"):
        pct = abs(prefs["crop_inset"]) * 100
        bits.append(f"crops {pct:.1f}% {'tighter' if prefs['crop_inset'] > 0 else 'looser'} on each trimmed side")
    head = (f"You changed {prefs['corrected']} of {prefs['approved']} approved pictures "
            f"({prefs.get('crop_changed', 0)} crops, {prefs.get('rotation_changed', 0)} rotations). ")
    if not bits:
        return head + f"No consistent preference yet (needs at least {MIN_SAMPLES} similar changes)."
    return head + "New proposals now use: " + "; ".join(bits) + "."


def correction_report(proj: Project, max_images: int = 80) -> tuple[Path, int]:
    """Zip the proposals you had to change, with small copies of those pictures, for tuning the detectors."""
    cases = []
    for it in proj.items():
        changed = it["recipe"] != it["proposed"] and it["status"] in ("approved", "pending")
        if changed or it.get("note") or it.get("manual_split") or it["status"] == "original":
            cases.append({"id": it["id"], "file": it["relpath"], "kind": it.get("kind") or "picture",
                          "decision": it["status"], "flags": it.get("flags", []), "note": it.get("note") or "",
                          "proposed": it["proposed"], "final": it["recipe"], "size": [it.get("w"), it.get("h")],
                          "manual_split": bool(it.get("manual_split")), "region": it.get("region"),
                          "caption": it.get("caption") or ""})
            if it.get("kind") == "page":                    # where you put the pictures on this page
                boxes, n = [], 1
                while (p := proj.get(item_id(f"{it['relpath']}#{n}"))):
                    boxes.append(p.get("region"))
                    n += 1
                cases[-1]["boxes"] = boxes
    folder = proj.root / "feedback"
    folder.mkdir(exist_ok=True)
    out = folder / f"corrections-{datetime.datetime.now():%Y%m%d-%H%M}.zip"
    def change(c):                                         # the biggest crop corrections teach the most
        a, b = c["proposed"].get("crop") or [0, 0, 1, 1], c["final"].get("crop") or [0, 0, 1, 1]
        return max(abs(x - y) for x, y in zip(a, b))
    noted = sorted(cases, key=lambda c: (not c["note"], c["kind"] == "page", -change(c)))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("corrections.json", json.dumps({"made": datetime.datetime.now().isoformat(timespec="minutes"),
                                                   "prefs": proj.get_meta("prefs"), "cases": cases}, indent=1))
        for c in noted[:max_images]:
            p = proj.proxy_path(c["id"])
            if p.exists():
                ok, buf = cv2.imencode(".jpg", resize_max(load_image(p), 900), [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    z.writestr(f"pictures/{c['id']}.jpg", buf.tobytes())
    return out, len(cases)
