"""Step 5: the family video, rendered with OpenCV and encoded by ffmpeg.

Two kinds:
  timeline  every approved picture in date order, slow zoom, cross-fades,
            a card at each new decade and the year in the corner
  person    one person's face, eyes lined up, from youngest to oldest
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .dates import chronological
from .faces import load_faces
from .imaging import apply_geometry, apply_recipe, enhance, load_image
from .project import Project, final_year


def _font(size: int, path: str | None = None):
    if path:
        return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _text_layer(text: str, size: int, font_path: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Text with a soft shadow as (bgr, alpha) arrays."""
    font = _font(size, font_path)
    pad = size // 2
    box = ImageDraw.Draw(Image.new("L", (8, 8))).textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0] + 2 * pad, box[3] - box[1] + 2 * pad
    shadow = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shadow).text((pad - box[0] + 2, pad - box[1] + 2), text, font=font, fill=255)
    shadow = cv2.GaussianBlur(np.asarray(shadow), (0, 0), max(2, size / 8)).astype(np.float32) / 255
    glyph = Image.new("L", (w, h), 0)
    ImageDraw.Draw(glyph).text((pad - box[0], pad - box[1]), text, font=font, fill=255)
    glyph = np.asarray(glyph).astype(np.float32) / 255
    alpha = np.clip(glyph + shadow * 0.75 * (1 - glyph), 0, 1)
    colour = (glyph / np.maximum(alpha, 1e-6))[..., None] * np.array([235, 240, 245], np.float32)
    return colour, alpha[..., None]


def _stamp(frame: np.ndarray, layer, x: int, y: int) -> None:
    colour, alpha = layer
    h, w = alpha.shape[:2]
    x, y = max(0, min(x, frame.shape[1] - w)), max(0, min(y, frame.shape[0] - h))
    roi = frame[y:y + h, x:x + w]
    roi[:] = (roi * (1 - alpha) + colour * alpha).astype(np.uint8)


def _canvas(photo: np.ndarray, cw: int, ch: int, fill: float = 0.95) -> np.ndarray:
    """Photo centred on a blurred, darkened copy of itself."""
    h, w = photo.shape[:2]
    s = max(cw / w, ch / h)
    q = cv2.resize(photo, (max(8, int(w * s / 4)), max(8, int(h * s / 4))), interpolation=cv2.INTER_AREA)
    q = cv2.GaussianBlur(q, (0, 0), 12)
    bg = cv2.resize(q, (int(w * s) + 1, int(h * s) + 1), interpolation=cv2.INTER_LINEAR)
    y0, x0 = (bg.shape[0] - ch) // 2, (bg.shape[1] - cw) // 2
    bg = cv2.convertScaleAbs(bg[y0:y0 + ch, x0:x0 + cw], alpha=0.38)
    s = min(cw * fill / w, ch * fill / h)
    fw, fh = max(2, int(w * s)), max(2, int(h * s))
    fg = cv2.resize(photo, (fw, fh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y0, x0 = (ch - fh) // 2, (cw - fw) // 2
    bg[y0:y0 + fh, x0:x0 + fw] = fg
    return bg


def _card(lines: list[tuple[str, int]], w: int, h: int, font_path: str | None) -> np.ndarray:
    img = np.full((h, w, 3), (27, 24, 22), np.uint8)
    layers = [_text_layer(t, s, font_path) for t, s in lines if t]
    total = sum(l[1].shape[0] for l in layers)
    y = (h - total) // 2
    for layer in layers:
        _stamp(img, layer, (w - layer[1].shape[1]) // 2, y)
        y += layer[1].shape[0]
    return img


class Slide:
    def __init__(self, canvas: np.ndarray, frames: int, zoom: tuple[float, float] = (1.0, 1.0), caption=None):
        self.canvas, self.frames, self.zoom, self.caption = canvas, frames, zoom, caption

    def frame(self, t: int, w: int, h: int) -> np.ndarray:
        ch, cw = self.canvas.shape[:2]
        z = self.zoom[0] + (self.zoom[1] - self.zoom[0]) * (t / max(1, self.frames - 1))
        k = (cw / w) / z
        m = np.float32([[k, 0, cw / 2 - k * w / 2], [0, k, ch / 2 - k * h / 2]])
        out = cv2.warpAffine(self.canvas, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
        if self.caption is not None:
            _stamp(out, self.caption, int(w * 0.03), h - self.caption[1].shape[0] - int(h * 0.03))
        return out


def _picture(proj: Project, item: dict) -> np.ndarray:
    img = load_image(proj.proxy_path(item["id"]))
    return img if item["status"] == "original" else apply_recipe(img, item["recipe"])


def _timeline(proj, w, h, fps, seconds, title, font, limit, years, cards=True):
    items = chronological(proj)
    if years:
        items = [i for i in items if final_year(i)[0] and years[0] <= final_year(i)[0] <= years[1]]
    if limit and len(items) > limit:
        items = [items[int(k * len(items) / limit)] for k in range(limit)]
    if not items:
        raise SystemExit("No approved pictures to put in the video yet.")
    dated = [final_year(i)[0] for i in items if final_year(i)[0]]
    span = f"{min(dated)} to {max(dated)}" if dated else ""
    n = int(seconds * fps)
    plan = [("card", [(title, h // 9), (span, h // 18)], int(3.5 * fps))]
    decade = None
    for it in items:
        y, src = final_year(it)
        if not cards:
            pass
        elif y and y // 10 != decade:
            decade = y // 10
            plan.append(("card", [(f"{decade * 10}s", h // 6)], int(2.2 * fps)))
        elif not y and decade != "undated":
            decade = "undated"
            plan.append(("card", [("Undated", h // 8)], int(2.2 * fps)))
        plan.append(("photo", it, n))

    def build(k):
        kind, payload, frames = plan[k]
        if kind == "card":
            return Slide(_card(payload, w, h, font), frames)
        y, src = final_year(payload)
        label = (("c. " if src == "estimated" else "") + str(y)) if y else ""
        note = (payload.get("caption") or "").replace(" / ", ", ")
        if note:
            note = note if len(note) <= 64 else note[:61].rstrip() + "..."
            label = note if (not y or str(y) in note) else f"{note}  ({label})"
        cap = _text_layer(label, h // 22, font) if label else None
        cw, ch = int(w * 1.08), int(h * 1.08)
        return Slide(_canvas(_picture(proj, payload), cw, ch), frames,
                     (1.0, 1.08) if k % 2 else (1.08, 1.0), cap)
    return plan, build


def _aligned_face(img: np.ndarray, face: dict, size: int) -> np.ndarray:
    """Rotate and scale so both eyes land on the same spots in every frame."""
    a, b = np.float32(face["landmarks"][0]), np.float32(face["landmarks"][1])
    if a[0] > b[0]:
        a, b = b, a
    want = 0.26 * size
    v = b - a
    scale = want / max(float(np.hypot(*v)), 1e-3)
    ang = np.degrees(np.arctan2(v[1], v[0]))
    m = cv2.getRotationMatrix2D(((a + b) / 2).tolist(), ang, scale)
    m[:, 2] += np.float32([size / 2, size * 0.42]) - (a + b) / 2
    return cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _person(proj, w, h, fps, seconds, name, font):
    people = proj.people()
    born = people.get(name)
    by_id = {i["id"]: i for i in proj.items() if i["status"] != "excluded"}
    faces = [f for f in load_faces(proj) if f["person"] == name and f["item"] in by_id]
    if not faces:
        raise SystemExit(f"No faces named '{name}'. Name them on the People page first.")

    def when(f):
        y, _ = final_year(by_id[f["item"]])
        if y:
            return (y, f["age"] or 0)
        return (born + f["age"] if born and f["age"] is not None else 9999, f["age"] or 0)
    faces.sort(key=when)
    n = int(seconds * fps)
    plan = [("card", [(name, h // 7), ("through the years", h // 20)], int(3 * fps))]
    plan += [("face", f, n) for f in faces]

    def build(k):
        kind, payload, frames = plan[k]
        if kind == "card":
            return Slide(_card(payload, w, h, font), frames)
        it = by_id[payload["item"]]
        img = apply_geometry(load_image(proj.proxy_path(it["id"])), it["recipe"])
        if it["status"] != "original":
            img = enhance(img, it["recipe"].get("enhance"))
        y, src = final_year(it)
        bits = [("c. " if src == "estimated" else "") + str(y)] if y else []
        if y and born and 0 <= y - born < 120:
            bits.append(f"age {y - born}")
        cap = _text_layer(" · ".join(bits), h // 22, font) if bits else None
        return Slide(_canvas(_aligned_face(img, payload, int(h * 0.9)), w, h, fill=0.9), frames, caption=cap)
    return plan, build


def build_video(proj: Project, out: str | Path, person: str | None = None, seconds: float | None = None,
                fade: float | None = None, size: tuple[int, int] = (1920, 1080), fps: int = 24,
                title: str = "Our Family", music: str | None = None, font: str | None = None,
                limit: int | None = None, years: tuple[int, int] | None = None, progress=print) -> Path:
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not installed (macOS: brew install ffmpeg).")
    w, h = size
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if person:
        seconds, fade = seconds or 1.8, 0.7 if fade is None else fade
        plan, build = _person(proj, w, h, fps, seconds, person, font)
    else:
        seconds, fade = seconds or 4.5, 0.9 if fade is None else fade
        plan, build = _timeline(proj, w, h, fps, seconds, title, font, limit, years)
    nf = max(1, int(fade * fps))
    nf = min(nf, min(p[2] for p in plan) // 2 - 1)
    total = sum(p[2] for p in plan) - nf * (len(plan) - 1)
    part = out.with_name(out.stem + ".part.mp4")   # written here first, so a stopped run keeps the old video
    # Encoding is where the time goes (about four fifths of it), so: frames handed over as they are
    # (no colour conversion), 24 a second, and x264's "veryfast" setting, several times quicker than
    # "medium" for a slideshow at a small cost in file size.
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(Path(music).expanduser()), "-map", "0:v", "-map", "1:a",
                "-c:a", "aac", "-b:a", "192k", "-af", f"afade=t=out:st={max(0, total / fps - 3):.2f}:d=3", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(part)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    try:
        _render(ff, plan, build, nf, w, h, progress)
        part.replace(out)
        return out
    except BaseException:
        # stopped or failed part-way: do not leave a half-written video behind
        try:
            ff.stdin.close()
        except Exception:
            pass
        ff.kill()
        ff.wait()
        part.unlink(missing_ok=True)
        raise


def _render(ff, plan, build, nf, w, h, progress):
    def emit(frame):
        ff.stdin.write(np.ascontiguousarray(frame).data)

    cur = build(0)
    for k in range(len(plan)):
        nxt = build(k + 1) if k + 1 < len(plan) else None
        start = nf if k else 0
        for t in range(start, cur.frames - nf):
            emit(cur.frame(t, w, h))
        for j in range(nf):
            a = cur.frame(cur.frames - nf + j, w, h)
            mix = (j + 1) / (nf + 1)
            b = nxt.frame(j, w, h) if nxt else np.zeros_like(a)   # last slide fades to black
            emit(cv2.addWeighted(a, 1 - mix, b, mix, 0))
        cur = nxt
        progress(f"video slide {k + 1}/{len(plan)}")
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed while encoding the video.")
