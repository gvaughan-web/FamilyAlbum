"""Image loading and the non-destructive recipe: rotate, flip, straighten, crop, enhance.

A recipe is a small dict. Applying it never touches the source file:

    {"rot": 0|90|180|270,          clockwise quarter turns
     "flip": false,                mirror left-right (slides scanned back to front)
     "angle": 1.3,                 straighten, degrees counter-clockwise
     "crop": [x0, y0, x1, y1],     fractions of the frame after rot/flip/straighten
     "enhance": {"strength": 0..1, "color": true, "contrast": true}}
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np

try:  # Pillow is used for colour profiles; OpenCV does the pixel work.
    from PIL import Image, ImageCms
    Image.MAX_IMAGE_PIXELS = None
except Exception:  # pragma: no cover
    Image = None

_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


# ---------------------------------------------------------------- loading
def load_image(path: str | Path) -> np.ndarray:
    """Read as BGR, keeping 16-bit depth when the scan has it."""
    data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    if img.dtype not in (np.uint8, np.uint16):
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def icc_profile(path: str | Path) -> bytes | None:
    if Image is None:
        return None
    try:
        with Image.open(path) as im:
            return im.info.get("icc_profile")
    except Exception:
        return None


def to_8bit(img: np.ndarray) -> np.ndarray:
    return img if img.dtype == np.uint8 else (img >> 8).astype(np.uint8)


def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def make_proxy(path: str | Path, dst: str | Path, max_side: int = 1600) -> tuple[int, int, int]:
    """Write a screen-sized sRGB JPEG copy used for analysis and previews.

    Returns (width, height, bit depth) of the original.
    """
    return write_proxy(load_image(path), dst, icc_profile(path), max_side)


def write_proxy(img: np.ndarray, dst: str | Path, prof: bytes | None = None, max_side: int = 1600) -> tuple[int, int, int]:
    """Same as make_proxy for an image already in memory (a whole scan, or one picture cut from a page)."""
    h, w = img.shape[:2]
    bits = 16 if img.dtype == np.uint16 else 8
    small = to_8bit(resize_max(img, max_side))
    if prof and Image is not None:
        try:  # convert wide-gamut scans (e.g. Adobe RGB) to sRGB for correct screen colour
            pil = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            pil = ImageCms.profileToProfile(pil, ImageCms.ImageCmsProfile(io.BytesIO(prof)),
                                            ImageCms.createProfile("sRGB"), outputMode="RGB")
            small = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            pass
    cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(dst))
    return w, h, bits


# ---------------------------------------------------------------- geometry
def rot90(img: np.ndarray, deg: int) -> np.ndarray:
    deg = int(deg) % 360
    return cv2.rotate(img, _ROT[deg]) if deg in _ROT else img


def apply_geometry(img: np.ndarray, recipe: dict, crop: bool = True) -> np.ndarray:
    img = rot90(img, recipe.get("rot", 0))
    if recipe.get("flip"):
        img = cv2.flip(img, 1)
    angle = float(recipe.get("angle", 0) or 0)
    h, w = img.shape[:2]
    if abs(angle) > 0.01:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if crop:
        x0, y0, x1, y1 = recipe.get("crop", [0, 0, 1, 1])
        xa, xb = sorted((int(round(x0 * w)), int(round(x1 * w))))
        ya, yb = sorted((int(round(y0 * h)), int(round(y1 * h))))
        xa, ya = max(0, xa), max(0, ya)
        xb, yb = min(w, max(xb, xa + 8)), min(h, max(yb, ya + 8))
        img = img[ya:yb, xa:xb]
    return np.ascontiguousarray(img)


def recipe_rotate(recipe: dict, clockwise: bool = True) -> dict:
    """Turn the picture a quarter turn as seen on screen, carrying the crop with it."""
    r = dict(recipe)
    x0, y0, x1, y1 = r.get("crop", [0, 0, 1, 1])
    box = [1 - y1, x0, 1 - y0, x1] if clockwise else [y0, 1 - x1, y1, 1 - x0]
    r["crop"] = [round(float(v), 4) for v in box]
    step = 90 if clockwise else -90
    if r.get("flip"):
        step = -step  # the quarter turn happens before the mirror
    r["rot"] = (int(r.get("rot", 0)) + step) % 360
    return r


def recipe_flip(recipe: dict) -> dict:
    r = dict(recipe)
    x0, y0, x1, y1 = r.get("crop", [0, 0, 1, 1])
    r["crop"] = [round(float(v), 4) for v in (1 - x1, y0, 1 - x0, y1)]
    r["angle"] = -float(r.get("angle", 0) or 0)
    r["flip"] = not r.get("flip")
    return r


def _classes(small: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pixel guesses at scanner background: (bright, dark, border-coloured).

    bright  backlight or a white lid: near the brightest level, nearly neutral, featureless
    dark    slide mount or film holder: near black, featureless
    border  for each side (left, top, right, bottom): same colour as a plain strip along that edge
    Parts of the picture can match too (sky, deep shadow); callers decide by shape.
    """
    h, w = small.shape[:2]
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (7, 7))
    rough = np.sqrt(np.maximum(cv2.blur(gray * gray, (7, 7)) - mean * mean, 0))
    hi, lo = blur.max(axis=2).astype(np.float32), blur.min(axis=2).astype(np.float32)
    white = max(float(np.percentile(hi, 99.5)), 60.0)
    bright = (hi >= 0.84 * white) & (lo >= 0.6 * hi) & (rough < 3.0)
    dark = (hi <= max(38.0, 0.2 * white)) & (rough < 4.0)
    # each side judged on its own: a scan can have white light on one side and a grey holder on another
    t = max(4, round(min(h, w) * 0.012))
    b16 = blur.astype(np.int16)
    strips = [b16[:, :t], b16[:t], b16[:, -t:], b16[-t:]]            # left, top, right, bottom
    border = []
    for strip in strips:
        px = strip.reshape(-1, 3)
        if px.std(axis=0).max() < 14:
            spread = max(float(px.std(axis=0).max()), 1.0)
            border.append((np.abs(b16 - np.median(px, axis=0)).max(axis=2) <= max(18.0, 4 * spread)) & (rough < 5.0))
        else:
            border.append(np.zeros((h, w), bool))
    return bright, dark, border


def _edges(small: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """For each side (left, top, right, bottom), line by line from that edge inwards:
    how much of the line is a hard step across it, and how much of it is colourless.
    A scanner's own frame shows as a few colourless lines ending in a step right across the picture."""
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    g = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY).astype(np.int16)
    grey = (blur.max(axis=2).astype(np.int16) - blur.min(axis=2)) <= 22
    rows, cols = np.zeros(g.shape[0], np.float32), np.zeros(g.shape[1], np.float32)
    rows[2:-2] = (np.abs(g[4:] - g[:-4]) > 14).mean(axis=1)
    cols[2:-2] = (np.abs(g[:, 4:] - g[:, :-4]) > 14).mean(axis=0)
    gr, gc = grey.mean(axis=1), grey.mean(axis=0)
    return [cols, rows, cols[::-1], rows[::-1]], [gc, gr, gc[::-1], gr[::-1]]


def _frame_strip(step: np.ndarray) -> int:
    """Depth of a scanner frame along this side: lines close to the edge with a hard step across nearly
    the whole width, much harder than the picture further in. 0 when there is none."""
    n = len(step)
    reach = max(8, int(n * 0.06))
    inside = float(np.median(step[reach:2 * reach]))
    end, hits = 0, 0
    for i in range(2, reach):
        if step[i] >= max(0.6, inside + 0.2):
            end, hits = i, hits + 1
    return end + 3 if hits >= 2 else 0


def _peel(bright: np.ndarray, dark: np.ndarray, border: list[np.ndarray], small: np.ndarray | None = None) -> list[int]:
    """Trim background bands side by side. Returns [x0, y0, x1, y1] in pixels.

    Works from each edge inwards: lines that are almost entirely background are
    a band, and the band counts only if it stops at a sharp straight edge
    (bright background giving way to picture, or mount-black giving way to
    picture). That is what separates a film holder from a white sky.
    """
    h, w = bright.shape
    box = [0, 0, w, h]

    def depth(fb: np.ndarray, fd: np.ndarray, line_ok: bool = False, dark_ok: bool = True) -> int:
        n = len(fb)
        ok = np.maximum(fb, fd) >= 0.9          # a line that is nearly all one kind of background
        k, gap, tail = max(4, round(n * 0.02)), 2, max(3, round(n * 0.01))
        best = 0
        good = np.cumsum(fb + fd >= 0.92)       # holder rims mix both kinds; they may sit inside a band
        # the very edge of a scan is often a ragged holder rim that is neither light nor dark:
        # a band may start after it (within 7.5% of the side) and takes the rim away with it
        rim = 0
        for i in range(int(n * 0.075)):
            if fb[i] + fd[i] >= 0.92:
                rim = i
                break
        before = good[rim - 1] if rim else 0
        for d in range(rim + max(3, round(n * 0.012)), int(n * 0.45)):
            if not ok[d - 1] or good[d - 1] - before < 0.7 * (d - rim):
                continue
            end_b, end_d = fb[max(0, d - tail):d].mean(), fd[max(0, d - tail):d].mean()
            # a print lying a little crooked ends its band over many lines: look further in as well
            for far in (gap, gap + round(n * 0.015), gap + round(n * 0.03)):
                after_b, after_d = fb[d + far:d + far + k].mean(), fd[d + far:d + far + k].mean()
                # bands on the neighbouring sides lift every line a little, so judge the drop, not the level;
                # further in, the drop has to be deeper (a hilly horizon under a white sky also fades slowly)
                if (end_b >= 0.6 and after_b <= (max(0.35, end_b - 0.35) if far == gap else end_b - 0.55)) or \
                   (dark_ok and end_d >= 0.6 and after_d <= max(0.65, end_d - 0.2) and after_b <= 0.35):
                    best = d
                    if far > gap and end_b >= 0.6:                 # crooked edge: cut in the middle of it
                        half = (end_b + after_b) / 2
                        best = d + next((j for j in range(far + 1) if fb[d + j] < half), 0)
                    break
        if not best and line_ok:
            # white lid above a white sky: no drop, but the edge of the print still shows as a thin line
            # across the band. Trusted only when a neighbouring side has already shown there is a lid.
            run = 0
            for d in range(rim, int(n * 0.3)):
                if fb[d] >= 0.9:
                    run += 1
                    continue
                reach = round(n * 0.025) + 2
                thin = next((j for j in range(1, reach) if fb[d + j] >= 0.9), 0)
                if run >= max(8, round(n * 0.04)) and thin and fb[d:d + thin].min() <= 0.75 \
                        and fb[d + thin:d + thin + k].mean() >= 0.85:
                    best = d + thin // 2
                break
        return best

    framed, frame_side = False, [False] * 4
    if small is not None:                                    # the scanner's own frame, before anything else
        steps, greys = _edges(small)
        for side in range(4):
            n = _frame_strip(steps[side])
            if n:
                box[side] += n if side < 2 else -n
                framed = True
                frame_side[side] = True
    banded = [False] * 4
    for _ in range(3):
        changed = False
        for side in range(4):
            x0, y0, x1, y1 = box
            lit = bright | (border[side] & ~dark)                 # this side's own plain colour counts as background
            b, d = lit[y0:y1, x0:x1], dark[y0:y1, x0:x1]
            if b.shape[0] < 20 or b.shape[1] < 20:
                return [0, 0, w, h, False]
            axis = 0 if side in (0, 2) else 1          # left/right look at columns, top/bottom at rows
            fb, fd = b.mean(axis=axis), d.mean(axis=axis)
            if side >= 2:
                fb, fd = fb[::-1], fd[::-1]
            lid = (banded[1] or banded[3]) if side in (0, 2) else (banded[0] or banded[2])
            # past a scanner frame the picture starts: a dark stretch there is the picture, not a mount
            n = depth(fb, fd, lid, not frame_side[side])
            if n:
                banded[side] = True
                box[side] += n if side < 2 else -n
                changed = True
        if not changed:
            break
    box.append(framed)
    return box


def detect_crop(img: np.ndarray) -> tuple[float, list[float], list[str]]:
    """Find the picture inside the scanner background.

    Returns (straighten angle, crop box as fractions, flags). Works on the
    unrotated scan. Two methods:
      1. a complete, solid rectangle with background all round it (prints on
         a flatbed, mounted slides): cropped and straightened;
      2. otherwise peel background bands off each side (film in a holder,
         pictures sitting off-centre on a light source).
    """
    none = (0.0, [0.0, 0.0, 1.0, 1.0], [])
    small = to_8bit(resize_max(img, 900))
    h, w = small.shape[:2]
    bright, dark, border = _classes(small)
    found = _tilted_rect(bright | dark | np.logical_or.reduce(border), w, h)
    framed = False
    if found is not None:
        tilt, (x0, y0, x1, y1) = found
    else:
        tilt = 0.0
        x0, y0, x1, y1, framed = _peel(bright, dark, border, small)
        if [x0, y0, x1, y1] == [0, 0, w, h]:
            return none
    inset = 0.006 * max(h, w) + (2 if tilt else 0)
    crop = [(x0 + inset) / w if x0 > 0 else 0.0, (y0 + inset) / h if y0 > 0 else 0.0,
            (x1 - inset) / w if x1 < w else 1.0, (y1 - inset) / h if y1 < h else 1.0]
    crop = [float(np.clip(c, 0, 1)) for c in crop]
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    if cw <= 0.05 or ch <= 0.05 or (cw > 0.975 and ch > 0.975 and tilt == 0.0 and not framed):
        return none
    flags: list[str] = []
    if cw * ch < 0.35:
        flags.append("big_crop")
    return round(float(tilt), 2), [round(c, 4) for c in crop], flags


def _tilted_rect(cand: np.ndarray, w: int, h: int):
    """A solid rectangular picture surrounded by background that reaches the scan edge: (tilt, box)."""
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels = cv2.connectedComponents(cand, connectivity=4)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    content = (~np.isin(labels, edge[edge > 0])).astype(np.uint8)
    k = max(3, round(min(h, w) * 0.02)) | 1
    content = cv2.morphologyEx(content, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    content = cv2.morphologyEx(content, cv2.MORPH_CLOSE, np.ones((k * 3, k * 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(content, 8)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[big, cv2.CC_STAT_AREA]
    pts = cv2.findNonZero((labels == big).astype(np.uint8))
    rect = cv2.minAreaRect(pts)
    x, y, bw, bh = cv2.boundingRect(pts)
    touches = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
    if area < 0.05 * h * w or touches or area < 0.9 * rect[1][0] * rect[1][1]:
        return None        # not a clean, complete rectangle: do not guess
    box = cv2.boxPoints(rect)
    edges = [(box[(i + 1) % 4] - box[i]) for i in range(4)]
    long_edge = max(edges, key=lambda e: float(np.hypot(*e)))
    tilt = np.degrees(np.arctan2(long_edge[1], long_edge[0]))
    tilt = (tilt + 45) % 90 - 45  # deviation from the nearest axis, clockwise on screen
    if abs(tilt) < 0.25 or abs(tilt) > 8:
        box = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], np.float32)
        tilt = 0.0
    m = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    rb = (m[:, :2] @ box.T).T + m[:, 2]
    xs, ys = np.sort(rb[:, 0]), np.sort(rb[:, 1])
    sides = [(xs[0] + xs[1]) / 2, (ys[0] + ys[1]) / 2, (xs[2] + xs[3]) / 2, (ys[2] + ys[3]) / 2]
    x0, y0, x1, y1 = [int(round(v)) for v in sides]
    return float(tilt), (max(0, x0), max(0, y0), min(w, x1), min(h, y1))


# ---------------------------------------------------------------- enhancement
def _stats_view(img: np.ndarray) -> np.ndarray:
    return to_8bit(resize_max(img, 512)).astype(np.float32) / 255.0


def is_monochrome(small: np.ndarray) -> bool:
    """True for black-and-white and evenly toned (sepia) pictures."""
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    return float((r - g).std()) < 0.02 and float((b - g).std()) < 0.02


def _levels(small: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    mono = is_monochrome(small)
    if mono:
        gray = small.mean(axis=2)
        lo, hi = np.percentile(gray, [0.5, 99.5])
        lo, hi = np.full(3, lo), np.full(3, hi)
    else:
        lo = np.array([np.percentile(small[..., c], 0.5) for c in range(3)])
        hi = np.array([np.percentile(small[..., c], 99.5) for c in range(3)])
    lo = np.minimum(lo, 0.35) * 0.92          # never crush shadows completely
    hi = np.maximum(hi, 0.55)
    hi = hi + (1 - hi) * 0.05
    return lo, hi, mono


def color_shift(img: np.ndarray) -> float:
    """How far apart the colour channels have drifted (fading / colour cast). 0 = none."""
    lo, hi, mono = _levels(_stats_view(img))
    return 0.0 if mono else float((lo.max() - lo.min()) + (hi.max() - hi.min()))


def enhance(img: np.ndarray, opts: dict | None) -> np.ndarray:
    """Gentle restoration for faded prints and slides.

    color:    reset each channel's black and white point (undoes dye fading and
              colour casts) and lift or lower mid-tones toward a normal exposure.
    contrast: mild local contrast and a small saturation lift.
    strength: 0 leaves the picture untouched, 1 applies the full correction.
    """
    opts = opts or {}
    strength = float(np.clip(opts.get("strength", 0), 0, 1))
    if strength <= 0 or not (opts.get("color", True) or opts.get("contrast", True)):
        return img
    top = 255 if img.dtype == np.uint8 else 65535
    small = _stats_view(img)
    mono = is_monochrome(small)
    out = img
    if opts.get("color", True):
        lo, hi, mono = _levels(small)
        stretched = np.clip((small - lo) / (hi - lo), 0, 1)
        med = float(np.clip(np.median(stretched.mean(axis=2)), 0.05, 0.95))
        gamma = float(np.clip(np.log(0.46) / np.log(med), 0.75, 1.35))
        x = np.arange(top + 1, dtype=np.float32) / top
        chans = []
        for c in range(3):
            lut = np.clip((x - lo[c]) / (hi[c] - lo[c]), 0, 1) ** gamma * top
            lut = lut.astype(img.dtype)
            chans.append(cv2.LUT(out[..., c], lut) if top == 255 else lut[out[..., c]])
        out = cv2.merge(chans)
    if opts.get("contrast", True):
        ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        y = ycc[..., 0]
        clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(y)
        ycc[..., 0] = cv2.addWeighted(y, 0.65, clahe, 0.35, 0)
        out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        if not mono:
            gray = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(out, 1.12, gray, -0.12, 0)
    if strength < 1:
        out = cv2.addWeighted(img, 1 - strength, out, strength, 0)
    return out


def apply_recipe(img: np.ndarray, recipe: dict) -> np.ndarray:
    return enhance(apply_geometry(img, recipe), recipe.get("enhance"))


def save_image(img: np.ndarray, path: str | Path, quality: int = 95, icc: bytes | None = None) -> None:
    """Write JPEG (8-bit) or TIFF/PNG (keeps 16-bit). Embeds the scan's colour profile."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        img = to_8bit(img)
        if Image is not None:
            Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(
                path, quality=quality, subsampling=0, **({"icc_profile": icc} if icc else {}))
            return
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext in (".tif", ".tiff"):
        params = [cv2.IMWRITE_TIFF_COMPRESSION, 5]  # LZW, lossless
    else:
        params = []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"Could not encode {path}")
    buf.tofile(str(path))
