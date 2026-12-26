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
    img = load_image(path)
    h, w = img.shape[:2]
    bits = 16 if img.dtype == np.uint16 else 8
    small = to_8bit(resize_max(img, max_side))
    prof = icc_profile(path)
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


def detect_crop(img: np.ndarray) -> tuple[float, list[float], list[str]]:
    """Find the picture inside the scanner border.

    Returns (straighten angle, crop box as fractions, flags). Works on the
    unrotated scan; returns "no crop" when there is no plain border to remove.
    """
    none = (0.0, [0.0, 0.0, 1.0, 1.0], [])
    small = to_8bit(resize_max(img, 900))
    h, w = small.shape[:2]
    blur = cv2.GaussianBlur(small, (5, 5), 0).astype(np.int16)
    t = max(4, round(min(h, w) * 0.012))
    strips = [blur[:t].reshape(-1, 3), blur[-t:].reshape(-1, 3),
              blur[:, :t].reshape(-1, 3), blur[:, -t:].reshape(-1, 3)]
    plain = [s for s in strips if s.std(axis=0).max() < 14]
    if not plain:
        return none
    bg = np.median(np.concatenate(plain), axis=0)
    spread = max(float(np.concatenate(plain).std(axis=0).max()), 1.0)
    dist = np.abs(blur - bg).max(axis=2)
    mask = (dist > max(22.0, 5 * spread)).astype(np.uint8)
    k = max(3, round(min(h, w) * 0.01)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k * 5, k * 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return none
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.02 * h * w]
    if not keep:
        return none
    pts = cv2.findNonZero(np.isin(labels, keep).astype(np.uint8))
    rect = cv2.minAreaRect(pts)
    box = cv2.boxPoints(rect)
    edges = [(box[(i + 1) % 4] - box[i]) for i in range(4)]
    long_edge = max(edges, key=lambda e: float(np.hypot(*e)))
    tilt = np.degrees(np.arctan2(long_edge[1], long_edge[0]))
    tilt = (tilt + 45) % 90 - 45  # deviation from the nearest axis, clockwise on screen
    flags: list[str] = []
    if abs(tilt) < 0.25:
        tilt = 0.0
    if abs(tilt) > 8:  # too tilted to trust; fall back to a plain box
        x, y, bw, bh = cv2.boundingRect(pts)
        box = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], np.float32)
        tilt = 0.0
    m = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    rb = (m[:, :2] @ box.T).T + m[:, 2]
    xs, ys = np.sort(rb[:, 0]), np.sort(rb[:, 1])
    inset = 0.004 * max(h, w) + (2 if tilt else 0)
    x0, x1 = (xs[0] + xs[1]) / 2 + inset, (xs[2] + xs[3]) / 2 - inset
    y0, y1 = (ys[0] + ys[1]) / 2 + inset, (ys[2] + ys[3]) / 2 - inset
    crop = [float(np.clip(x0 / w, 0, 1)), float(np.clip(y0 / h, 0, 1)),
            float(np.clip(x1 / w, 0, 1)), float(np.clip(y1 / h, 0, 1))]
    cw, ch = crop[2] - crop[0], crop[3] - crop[1]
    if cw <= 0.05 or ch <= 0.05 or (cw > 0.975 and ch > 0.975 and tilt == 0.0):
        return none
    if cw * ch < 0.35:
        flags.append("big_crop")
    return round(float(tilt), 2), [round(c, 4) for c in crop], flags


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
