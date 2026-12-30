"""Album pages: one scan holding several prints, often with typed captions.

A page is split into its pictures without touching the scan: each picture is
stored as a region of the page (centre, size, tilt) and cut out on demand.

How pictures are found:
  * Patterned album paper (a regular dot or weave pattern) is recognised by the
    pattern itself: wherever the repeat is missing, something is lying on the page.
    This finds white-bordered prints and pale pictures reliably.
  * Plain album paper falls back to "anything that is not the page colour".
Caption strips are the thin leftovers; their text is read with Tesseract (if
installed) and attached to the nearest picture, preferring the one just above.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

DETECT_HEIGHT = 2600          # pages are analysed at about this height in pixels
_YEAR = re.compile(r"(?<!\d)(18[5-9]\d|19\d\d|20[0-2]\d)(?!\d)")


def _k(n: float) -> np.ndarray:
    n = max(3, int(n) | 1)
    return cv2.getStructuringElement(cv2.MORPH_RECT, (n, n))


def _lattice(lab: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Strength of the page's repeating pattern at every pixel, how clear the repeat is overall (>3 = clear),
    and its purity: the share of local fine detail that is the pattern (page ~0.35, photo texture ~0.2)."""
    b = lab[..., 2] - cv2.GaussianBlur(lab[..., 2], (0, 0), 8)
    spectrum = np.abs(np.fft.rfft(b, axis=1)).mean(axis=0)
    freqs = np.fft.rfftfreq(b.shape[1])
    sel = (freqs > 1 / 40) & (freqs < 1 / 8)
    f0 = float(freqs[sel][np.argmax(spectrum[sel])])
    peak = float(spectrum[sel].max() / (np.median(spectrum[sel]) + 1e-6))
    # album paper repeats down the page as well as across; blinds, fences and stripes repeat one way only
    down = np.abs(np.fft.rfft(b, axis=0)).mean(axis=1)
    fv = np.fft.rfftfreq(b.shape[0])
    sv = (fv > 1 / 40) & (fv < 1 / 8)
    peak = min(peak, float(down[sv].max() / (np.median(down[sv]) + 1e-6)))
    sig = 1.2 / f0
    x = np.arange(-int(3 * sig), int(3 * sig) + 1)
    g = np.exp(-x * x / (2 * sig * sig))
    kc = (g * np.cos(2 * np.pi * f0 * x)).astype(np.float32)[None, :]
    ks = (g * np.sin(2 * np.pi * f0 * x)).astype(np.float32)[None, :]
    kc -= kc.mean()
    rc, rs = cv2.filter2D(b, -1, kc / g.sum()), cv2.filter2D(b, -1, ks / g.sum())
    mag = np.sqrt(cv2.GaussianBlur(rc * rc + rs * rs, (0, 0), 10))
    return mag, peak, mag / (np.sqrt(cv2.GaussianBlur(b * b, (0, 0), 10)) + 1e-3)


def _plain_paper(sm: np.ndarray, rank: int = 0) -> np.ndarray | None:
    """Plain album paper (or scanner lid) found by its colour: the most common smooth colour in the scan.

    Returns a mask the size of `sm`, or None when no single plain colour covers a fair share of it.
    Works when prints run to the edge of the scan, where looking only at the border would not.
    rank 1, 2 give the next most common plain colours: on a black page of white-bordered prints the
    white of the prints can outweigh the paper.
    """
    h, w = sm.shape[:2]
    s = min(1.0, 480.0 / max(h, w))
    small = cv2.resize(sm, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else sm
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.int32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rough = cv2.GaussianBlur(np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 2)), (0, 0), 3)
    smooth = rough < 5.0
    if smooth.mean() < 0.08:
        return None
    q = (lab[..., 0] // 14) * 10000 + (lab[..., 1] // 8) * 100 + lab[..., 2] // 8
    vals, counts = np.unique(q[smooth], return_counts=True)
    chosen = []                                               # distinct plain colours, most common first
    for i in np.argsort(-counts):
        seed = (q == vals[i]) & smooth
        if seed.mean() < 0.025:
            break
        c = np.median(lab[seed], axis=0)
        if all(abs(c[0] - o[0]) > 30 or abs(c[1] - o[1]) > 9 or abs(c[2] - o[2]) > 11 for o in chosen):
            chosen.append(c)
        if len(chosen) > rank:
            break
    if len(chosen) <= rank:
        return None
    c = chosen[rank]
    tone = ((np.abs(lab[..., 0] - c[0]) <= 24) & (np.abs(lab[..., 1] - c[1]) <= 7)
            & (np.abs(lab[..., 2] - c[2]) <= 9))
    paper = tone & (rough < 9.0)
    # right beside a print the paper is not "smooth" (the edge is in the way) but it is still paper:
    # take every paper-coloured pixel joined to clearly plain paper, so narrow gaps between prints stay open
    n, joined = cv2.connectedComponents(tone.astype(np.uint8), connectivity=4)
    keep = np.unique(joined[paper])
    paper = np.isin(joined, keep[keep > 0])
    # a second plain colour that runs to the edge of the scan is background too: the scanner lid
    # beside the page, or the part of the glass the page did not cover
    hs, ws = paper.shape
    rest = ((rough < 3.0) & ~paper).astype(np.uint8)
    n, lab2, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(rest, cv2.MORPH_OPEN, _k(5)), 8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        edge = x == 0 or y == 0 or x + bw == ws or y + bh == hs
        if edge and area >= 0.03 * hs * ws:
            m = lab2 == i
            if lab[m].std(axis=0).max() < 6.0:
                paper |= cv2.dilate(m.astype(np.uint8), _k(5)) > 0
    return cv2.resize(paper.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0


def split_plain(img: np.ndarray) -> list[dict] | None:
    """Several separate prints lying on plain paper (a black album page, prints on the scanner glass).

    Returns the same list as split_page, or None when the scan is not clearly such a page: at least
    two clean rectangles must stand apart on the paper. Prints may be tilted.
    """
    h0, w0 = img.shape[:2]
    s = min(1.0, 800.0 / max(h0, w0))
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    if sm.dtype != np.uint8:
        sm = (sm >> 8).astype(np.uint8)
    for rank in range(3):                                     # the paper is the first plain colour that gives a page
        found = _prints_on(sm, _plain_paper(sm, rank), s)
        if found:
            return found[1]
    return None


def _prints_on(sm: np.ndarray, paper: np.ndarray | None, s: float):
    """(area covered, pictures) for the prints standing on this paper, or None when it is not a page."""
    if paper is None or not 0.05 <= paper.mean() <= 0.95:
        return None
    h, w = sm.shape[:2]
    k = max(3, round(0.012 * max(h, w)))
    closed = np.zeros((h, w), np.uint8)                       # everything that is not paper, holes filled in
    contours, _ = cv2.findContours(cv2.morphologyEx((~paper).astype(np.uint8), cv2.MORPH_OPEN, _k(3)),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(closed, contours, -1, 1, -1)

    def pieces(mask, opening):
        """(rectangle, area, looks like a print) for each separate piece of the mask."""
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_OPEN, _k(opening)), 8)
        out = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 0.004 * h * w:
                continue
            m = (lab[y:y + bh, x:x + bw] == i).astype(np.uint8)
            (cx, cy), (rw, rh), ra = cv2.minAreaRect(cv2.findNonZero(m))
            ang = (ra + 45) % 90 - 45
            if abs(ra - ang) > 1:
                rw, rh = rh, rw
            ok = area >= 0.012 * h * w and min(rw, rh) >= 0.07 * min(h, w) and area >= 0.8 * rw * rh
            rect = ((float(x + cx), float(y + cy)), (float(rw), float(rh)), float(ang)) if abs(ang) >= 1 \
                else ((x + bw / 2.0, y + bh / 2.0), (float(bw), float(bh)), 0.0)
            full = np.zeros((h, w), np.uint8)
            full[y:y + bh, x:x + bw] = m
            out.append((rect, float(area), ok, full))
        return out

    prints, lumps = [], []
    for rect, area, ok, m in pieces(closed, 2 * k):
        if ok:
            prints.append((rect, area))
            continue
        apart = [p for p in pieces(m, 5 * k) if p[2]]        # neighbours joined by tape, a shadow or a caption
        if len(apart) >= 1 and sum(p[1] for p in apart) >= 0.7 * area:
            prints += [(r, a) for r, a, _, _ in apart]
        else:
            lumps.append((rect, area))
    covered = sum(a for _, a in prints)
    sizes = sorted((a for _, a in prints), reverse=True)
    if len(prints) < 2 or covered < 0.8 * sum(a for _, a in lumps) or covered < 0.06 * h * w \
            or sizes[1] < 0.3 * sizes[0]:                     # one picture and a scrap beside it is not a page
        return None
    for rect, area in lumps:                                  # picture-sized but not a clean rectangle:
        if area >= 0.03 * h * w:                              # kept as a box so that nothing is lost
            x, y, bw, bh = cv2.boundingRect(cv2.boxPoints(rect))
            prints.append((((x + bw / 2, y + bh / 2), (bw, bh), 0.0), area))
    rects = [r for r, _ in prints]
    rects.sort(key=lambda r: (round(r[0][1] / (0.12 * h)), r[0][0]))
    pad = 0.008 * max(h, w)
    return covered, [{"region": [round(float(cx) / s, 1), round(float(cy) / s, 1), round(float(rw + pad) / s, 1),
                                 round(float(rh + pad) / s, 1), round(float(ang), 2)], "caption": ""}
                     for (cx, cy), (rw, rh), ang in rects]


def _on_page(sm: np.ndarray, face_boxes=()) -> tuple[np.ndarray, bool]:
    """Mask of everything lying on the album page (prints and caption strips). Second value: patterned paper?"""
    h, w = sm.shape[:2]
    u = w / 1858.0
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB).astype(np.float32)
    bl = cv2.GaussianBlur(lab, (0, 0), 4)
    mag, peak, purity = _lattice(lab)
    patterned = peak >= 3.0
    if patterned:
        top = float(np.percentile(mag, 90)) + 1e-6
        t, _ = cv2.threshold(np.clip(mag / top * 255, 0, 255).astype(np.uint8), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = t / 255 * top
        # faintly printed stretches of page count too, as long as they join clearly patterned page
        weak = ((mag >= thr * 0.8) | ((mag >= thr * 0.4) & (purity >= 0.27))).astype(np.uint8)
        n, lab_w = cv2.connectedComponents(weak, connectivity=8)
        strong_ids = np.unique(lab_w[mag >= thr * 0.8])
        dotted = np.isin(lab_w, strong_ids[strong_ids > 0])
        sel = dotted & (bl[..., 0] > np.percentile(bl[..., 0], 40))
        paper = np.median(bl[sel], axis=0) if sel.sum() > 500 else np.array([245, 128, 132], np.float32)
        papery = (bl[..., 0] > paper[0] - 22) & (np.abs(bl[..., 1] - paper[1]) < 6) & (np.abs(bl[..., 2] - paper[2]) < 12)
        # strongly printed bands of the same pattern (darker, more coloured) are page too
        strong = (mag > thr * 1.5) & (np.abs(bl[..., 1] - paper[1]) > 3.5) & (bl[..., 2] > paper[2] + 6) & (bl[..., 0] > 140)
        page = (dotted & papery) | (cv2.dilate(strong.astype(np.uint8), _k(9)) > 0)
    else:
        page = _plain_paper(sm)
    if page is None:
        t = max(6, round(min(h, w) * 0.02))
        ring = np.concatenate([bl[:t].reshape(-1, 3), bl[-t:].reshape(-1, 3), bl[:, :t].reshape(-1, 3), bl[:, -t:].reshape(-1, 3)])
        paper = np.median(ring, axis=0)
        spread = np.maximum(np.percentile(np.abs(ring - paper), 80, axis=0), [4, 2, 2])
        page = (np.abs(bl - paper) <= spread * 2.2 + [4, 2, 2]).all(axis=2)
    if patterned and page.mean() < 0.06:
        patterned = False                       # a repeating texture inside one picture, not album paper
    fg = (~page).astype(np.uint8)
    for x0, y0, x1, y1 in face_boxes:          # a face is never album paper: holds pale portraits together
        px, py = (x1 - x0) * 0.25, (y1 - y0) * 0.25
        fg[int(max(0, y0 - py)):int(y1 + py), int(max(0, x0 - px)):int(x1 + px)] = 1
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _k(31 * u))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, _k(15 * u))
    # patches of "page" completely surrounded by a print are texture in the picture, not page
    n, holes, stats, _ = cv2.connectedComponentsWithStats((fg == 0).astype(np.uint8), 4)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if x > 0 and y > 0 and x + bw < w and y + bh < h and area < 0.02 * h * w:
            fg[holes == i] = 1
    return fg, patterned


def _cut(mask: np.ndarray, x0: int, y0: int, min_w: int, min_h: int, jump: int, depth: int = 0) -> list[tuple[int, int, np.ndarray]]:
    """Split a blob made of several touching or overlapping prints into single prints.

    Prints are rectangles, so wherever the blob's outline steps sideways (one
    print ends, a wider or shifted one begins) there is a boundary. Cut there,
    then look at each part again from the other direction.
    Returns [(x offset, y offset, part mask)].
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    ya, yb, xa, xb = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    mask, x0, y0 = mask[ya:yb, xa:xb], x0 + xa, y0 + ya
    h, w = mask.shape
    if w < min_w or h < min_h:
        return []
    if depth >= 4:
        return [(x0, y0, mask)]
    for axis in (0, 1):                                   # 0: cut across rows, 1: cut across columns
        m = mask if axis == 0 else mask.T
        n, span = m.shape
        any_ = m.any(axis=1)
        first = np.where(any_, m.argmax(axis=1), 0).astype(np.float32)
        last = np.where(any_, span - m[:, ::-1].argmax(axis=1), 0).astype(np.float32)
        k = max(5, (min(min_w, min_h) // 6) | 1)
        fs = cv2.medianBlur(first.reshape(-1, 1), 5).ravel() if n >= 5 else first
        ls = cv2.medianBlur(last.reshape(-1, 1), 5).ravel() if n >= 5 else last
        # compare the outline a little above and a little below each line
        step = np.zeros(n)
        if n > 2 * k:
            step[k:n - k] = np.abs(fs[2 * k:] - fs[:n - 2 * k]) + np.abs(ls[2 * k:] - ls[:n - 2 * k])
        cuts, i = [], 0
        while i < n:
            if step[i] > jump:
                j = i
                while j < n and step[j] > jump:
                    j += 1
                cuts.append(int(i + np.argmax(step[i:j])))
                i = j
            else:
                i += 1
        if cuts:
            edges = [0] + cuts + [n]
            min_len = min_h if axis == 0 else min_w
            # each band: [start, end, typical left edge, typical right edge]
            bands = [[a, b, float(np.median(first[a:b][any_[a:b]])) if any_[a:b].any() else 0.0,
                      float(np.median(last[a:b][any_[a:b]])) if any_[a:b].any() else 0.0]
                     for a, b in zip(edges[:-1], edges[1:])]
            bands = [bd for bd in bands if bd[1] - bd[0] >= min_len // 3]      # torn edges and small bumps
            merged: list[list[float]] = []
            for bd in bands:
                if merged and abs(bd[2] - merged[-1][2]) + abs(bd[3] - merged[-1][3]) < jump:
                    la, lb = merged[-1][1] - merged[-1][0], bd[1] - bd[0]     # same print continuing past a bump
                    merged[-1] = [merged[-1][0], bd[1], (merged[-1][2] * la + bd[2] * lb) / (la + lb),
                                  (merged[-1][3] * la + bd[3] * lb) / (la + lb)]
                else:
                    merged.append(list(bd))
            if len(merged) == 1 and merged[0][1] - merged[0][0] > 0.9 * n:
                continue                                                      # only bumps: nothing to cut this way
            parts = []
            for a, b, lo, hi in merged:
                sub = np.zeros_like(m)
                a, b, lo, hi = int(a), int(b), int(max(0, lo - 2)), int(hi + 2)
                sub[a:b, lo:hi] = m[a:b, lo:hi]
                sub = sub if axis == 0 else sub.T
                parts += _cut(np.ascontiguousarray(sub), x0, y0, min_w, min_h, jump, depth + 1)
            return parts
    return [(x0, y0, mask)]


def _prints_mask(fg: np.ndarray) -> np.ndarray:
    """Only what is thicker than a caption strip in both directions: the prints themselves."""
    return cv2.morphologyEx(fg, cv2.MORPH_OPEN, _k(110 * fg.shape[1] / 1858.0))


def _pictures(solid: np.ndarray, sm: np.ndarray) -> list[tuple]:
    """Rotated rectangles ((cx, cy), (w, h), angle) of the prints in the mask."""
    h, w = solid.shape
    u = w / 1858.0
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    out = []
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 0.012 * h * w:
            continue
        comp = (labels == i).astype(np.uint8)
        whole = cv2.minAreaRect(cv2.findNonZero(comp))
        if stats[i, cv2.CC_STAT_AREA] >= 0.9 * whole[1][0] * whole[1][1]:
            parts = [(0, 0, comp)]                                  # already one clean rectangle
        else:
            parts = []
            # prints joined only by a narrow bridge (page margin, a strip of tape) come apart when thinned
            wide = cv2.morphologyEx(comp, cv2.MORPH_OPEN, _k(200 * u))
            m, sub, st, _ = cv2.connectedComponentsWithStats(wide, 8)
            ok = [j for j in range(1, m) if st[j, cv2.CC_STAT_AREA] >= 0.012 * h * w]
            if len(ok) >= 2 and sum(st[j, cv2.CC_STAT_AREA] for j in ok) >= 0.8 * stats[i, cv2.CC_STAT_AREA]:
                solid_ok = True
                for j in ok:
                    one = (sub == j).astype(np.uint8)
                    r = cv2.minAreaRect(cv2.findNonZero(one))
                    solid_ok &= st[j, cv2.CC_STAT_AREA] >= 0.88 * r[1][0] * r[1][1]
                    parts.append((0, 0, one))
                if not solid_ok:
                    parts = []
            if not parts:
                parts = _cut(comp, 0, 0, int(0.11 * w), int(0.075 * h), int(0.035 * w))
        found = []
        for px, py, part in parts:
            part = cv2.morphologyEx(part, cv2.MORPH_OPEN, _k(60 * u))
            pts = cv2.findNonZero(part)
            if pts is None:
                continue
            bx, by, bw, bh = cv2.boundingRect(pts)
            if bw < 0.11 * w or bh < 0.075 * h or part.sum() < 0.012 * h * w:
                continue
            rect = cv2.minAreaRect(pts)
            fill = part.sum() / (rect[1][0] * rect[1][1] + 1)
            ang = (rect[2] + 45) % 90 - 45
            if fill < 0.9 or abs(ang) > 6 or abs(ang) < 0.3:
                rect = ((px + bx + bw / 2, py + by + bh / 2), (bw, bh), 0.0)
            else:                                                   # same rectangle, described upright
                (cx, cy), (rw, rh), ra = rect
                if abs(ra - ang) > 1:
                    rw, rh = rh, rw
                rect = ((px + cx, py + cy), (rw, rh), float(ang))
            patch = gray[py + by:py + by + bh, px + bx:px + bx + bw]
            if patch.size and float(np.percentile(patch, 20)) < 215:       # real pictures have some tone
                found.append(rect)
        if len(parts) > 1 and len(found) < 2:
            # the "cut" only separated a torn corner or a pale area: it is one print after all
            x, y, bw, bh = cv2.boundingRect(cv2.findNonZero(comp))
            found = [((x + bw / 2, y + bh / 2), (bw, bh), 0.0)]
        out += found
    out.sort(key=lambda r: (round(r[0][1] / (0.12 * h)), r[0][0]))         # reading order
    return out


def _text_boxes(sm: np.ndarray, fg: np.ndarray, prints: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Where typed or printed text sits on light paper lying on the page (caption strips, print margins)."""
    if not shutil.which("tesseract"):
        return []
    h, w = fg.shape
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    clean = gray.copy()
    clean[fg == 0] = 255                                      # the patterned page reads as gibberish: blank it
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.png"
        cv2.imwrite(str(f), clean)
        try:
            r = subprocess.run(["tesseract", str(f), "stdout", "--psm", "11", "tsv"], capture_output=True, text=True, timeout=120)
        except Exception:
            return []
    marks = np.zeros((h, w), np.uint8)
    for row in r.stdout.splitlines()[1:]:
        c = row.split("\t")
        if len(c) < 12:
            continue
        try:
            x, y, bw, bh, conf = int(c[6]), int(c[7]), int(c[8]), int(c[9]), float(c[10])
        except ValueError:
            continue
        word = c[11].strip()
        if conf < 60 or sum(ch.isalnum() for ch in word) < 2 or not (0.006 * h < bh < 0.03 * h) or bw > 0.4 * w:
            continue
        around = gray[max(0, y - bh // 2):y + bh + bh // 2, max(0, x - bh):x + bw + bh]
        if float(np.median(around)) < 175:                    # text inside a picture (a sign, a shirt) is not a caption
            continue
        marks[max(0, y - bh // 2):y + bh + bh // 2, max(0, x - 2 * bh):x + bw + 2 * bh] = 1
    boxes = []
    paper = (fg > 0) & (prints == 0) & (cv2.GaussianBlur(gray, (0, 0), 3) > 165)   # strip paper, not a print's margin
    n, _, stats, _ = cv2.connectedComponentsWithStats(marks, 8)
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        x0, x1 = int(x), int(x + bw)
        # the words found may be only part of the line: follow the light paper strip sideways
        cols = paper[y:y + bh].mean(axis=0) >= 0.7
        limit = int(0.3 * w)
        while x0 > 0 and x - x0 < limit and cols[x0 - 1]:
            x0 -= 1
        while x1 < w and x1 - (x + bw) < limit and cols[x1]:
            x1 += 1
        boxes.append([x0, int(y), x1, int(y + bh)])
    merged = True
    while merged:                                             # pieces of one line (split by tape or a smudge) rejoin
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                oy = min(a[3], b[3]) - max(a[1], b[1])
                gap = max(a[0], b[0]) - min(a[2], b[2])
                if oy > 0.5 * min(a[3] - a[1], b[3] - b[1]) and gap < 2.5 * min(a[3] - a[1], b[3] - b[1]):
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(b) for b in boxes]


def _trim_captions(rects: list[tuple], text: list[tuple[int, int, int, int]]) -> list[tuple]:
    """A caption strip stuck to the top or bottom of a print is not part of the picture: leave it out."""
    out = []
    for (cx, cy), (rw, rh), ang in rects:
        top, bottom = cy - rh / 2, cy + rh / 2
        left, right = cx - rw / 2, cx + rw / 2
        for x0, y0, x1, y1 in text:
            if min(x1, right) - max(x0, left) < 0.5 * (x1 - x0):
                continue
            mid = (y0 + y1) / 2
            if bottom - 0.14 * rh < mid < bottom + 2:
                bottom = min(bottom, y0 - 4)
            elif top - 2 < mid < top + 0.14 * rh:
                top = max(top, y1 + 4)
        out.append(((cx, (top + bottom) / 2), (rw, max(8.0, bottom - top)), ang))
    return out


def _ocr(img: np.ndarray) -> str:
    if not shutil.which("tesseract") or img.size == 0:
        return ""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.dtype != np.uint8:
        gray = (gray >> 8).astype(np.uint8)
    scale = 60 / max(12.0, gray.shape[0] / 2.2)                # aim for readable letter height
    if scale > 1.15 or scale < 0.6:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    gray = cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=int(np.percentile(gray, 90)))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "c.png"
        cv2.imwrite(str(f), gray)
        try:
            r = subprocess.run(["tesseract", str(f), "stdout", "--psm", "6", "tsv"], capture_output=True, text=True, timeout=30)
        except Exception:
            return ""
    lines: dict[tuple, list[tuple[str, float]]] = {}
    for row in r.stdout.splitlines()[1:]:
        c = row.split("\t")
        if len(c) < 12 or not c[11].strip():
            continue
        try:
            conf = float(c[10])
        except ValueError:
            continue
        if conf >= 0:
            lines.setdefault((c[2], c[3], c[4]), []).append((c[11].strip(), conf))
    keep = []
    for words in lines.values():
        good = [w for w, c in words if c >= 15]
        solid = [w for w, c in words if c >= 70 and sum(ch.isalnum() for ch in w) >= 3]
        mean = sum(c for _, c in words) / len(words)
        if not solid or mean < 55:                       # page pattern and photo edges read as gibberish
            continue
        line = re.sub(r"[|\\_~`^]+", " ", " ".join(good))
        line = re.sub(r"(?<=\d)%|%(?=\d)", "4", line)       # this typewriter's 4 reads as %
        line = re.sub(r"(?<=\d{4})\+", "", line)
        keep.append(re.sub(r"\s+", " ", line).strip(" .,-"))
    return " / ".join(k for k in keep if k)


def _assign(rects: list[tuple], texts: list[tuple[tuple, str]], h: int, w: int) -> list[str]:
    """Attach each caption to a picture: the one directly above it if any, else beside, else below."""
    boxes = [cv2.boundingRect(cv2.boxPoints(r).astype(np.int32)) for r in rects]
    got: list[list[tuple]] = [[] for _ in rects]
    for (x0, y0, x1, y1), text in texts:
        best, best_d = None, 0.14 * h
        for i, (bx, by, bw, bh) in enumerate(boxes):
            ox = min(x1, bx + bw) - max(x0, bx)                 # horizontal overlap
            oy = min(y1, by + bh) - max(y0, by)                 # vertical overlap
            cands = []
            if ox > 0.5 * (x1 - x0) and oy > 0.5 * (y1 - y0):
                cands.append(0.0)                               # typed on the print's own margin or strip
            if ox > 0.3 * min(x1 - x0, bw):
                cands.append(max(0, y0 - (by + bh)) if y0 >= by + bh / 2 else 2.5 * max(0, by - y1) + 0.02 * h)
            if oy > 0.3 * min(y1 - y0, bh):
                cands.append(1.5 * max(0, bx - x1, x0 - (bx + bw)) + 0.01 * h)
            if cands and min(cands) < best_d:
                best, best_d = i, min(cands)
        if best is not None:
            got[best].append((y0, x0, text))
    return [" / ".join(t for _, _, t in sorted(g)) for g in got]


def caption_year(caption: str) -> int | None:
    years = [int(y) for y in _YEAR.findall(caption or "")]
    return years[0] if years else None


def looks_patterned(img: np.ndarray) -> bool:
    """Does this scan show patterned album paper? Needs the full scan: the pattern is too fine for a small copy."""
    s = min(1.0, DETECT_HEIGHT / max(img.shape[:2]))
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 0.98 else img
    if sm.dtype != np.uint8:
        sm = (sm >> 8).astype(np.uint8)
    b = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)[..., 2].astype(np.float32)
    b -= cv2.GaussianBlur(b, (0, 0), 8)
    peaks = []
    for axis in (1, 0):
        spec = np.abs(np.fft.rfft(b, axis=axis)).mean(axis=1 - axis)
        f = np.fft.rfftfreq(b.shape[axis])
        sel = (f > 1 / 40) & (f < 1 / 8)
        peaks.append(float(spec[sel].max() / (np.median(spec[sel]) + 1e-6)))
    return min(peaks) >= 3.0


def split_page(img: np.ndarray, face_boxes_fn=None, read_captions: bool = True) -> list[dict] | None:
    """Find the pictures on an album page.

    Returns None when the scan is a single picture. Otherwise a list of
    {"region": [cx, cy, w, h, angle] in pixels of `img`, "caption": str}.
    """
    H, W = img.shape[:2]
    s = min(1.0, DETECT_HEIGHT / max(H, W))
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 0.98 else img
    if sm.dtype != np.uint8:
        sm = (sm >> 8).astype(np.uint8)
    s = sm.shape[0] / H
    faces = face_boxes_fn(sm) if face_boxes_fn else ()
    fg, patterned = _on_page(sm, faces)
    if not patterned:
        return split_plain(img)
    prints = _prints_mask(fg)
    rects = _pictures(prints, sm)
    text = _text_boxes(sm, fg, prints) if read_captions else []
    rects = _trim_captions(rects, text)
    h, w = sm.shape[:2]
    covered = sum(r[1][0] * r[1][1] for r in rects) / (h * w)
    if len(rects) < 2 and not (patterned and len(rects) == 1 and covered < 0.6):
        return None
    if not patterned and (len(rects) < 2 or fg.mean() > 0.8):
        return None                                           # plain background: be sure before splitting
    texts = []
    for (x0, y0, x1, y1) in text:
        crop = img[int(y0 / s):int(y1 / s) + 1, int(x0 / s):int(x1 / s) + 1].copy()
        if crop.dtype != np.uint8:
            crop = (crop >> 8).astype(np.uint8)
        keep = cv2.resize(fg[y0:y1 + 1, x0:x1 + 1], (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
        crop[keep == 0] = 255                                  # page pattern beside the strip reads as gibberish
        t = _ocr(crop)
        if t:
            texts.append(((x0, y0, x1, y1), t))
    captions = _assign(rects, texts, h, w) if texts else [""] * len(rects)
    return [{"region": [round(cx / s, 1), round(cy / s, 1), round(rw / s, 1), round(rh / s, 1), round(float(ang), 2)],
             "caption": cap} for ((cx, cy), (rw, rh), ang), cap in zip(rects, captions)]


def uncovered(img: np.ndarray, regions: list[list[float]]) -> list[list[float]]:
    """Print-sized things on an album page that no picture box covers: possible missed photos.

    Returns boxes as [x0, y0, x1, y1] fractions of the page. Caption strips are too thin to count.
    """
    H, W = img.shape[:2]
    s = min(1.0, DETECT_HEIGHT / max(H, W))
    sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 0.98 else img
    if sm.dtype != np.uint8:
        sm = (sm >> 8).astype(np.uint8)
    h, w = sm.shape[:2]
    fg, patterned = _on_page(sm)
    if fg.mean() > 0.85:
        return []                                  # no album paper to tell pictures from: nothing to say
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    left = _prints_mask(fg).copy()
    for cx, cy, rw, rh, ang in regions:
        box = cv2.boxPoints(((cx * w / W, cy * h / H), (rw * w / W + 0.02 * w, rh * h / H + 0.02 * w), ang))
        cv2.fillConvexPoly(left, np.round(box).astype(np.int32), 0)
    left = cv2.morphologyEx(left, cv2.MORPH_OPEN, _k(60 * w / 1858.0))
    n, _, stats, _ = cv2.connectedComponentsWithStats(left, 8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if patterned and (gray[y:y + bh, x:x + bw] > 200).mean() > 0.6:
            continue                               # mostly white: a typed caption strip, not a photo
        if min(bw, bh) >= 0.07 * w and area >= 0.012 * h * w:
            out.append([round(x / w, 4), round(y / h, 4), round((x + bw) / w, 4), round((y + bh) / h, 4)])
    return out


def extract_region(img: np.ndarray, region: list[float], pad: float = 0.0) -> np.ndarray:
    """Cut one picture out of the page, upright."""
    cx, cy, rw, rh, ang = region
    rw, rh = rw * (1 + pad), rh * (1 + pad)
    m = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    m[0, 2] += rw / 2 - cx
    m[1, 2] += rh / 2 - cy
    return cv2.warpAffine(img, m, (max(8, int(round(rw))), max(8, int(round(rh)))),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
