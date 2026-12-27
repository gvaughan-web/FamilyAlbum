"""Tests that need no face models: run with `pytest`."""
import hashlib

import cv2
import numpy as np

from family_archive.analyze import analyze, year_from_path
from family_archive.export import export
from family_archive.imaging import (apply_geometry, apply_recipe, detect_crop, enhance,
                                    recipe_flip, recipe_rotate)
from family_archive.project import Project, blank_recipe


def _scan(tilt=2.0, bg=(240, 240, 240)):
    rng = np.random.default_rng(1)
    photo = rng.integers(40, 200, (300, 450, 3), dtype=np.uint8)
    photo = cv2.GaussianBlur(photo, (0, 0), 6)
    for k, colour in enumerate([(30, 40, 200), (40, 190, 60), (210, 120, 30), (20, 20, 20), (235, 235, 235)]):
        photo[40:260, 20 + k * 85:90 + k * 85] = colour          # colourful, with true black and white
    canvas = np.full((420, 570, 3), bg, np.uint8)
    canvas[60:360, 60:510] = photo
    m = cv2.getRotationMatrix2D((285, 210), tilt, 1)
    return cv2.warpAffine(canvas, m, (570, 420), borderValue=bg)


def test_crop_and_straighten():
    angle, crop, _ = detect_crop(_scan(tilt=2.0))
    assert abs(angle + 2.0) < 0.4
    assert abs(crop[0] - 60 / 570) < 0.03 and abs(crop[3] - 360 / 420) < 0.03
    out = apply_geometry(_scan(tilt=2.0), {**blank_recipe(), "angle": angle, "crop": crop})
    assert out.min() < 235 and (out > 235).all(axis=2).mean() < 0.01   # border gone


def test_no_border_means_no_crop():
    img = np.random.default_rng(2).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    assert detect_crop(img)[1] == [0.0, 0.0, 1.0, 1.0]


def test_recipe_turns_round_trip():
    r = {**blank_recipe(), "crop": [0.1, 0.2, 0.7, 0.9], "angle": 1.5}
    t = r
    for _ in range(4):
        t = recipe_rotate(t)
    assert t == r
    assert recipe_rotate(recipe_rotate(r, True), False) == r
    assert recipe_flip(recipe_flip(r)) == r
    img = _scan()
    a = apply_geometry(img, recipe_rotate({**blank_recipe(), "crop": [0.1, 0.2, 0.7, 0.9]}))
    b = cv2.rotate(apply_geometry(img, {**blank_recipe(), "crop": [0.1, 0.2, 0.7, 0.9]}), cv2.ROTATE_90_CLOCKWISE)
    assert a.shape == b.shape and np.abs(a.astype(int) - b).mean() < 1


def test_enhance_keeps_depth_and_fixes_fade():
    img = _scan()[60:360, 60:510]
    faded = (img.astype(np.float32) * np.array([0.5, 0.6, 0.8]) + 40).astype(np.uint8)
    out = enhance(faded, {"strength": 1.0, "color": True, "contrast": True})
    means = out.reshape(-1, 3).mean(axis=0)
    assert means.max() - means.min() < 12          # colour cast removed
    assert enhance(faded, {"strength": 0}) is faded
    wide = faded.astype(np.uint16) * 257
    assert enhance(wide, {"strength": 0.8}).dtype == np.uint16


def test_year_from_path():
    assert year_from_path("Slides/1974 Cornwall/img001.tif") == 1974
    assert year_from_path("Box 3/scan_20261226_0001.jpg") is None
    assert year_from_path("Box 3/Xmas 1988.jpg") == 1988


def test_originals_never_change(tmp_path):
    src = tmp_path / "scans" / "1968 Wedding"
    src.mkdir(parents=True)
    cv2.imwrite(str(src / "a.jpg"), _scan())
    cv2.imwrite(str(src / "b.tif"), _scan(bg=(5, 5, 5)).astype(np.uint16) * 257)
    before = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in src.iterdir()}
    proj = Project.create(tmp_path / "proj", tmp_path / "scans")
    assert analyze(proj, use_faces=False, progress=lambda *_: None)["new"] == 2
    for it in proj.items():
        assert it["status"] == "pending" and it["year_hint"] == 1968
        it["status"] = "approved"
        proj.put(it)
    c = export(proj, fmt="tiff", progress=lambda *_: None)
    assert c["written"] == 2
    out = proj.output / "1960s" / "1968" / "1968_b.tif"
    assert cv2.imread(str(out), cv2.IMREAD_UNCHANGED).dtype == np.uint16
    assert export(proj, fmt="tiff", progress=lambda *_: None)["unchanged"] == 2
    assert before == {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in src.iterdir()}
    assert apply_recipe(_scan(), proj.items()[0]["recipe"]).shape[0] < 420


def test_picture_in_corner_of_backlight():
    """A slide sitting off-centre on a light source: uneven bright background on two sides only."""
    rng = np.random.default_rng(5)
    h, w = 600, 900
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (np.array([230, 222, 192]) + np.linspace(0, 1, w)[None, :, None] * np.array([8, 14, 12])).astype(np.uint8)
    img[:10] = 40                                            # holder edge
    grain = cv2.GaussianBlur(rng.normal(0, 25, (h - 90, w - 240, 3)).astype(np.float32), (0, 0), 2) * 3
    img[90:, 240:] = np.clip(grain + np.array([80, 110, 120]), 0, 255).astype(np.uint8)
    angle, crop, _ = detect_crop(img)
    assert angle == 0.0
    assert abs(crop[0] - 240 / w) < 0.02 and abs(crop[1] - 90 / h) < 0.02 and crop[2:] == [1.0, 1.0]


def test_white_sky_is_not_cropped():
    rng = np.random.default_rng(6)
    h, w = 600, 900
    grain = cv2.GaussianBlur(rng.normal(0, 25, (h, w, 3)).astype(np.float32), (0, 0), 2) * 3
    img = np.clip(grain + np.array([70, 110, 90]), 0, 255).astype(np.uint8)
    horizon = (180 + 40 * np.sin(np.arange(w) / 60)).astype(int)
    for x in range(w):
        img[:horizon[x], x] = 252
    assert detect_crop(img)[1] == [0.0, 0.0, 1.0, 1.0]


def _grain(h, w, base, seed):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(0, 25, (h, w, 3)).astype(np.float32), (0, 0), 2) * 3
    return np.clip(g + np.array(base), 0, 255).astype(np.uint8)


def test_black_bars_beside_a_small_format_slide():
    h, w = 600, 900
    img = np.full((h, w, 3), (3, 4, 12), np.uint8)
    img[:, 150:720] = _grain(h, 570, (90, 120, 110), 7)
    angle, crop, _ = detect_crop(img)
    assert angle == 0.0 and crop[1] == 0.0 and crop[3] == 1.0
    assert abs(crop[0] - 150 / w) < 0.02 and abs(crop[2] - 720 / w) < 0.02


def test_backlight_with_holder_rim_and_dark_picture_edge():
    """Light on three sides, a mixed dark/bright holder rim at the top, deep shadow inside the picture."""
    h, w = 600, 900
    img = np.full((h, w, 3), (232, 224, 198), np.uint8)
    img[:6] = 30
    img[6:14, 80:260] = 60
    img[6:14, 520:760] = 60
    pic = _grain(h - 80, w - 250, (60, 90, 80), 8)
    pic[:, :90] = _grain(h - 80, 90, (10, 14, 12), 9)   # a tree trunk in deep shadow at the picture's edge
    pic[200:420, 300:520] = 6                          # and a featureless black shadow inside it
    img[80:, 140:w - 110] = pic
    angle, crop, _ = detect_crop(img)
    assert angle == 0.0
    assert abs(crop[0] - 140 / w) < 0.02 and abs(crop[1] - 80 / h) < 0.02
    assert abs(crop[2] - (w - 110) / w) < 0.02 and crop[3] == 1.0
