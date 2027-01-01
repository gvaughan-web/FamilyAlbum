"""Tests that need no face models: run with `pytest`."""
import hashlib
import json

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
    c = export(proj, fmt="tiff", layout="date", progress=lambda *_: None)
    assert c["written"] == 2
    out = proj.output / "1960s" / "1968" / "1968_b.tif"
    assert cv2.imread(str(out), cv2.IMREAD_UNCHANGED).dtype == np.uint16
    assert export(proj, fmt="tiff", layout="date", progress=lambda *_: None)["unchanged"] == 2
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


def _album_page():
    """A patterned album page (regular faint dots) holding three prints, one with a white border."""
    h, w = 2000, 1500
    page = np.full((h, w, 3), (236, 247, 250), np.uint8)             # cream paper (BGR)
    for y in range(8, h, 20):
        for x in range(8 + (y // 20 % 2) * 8, w, 17):
            cv2.circle(page, (x, y), 4, (205, 232, 244), -1)          # slightly yellower dots
    page = cv2.GaussianBlur(page, (0, 0), 1.2)
    boxes = [(200, 120, 1100, 900), (120, 1150, 700, 1750), (860, 1200, 1400, 1700)]
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        if k == 1:
            page[y0:y1, x0:x1] = 252                                  # white print border
            x0, y0, x1, y1 = x0 + 30, y0 + 30, x1 - 30, y1 - 30
        page[y0:y1, x0:x1] = _grain(y1 - y0, x1 - x0, (90, 110, 120), 20 + k)
    return page, boxes


def test_album_page_is_split_into_its_prints():
    from family_archive.pages import extract_region, looks_patterned, split_page
    page, boxes = _album_page()
    assert looks_patterned(page)
    assert not looks_patterned(_grain(1200, 1600, (90, 110, 120), 3))  # an ordinary picture is left alone
    parts = split_page(page, read_captions=False)
    assert parts is not None and len(parts) == 3
    for part, (x0, y0, x1, y1) in zip(parts, boxes):
        cx, cy, rw, rh, _ = part["region"]
        assert abs(cx - (x0 + x1) / 2) < 30 and abs(cy - (y0 + y1) / 2) < 30
        assert abs(rw - (x1 - x0)) < 60 and abs(rh - (y1 - y0)) < 60
        assert extract_region(page, part["region"]).shape[0] > 400


def test_album_page_items_and_export(tmp_path):
    src = tmp_path / "scans" / "1955 Album"
    src.mkdir(parents=True)
    page, _ = _album_page()
    cv2.imwrite(str(src / "page1.png"), page)
    proj = Project.create(tmp_path / "proj", tmp_path / "scans")
    c = analyze(proj, use_faces=False, progress=lambda *_: None)
    assert c["pages"] == 1 and c["new"] == 3
    items = proj.items()
    assert [i.get("kind") for i in items] == ["page", "part", "part", "part"]
    assert items[0]["status"] == "excluded" and all(i["status"] == "pending" for i in items[1:])
    for it in items[1:]:
        it["status"] = "approved"
        proj.put(it)
    assert export(proj, layout="date", progress=lambda *_: None)["written"] == 3
    assert sorted(p.name for p in (proj.output / "1950s" / "1955").iterdir()) == [
        "1955_page1_01.jpg", "1955_page1_02.jpg", "1955_page1_03.jpg"]
    assert analyze(proj, use_faces=False, progress=lambda *_: None)["skipped"] == 1   # nothing redone


def test_learning_from_corrections(tmp_path):
    from family_archive.learning import apply_prefs, correction_report, describe, learn
    src = tmp_path / "scans"
    src.mkdir()
    for k in range(8):
        cv2.imwrite(str(src / f"s{k}.jpg"), _scan(tilt=0.0))
    proj = Project.create(tmp_path / "proj", src)
    analyze(proj, use_faces=False, progress=lambda *_: None)
    items = proj.items()
    assert "enhance" not in learn(proj)                       # nothing approved yet
    for it in items[:6]:                                      # six times: weaker enhancement, crop 1% tighter
        it["recipe"] = {**it["recipe"], "enhance": {"strength": 0.5, "color": True, "contrast": False}}
        c = it["proposed"]["crop"]
        it["recipe"]["crop"] = [c[0] + 0.01, c[1] + 0.01, c[2] - 0.01, c[3] - 0.01]
        it["status"] = "approved"
        it["note"] = "too strong"
        proj.put(it)
    prefs = learn(proj)
    assert prefs["enhance"] == {"strength": 0.5, "color": True, "contrast": False}
    assert abs(prefs["crop_inset"] - 0.01) < 0.001
    assert "50%" in describe(prefs) and "tighter" in describe(prefs)
    before = proj.items()[7]
    assert before["status"] == "pending" and before["recipe"]["enhance"]["strength"] == 0.8
    c = analyze(proj, use_faces=False, progress=lambda *_: None)     # unreviewed pictures pick the preferences up
    after = proj.items()[7]
    assert c["improved"] == 2 and after["recipe"]["enhance"]["strength"] == 0.5
    assert abs(after["recipe"]["crop"][0] - (before["recipe"]["crop"][0] + 0.01)) < 0.001
    assert proj.items()[0]["status"] == "approved"                   # your decisions are untouched
    assert apply_prefs(blank_recipe(), prefs)["crop"] == [0.0, 0.0, 1.0, 1.0]   # nothing cropped, nothing trimmed
    out, n = correction_report(proj)
    import zipfile
    names = zipfile.ZipFile(out).namelist()
    assert n == 6 and "corrections.json" in names and sum(x.startswith("pictures/") for x in names) == 6


def test_page_review_missed_pictures_recheck_and_kept_reviews(tmp_path):
    """The Album pages screen: a print left out of the split is flagged, boxes you leave alone keep
    their review when the split is saved, and re-checking never touches what you worked on."""
    from family_archive.pages import uncovered
    from family_archive.web import create_app
    src = tmp_path / "scans"
    src.mkdir()
    page, boxes = _album_page()
    cv2.imwrite(str(src / "page1.png"), page)
    cv2.imwrite(str(src / "slide.jpg"), _scan(tilt=0.0))
    region = lambda b: [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1], 0.0]
    assert uncovered(page, [region(b) for b in boxes]) == []
    missed = uncovered(page, [region(b) for b in boxes[:2]])          # third print in no box
    assert len(missed) == 1 and abs(missed[0][0] - 860 / 1500) < 0.03 and abs(missed[0][3] - 1700 / 2000) < 0.03

    proj = Project.create(tmp_path / "proj", src)
    analyze(proj, use_faces=False, progress=lambda *_: None)
    client = create_app(proj).test_client()
    pg = client.get("/api/pages").get_json()
    assert len(pg) == 1 and len(pg[0]["parts"]) == 3 and pg[0]["missed"] == [] and not pg[0]["checked"]
    first = proj.get(pg[0]["parts"][0]["id"])
    first.update(status="approved", note="mine")
    proj.put(first)

    # re-check: the slide is proposed again, the page is left alone because one of its pictures is reviewed
    c = analyze(proj, use_faces=False, progress=lambda *_: None, recheck=True)
    assert c["improved"] == 1 and c["skipped"] == 1 and proj.get(first["id"])["status"] == "approved"

    # save the split with box 1 untouched, box 2 dropped and box 3 moved: 1 keeps its review, a print is now missed
    b = [p["box"] for p in pg[0]["parts"]]
    moved = [b[2][0] + 0.02, b[2][1], b[2][2], b[2][3]]
    r = client.post(f"/api/item/{pg[0]['id']}/split", json={"boxes": [b[0], moved]}).get_json()
    assert r["pictures"] == 1                                         # only the moved box was proposed afresh
    pg = client.get("/api/pages").get_json()[0]
    assert len(pg["parts"]) == 2 and pg["manual"] and pg["checked"] and len(pg["missed"]) == 1
    kept = proj.get(pg["parts"][0]["id"])
    assert kept["status"] == "approved" and kept["note"] == "mine"
    assert proj.get(pg["parts"][1]["id"])["status"] == "pending"
    assert analyze(proj, use_faces=False, progress=lambda *_: None, recheck=True)["skipped"] == 1   # hand split stays

    assert client.post("/api/settings", json={"recheck_on_start": True}).get_json() == {"recheck_on_start": True}
    assert client.get("/api/status").get_json()["settings"]["recheck_on_start"] is True


def _black_page():
    """A black album page (slightly uneven, no pattern) with four white-bordered prints, one tilted."""
    rng = np.random.default_rng(5)
    h, w = 1500, 2000
    page = np.clip(rng.normal(26, 2.0, (h, w, 3)) + [8, 2, 0], 0, 255).astype(np.uint8)
    boxes = [(150, 120, 800, 620), (1100, 150, 1800, 640), (200, 820, 820, 1330), (1150, 850, 1750, 1350)]
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        page[y0:y1, x0:x1] = 245
        page[y0 + 25:y1 - 25, x0 + 25:x1 - 25] = _grain(y1 - y0 - 50, x1 - x0 - 50, (60 + 30 * k, 110, 150 - 20 * k), 30 + k)
    tilted = cv2.warpAffine(page, cv2.getRotationMatrix2D((1450, 1100), 12, 1), (w, h), borderValue=(34, 28, 26))
    page[700:, 1000:] = tilted[700:, 1000:]                    # only the last print is turned
    page[330:350, 800:1100] = (120, 200, 230)                   # a strip of tape joining the first two
    return page, boxes


def test_prints_on_plain_black_paper_are_split(tmp_path):
    from family_archive.pages import split_plain
    page, boxes = _black_page()
    parts = split_plain(page)
    assert parts is not None and len(parts) == 4
    for part, (x0, y0, x1, y1) in zip(parts[:3], boxes[:3]):
        cx, cy, rw, rh, _ = part["region"]
        assert abs(cx - (x0 + x1) / 2) < 25 and abs(cy - (y0 + y1) / 2) < 25
        assert abs(rw - (x1 - x0)) < 50 and abs(rh - (y1 - y0)) < 50
    assert abs(abs(parts[3]["region"][4]) - 12) < 2.5            # the turned print keeps its angle
    # single pictures are left alone: a dark portrait background, a slide with black bars, a plain scan
    portrait = np.full((1200, 900, 3), 30, np.uint8)
    cv2.ellipse(portrait, (450, 500), (220, 300), 0, 0, 360, (150, 170, 200), -1)
    cv2.rectangle(portrait, (250, 800), (650, 1200), (90, 60, 40), -1)
    assert split_plain(portrait) is None
    slide = np.zeros((1000, 1500, 3), np.uint8)
    slide[:, 200:1300] = _grain(1000, 1100, (90, 110, 120), 9)
    assert split_plain(slide) is None
    assert split_plain(_scan(tilt=2.0)) is None
    # in the app the page lands on the Album pages screen with its four pictures
    src = tmp_path / "scans"
    src.mkdir()
    cv2.imwrite(str(src / "black.png"), page)
    proj = Project.create(tmp_path / "proj", src)
    c = analyze(proj, use_faces=False, progress=lambda *_: None)
    assert c["pages"] == 1 and [i.get("kind") for i in proj.items()] == ["page"] + ["part"] * 4


def test_bulk_review_duplicates_and_person_merge(tmp_path):
    """Many decisions at once, re-running picked pictures, look-alike search and one identity per person."""
    from family_archive.analyze import reprocess
    from family_archive.dupes import find_duplicates
    from family_archive.faces import SPLIT, clusters_view
    from family_archive.web import create_app
    src = tmp_path / "scans"
    src.mkdir()
    scan = _scan(tilt=0.0)
    cv2.imwrite(str(src / "a.png"), scan)
    cv2.imwrite(str(src / "a_copy.jpg"), cv2.convertScaleAbs(scan, alpha=0.93, beta=6))    # the same print, scanned darker
    other = np.full((900, 1300, 3), 240, np.uint8)
    other[120:780, 150:1150] = _grain(660, 1000, (70, 140, 90), 21)
    cv2.imwrite(str(src / "other.png"), other)
    page, _ = _black_page()
    cv2.imwrite(str(src / "page.png"), page)
    proj = Project.create(tmp_path / "proj", src)
    analyze(proj, use_faces=False, progress=lambda *_: None)
    client = create_app(proj).test_client()
    by = {i["relpath"]: i for i in proj.items()}
    singles = [by["a.png"]["id"], by["a_copy.jpg"]["id"], by["other.png"]["id"]]

    # one decision for many; the page itself is not a picture and is skipped
    r = client.post("/api/items/status", json={"ids": singles + [by["page.png"]["id"]], "status": "approved"}).get_json()
    assert len(r["items"]) == 3 and proj.get(by["page.png"]["id"])["status"] == "excluded"
    assert client.post("/api/items/status", json={"ids": singles[:1], "status": "pending"}).get_json()["items"][0]["status"] == "pending"

    # approve a whole album page: its waiting pictures are approved and the page counts as finished
    assert client.get("/api/status").get_json()["pages_open"] == 1
    assert client.post(f"/api/page/{by['page.png']['id']}/approve", json={}).get_json()["approved"] == 4
    assert client.get("/api/status").get_json()["pages_open"] == 0

    # re-run on picked pictures: an approved, hand-adjusted single gets a fresh proposal and goes back to review;
    # the page is split again and its pictures wait for review again
    it = proj.get(singles[1])
    it["recipe"] = dict(it["recipe"], crop=[0.3, 0.3, 0.6, 0.6])
    proj.put(it)
    c = reprocess(proj, [singles[1], by["page.png"]["id"]], use_faces=False, progress=lambda *_: None)
    assert c == {"pictures": 1, "pages": 1, "failed": 0}
    it = proj.get(singles[1])
    assert it["status"] == "pending" and it["recipe"] == it["proposed"] and it["recipe"]["crop"] != [0.3, 0.3, 0.6, 0.6]
    assert all(p["status"] == "pending" for p in proj.items() if p.get("kind") == "part")

    # duplicates: the two scans of the same print are grouped, the different picture is not
    assert find_duplicates(proj, progress=lambda *_: None) == 1
    g = client.get("/api/duplicates").get_json()["groups"]
    assert len(g) == 1 and {i["relpath"] for i in g[0]} == {"a.png", "a_copy.jpg"}
    client.post("/api/items/status", json={"ids": [g[0][1]["id"]], "status": "excluded"})
    assert client.get("/api/duplicates").get_json()["groups"] == []          # only one copy left in play

    # people: two face groups become one identity, and stay one card
    with proj.lock:
        for k, (cluster, person) in enumerate([(1, "Terry"), (1, "Terry"), (2, None), (3, "Baby Terry")]):
            emb = np.zeros(512, np.float32); emb[k] = 1
            proj.db.execute("INSERT INTO faces(item, data, emb, cluster, person) VALUES(?,?,?,?,?)",
                            (singles[0], json.dumps({"box": [0, 0, 1, 1], "conf": 0.9, "age": 5 * k}), emb.tobytes(), cluster, person))
        proj.db.commit()
    assert client.post("/api/people/merge", json={"clusters": [1]}).status_code == 400
    r = client.post("/api/people/merge", json={"clusters": [1, 2, 3]})
    assert r.status_code == 400 and r.get_json()["names"] == ["Baby Terry", "Terry"]
    r = client.post("/api/people/merge", json={"clusters": [1, 2, 3], "name": "Terry"}).get_json()
    assert r["ok"] and r["faces"] == 4 and r["cluster"] >= 2 * SPLIT
    cards = clusters_view(proj)
    assert len(cards) == 1 and cards[0]["name"] == "Terry" and cards[0]["count"] == 4
    assert "Baby Terry" not in proj.people() and "Terry" in proj.people()


def test_library_layouts_incremental_export_and_flagged_deletion(tmp_path):
    """The library mirrors the scan folders by default; only changed pictures are written again; a new
    layout moves files instead of making them again; new scans do not redo old work; flagged scans are
    moved to a holding folder, never destroyed."""
    from family_archive.trash import flagged, purge
    from family_archive.quality import quality_check
    src = tmp_path / "scans"
    (src / "1975 Wedding").mkdir(parents=True)
    (src / "Box 2").mkdir()
    cv2.imwrite(str(src / "1975 Wedding" / "a.png"), _scan(tilt=0.0))
    other = np.full((900, 1300, 3), 240, np.uint8)
    other[120:780, 150:1150] = _grain(660, 1000, (70, 140, 90), 21)
    cv2.imwrite(str(src / "Box 2" / "b.png"), other)
    proj = Project.create(tmp_path / "proj", src)
    quiet = lambda *_: None
    analyze(proj, use_faces=False, progress=quiet)
    for it in proj.items():
        it["status"] = "approved"
        proj.put(it)
    lib = proj.output
    assert export(proj, progress=quiet)["written"] == 2
    assert (lib / "1975 Wedding" / "a.jpg").exists() and (lib / "Box 2" / "b.jpg").exists()
    assert export(proj, progress=quiet) == {"written": 0, "unchanged": 2, "moved": 0, "failed": 0, "exiftool": True} \
        or export(proj, progress=quiet)["unchanged"] == 2

    # re-adjust one approved picture: only that one is written again
    a = next(i for i in proj.items() if i["relpath"].endswith("a.png"))
    before = (lib / "Box 2" / "b.jpg").stat().st_mtime_ns
    a["recipe"] = dict(a["recipe"], crop=[0.2, 0.2, 0.8, 0.8])
    proj.put(a)
    c = export(proj, progress=quiet)
    assert c["written"] == 1 and c["unchanged"] == 1 and (lib / "Box 2" / "b.jpg").stat().st_mtime_ns == before

    # a new scan: analyse touches nothing old, export writes just the new one
    cv2.imwrite(str(src / "Box 2" / "c.png"), _scan(tilt=0.5))
    counts = analyze(proj, use_faces=False, progress=quiet)
    assert counts["new"] == 1 and proj.get(a["id"])["status"] == "approved" and proj.get(a["id"])["recipe"]["crop"] == [0.2, 0.2, 0.8, 0.8]
    new = next(i for i in proj.items() if i["relpath"].endswith("c.png"))
    new["status"] = "approved"
    proj.put(new)
    c = export(proj, progress=quiet)
    assert c["written"] == 1 and c["unchanged"] == 2

    # another layout: files are moved, not made again, and the old folders are tidied away
    c = export(proj, layout="date", progress=quiet)
    assert c["moved"] == 3 and c["written"] == 0
    assert (lib / "1970s" / "1975" / "1975_a.jpg").exists() and not (lib / "1975 Wedding").exists()
    proj.set_meta("settings", {"layout": "source_year"})
    assert export(proj, progress=quiet)["moved"] == 3 and (lib / "1975 Wedding" / "1975" / "a.jpg").exists()

    # quality check: a left-out picture with no kept copy is reported
    b = next(i for i in proj.items() if i["relpath"].endswith("b.png"))
    b["status"] = "excluded"
    proj.put(b)
    qc = quality_check(proj, progress=quiet)
    assert b["id"] in qc["lonely"] and qc["several"] == [] and qc["waiting"] == 0

    # flag for deletion: the scan is moved to the holding folder, its library copy and record go
    b["status"] = "delete"
    proj.put(b)
    assert flagged(proj) == {"scans": ["Box 2/b.png"], "parts": []}
    r = purge(proj, progress=quiet)
    assert r["moved"] == 1 and not (src / "Box 2" / "b.png").exists()
    assert (proj.root / "deleted-scans" / "Box 2" / "b.png").exists() and proj.get(b["id"]) is None
    assert not (lib / "Box 2" / "undated" / "b.jpg").exists() and (src / "Box 2" / "c.png").exists()


def test_video_options(tmp_path):
    """The video follows the saved options: length per picture, title, section and closing slides,
    straight cuts, what is written on each picture, and which pictures go in."""
    import shutil, subprocess
    import pytest
    from family_archive.video import _timeline, build_video, video_options
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "scans"
    for folder in ("1955 Summer", "1962 Winter", "1968 Trip"):
        (src / folder).mkdir(parents=True)
        cv2.imwrite(str(src / folder / "a.png"), _scan(tilt=0.0))
    proj = Project.create(tmp_path / "proj", src)
    analyze(proj, use_faces=False, progress=lambda *_: None)
    for it in proj.items():
        it.update(status="approved", caption="At the lake")
        proj.put(it)
    kinds = lambda o: [p[0] for p in _timeline(proj, 320, 180, 10, video_options(proj, o), None)[0]]
    assert kinds({}) == ["card", "card", "photo", "card", "photo", "photo"]            # title, 1950s, 1960s
    assert kinds({"sections": "year"}) == ["card", "card", "photo", "card", "photo", "card", "photo"]
    assert kinds({"sections": "none", "title_card": False, "end_text": "The End"}) == ["photo"] * 3 + ["card"]
    assert kinds({"sections": "none", "title_card": False, "year_from": 1960}) == ["photo"] * 2
    assert kinds({"sections": "none", "title_card": False, "limit": 1}) == ["photo"]
    # your own order from the Order page, with a slide naming each library folder
    from family_archive import arrange
    arrange.save(proj, [{"key": "1968 Trip", "name": "The big trip", "ids": []}, {"key": "1955 Summer", "name": "", "ids": []}])
    # once you have set an order, the video follows it without being told, and names your folders
    auto = video_options(proj, {"title_card": False})
    assert (auto["sequence"], auto["order"], auto["sections"]) == ("auto", "library", "folder")
    assert video_options(proj, {"sequence": "date"})["order"] == "date"
    plan = _timeline(proj, 320, 180, 10, auto, None)[0]
    assert [p[0] for p in plan] == ["card", "photo", "card", "photo", "card", "photo"]
    assert [p[1][0][0] for p in plan if p[0] == "card"] == ["The big trip", "1955 Summer", "1962 Winter"]
    assert [p[1]["relpath"].split("/")[0] for p in plan if p[0] == "photo"] == ["1968 Trip", "1955 Summer", "1962 Winter"]
    proj.set_meta("arrange", {})
    assert video_options(proj, {})["order"] == "date" and video_options(proj, {"sequence": "library"})["order"] == "library"
    o = video_options(proj, {"seconds": "abc", "fade": 99, "text_size": "huge", "limit": "", "year_to": "1970"})
    assert (o["seconds"], o["fade"], o["text_size"], o["limit"], o["year_to"]) == (4.5, 3.0, "medium", None, 1970)

    # saved options are used; 3 pictures of 2 s with straight cuts and no other slides = 6 s
    proj.set_meta("settings", {"video": {"seconds": 2, "fade": 0, "sections": "none", "title_card": False,
                                        "motion": False, "show_caption": False, "show_year": False}})
    out = build_video(proj, tmp_path / "v.mp4", size=(320, 180), fps=10, progress=lambda *_: None)
    frames = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                             "stream=nb_read_frames", "-of", "csv=p=0", str(out)], capture_output=True, text=True)
    assert int(frames.stdout.strip()) == 60


def test_library_order_folder_names_and_numbering(tmp_path):
    """Your order and folder names are applied to the existing library by renaming files, and the
    manifest follows; pictures approved later join the end of their folder."""
    import csv
    from family_archive import arrange
    from family_archive.web import create_app
    src = tmp_path / "scans"
    quiet = lambda *_: None
    for folder, names in (("Box A", ["a1", "a2", "a3"]), ("Box B", ["b1", "b2"])):
        (src / folder).mkdir(parents=True)
        for k, n in enumerate(names):
            im = np.full((600, 900, 3), 240, np.uint8)
            im[80:520, 100:800] = _grain(440, 700, (60 + 50 * k, 120, 200 - 40 * k), hash(n) % 1000)
            cv2.imwrite(str(src / folder / f"{n}.png"), im)
    proj = Project.create(tmp_path / "proj", src)
    analyze(proj, use_faces=False, progress=quiet)
    for it in proj.items():
        it["status"] = "approved"
        proj.put(it)
    assert export(proj, progress=quiet)["written"] == 5
    lib = proj.output
    stamp = (lib / "Box A" / "a1.jpg").stat().st_mtime_ns
    client = create_app(proj).test_client()
    view = client.get("/api/arrange").get_json()
    assert [f["key"] for f in view["folders"]] == ["Box A", "Box B"] and not view["numbered"] and view["todo"] == 0
    ids = {i["file"]: i["id"] for f in view["folders"] for i in f["items"]}

    # Box B first and renamed; inside Box A: a3, a1, a2. Nothing on disk changes until the library is built
    saved = client.post("/api/arrange", json={"numbered": True, "folders": [
        {"key": "Box B", "name": "01 Grandparents: the early years?", "ids": [ids["b2.jpg"], ids["b1.jpg"]]},
        {"key": "Box A", "name": "", "ids": [ids["a3.jpg"], ids["a1.jpg"], ids["a2.jpg"]]}]}).get_json()
    assert saved == {"ok": True, "pictures": 5, "folders": 2, "numbered": True}      # a short, quick answer
    view = client.get("/api/arrange").get_json()
    assert view["todo"] == 5 and (lib / "Box A" / "a1.jpg").exists()
    assert [(f["name"], [i["file"] for i in f["items"]]) for f in view["folders"]] == [
        ("01 Grandparents the early years", ["00001_b2.jpg", "00002_b1.jpg"]),
        ("Box A", ["00003_a3.jpg", "00004_a1.jpg", "00005_a2.jpg"])]
    c = export(proj, progress=quiet)
    assert c["moved"] == 5 and c["written"] == 0                       # renamed, not made again
    assert (lib / "Box A" / "00004_a1.jpg").stat().st_mtime_ns == stamp
    assert sorted(p.name for p in (lib / "01 Grandparents the early years").iterdir()) == ["00001_b2.jpg", "00002_b1.jpg"]
    assert not (lib / "Box B").exists() and not (lib / "Box A" / "a1.jpg").exists()
    rows = list(csv.DictReader(open(lib / "manifest.csv", encoding="utf-8")))
    assert [r["order"] for r in rows] == ["1", "2", "3", "4", "5"] and rows[0]["library_file"].endswith("00001_b2.jpg")
    assert client.get("/api/arrange").get_json()["todo"] == 0 and export(proj, progress=quiet)["unchanged"] == 5

    # adjust the crop of one approved picture: only that library file is made again, nothing else is touched
    from family_archive.arrange import stale_ids
    assert stale_ids(proj) == [] and client.post("/api/export/changed", json={}).get_json() == {"changed": 0}
    a1 = ids["a1.jpg"]
    others = {p: p.stat().st_mtime_ns for p in lib.rglob("*.jpg") if "a1" not in p.name}
    size = (lib / "Box A" / "00004_a1.jpg").stat().st_size
    client.post(f"/api/item/{a1}", json={"recipe": {"crop": [0.3, 0.3, 0.7, 0.7]}})
    assert stale_ids(proj) == [a1] and client.get("/api/arrange").get_json()["todo"] == 1
    c = export(proj, progress=quiet, only=stale_ids(proj))
    assert c["written"] == 1 and c["moved"] == 0 and c["unchanged"] == 0
    assert (lib / "Box A" / "00004_a1.jpg").stat().st_size != size and stale_ids(proj) == []
    assert all(p.stat().st_mtime_ns == t for p, t in others.items())
    assert len(list(csv.DictReader(open(lib / "manifest.csv", encoding="utf-8")))) == 5

    # a picture approved later joins the end of its folder and the numbers after it shift
    im = np.full((600, 900, 3), 240, np.uint8)
    im[80:520, 100:800] = _grain(440, 700, (200, 60, 60), 77)
    cv2.imwrite(str(src / "Box B" / "b3.png"), im)
    analyze(proj, use_faces=False, progress=quiet)
    new = next(i for i in proj.items() if i["relpath"].endswith("b3.png"))
    new["status"] = "approved"
    proj.put(new)
    c = export(proj, progress=quiet)
    assert c["written"] == 1 and c["moved"] == 3 and c["unchanged"] == 2
    assert (lib / "01 Grandparents the early years" / "00003_b3.jpg").exists() and (lib / "Box A" / "00006_a2.jpg").exists()

    # numbers off again: the plain names come back, your order and folder names stay saved
    client.post("/api/arrange", json={"numbered": False})
    assert export(proj, progress=quiet)["moved"] == 6 and (lib / "Box A" / "a2.jpg").exists()
    assert arrange.clean_folder(" ../a\\b:c/.. ", "x") == "a/bc" and arrange.clean_folder("???", "x") == "x"
