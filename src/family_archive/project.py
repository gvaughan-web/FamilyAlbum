"""Project workspace: where recipes, previews and face data live.

Originals are only ever opened for reading. Everything this tool decides
about a picture is stored here, in a small SQLite database, as a "recipe"
that can be changed or thrown away at any time.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
STATUSES = ("pending", "approved", "original", "excluded", "delete")   # delete = flagged for deletion
# Flags that mean "a person should look at this before it is approved".
ATTENTION = {"orientation_uncertain", "big_crop", "strong_color_fix"}

DEFAULT_ENHANCE = {"strength": 0.8, "color": True, "contrast": True}


def blank_recipe() -> dict:
    return {"rot": 0, "flip": False, "angle": 0.0, "crop": [0.0, 0.0, 1.0, 1.0],
            "enhance": dict(DEFAULT_ENHANCE)}


def item_id(relpath: str) -> str:
    return hashlib.sha1(relpath.encode("utf-8")).hexdigest()[:16]


class Project:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        cfg_file = self.root / "project.json"
        if not cfg_file.exists():
            raise SystemExit(f"No project.json in {self.root}. Run `farchive init` first, "
                             "or pass --project.")
        cfg = json.loads(cfg_file.read_text())
        self.source = Path(cfg["source"])
        self.output = Path(cfg["output"])
        for sub in ("proxy", "faces"):
            (self.root / sub).mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.root / "archive.db", check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, relpath TEXT UNIQUE,
                                             status TEXT, data TEXT);
            CREATE TABLE IF NOT EXISTS faces(id INTEGER PRIMARY KEY, item TEXT, data TEXT,
                                             emb BLOB, cluster INTEGER, person TEXT);
            CREATE TABLE IF NOT EXISTS people(name TEXT PRIMARY KEY, birth_year INTEGER);
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE INDEX IF NOT EXISTS faces_item ON faces(item);
        """)

    @staticmethod
    def create(root: str | Path, source: str | Path, output: str | Path | None = None) -> "Project":
        root = Path(root).expanduser().resolve()
        source = Path(source).expanduser().resolve()
        if not source.is_dir():
            raise SystemExit(f"Source folder not found: {source}")
        output = Path(output).expanduser().resolve() if output else root / "library"
        for p in (root, output):
            if p == source or source in p.parents:
                raise SystemExit("Keep the project and output folders OUTSIDE the scans folder, "
                                 "so originals are never mixed with generated files.")
        root.mkdir(parents=True, exist_ok=True)
        (root / "project.json").write_text(json.dumps(
            {"source": str(source), "output": str(output)}, indent=2))
        return Project(root)

    # ---- items -----------------------------------------------------------
    def proxy_path(self, iid: str) -> Path:
        return self.root / "proxy" / f"{iid}.jpg"

    def face_path(self, fid: int) -> Path:
        return self.root / "faces" / f"{fid}.jpg"

    def get(self, iid: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT id, relpath, status, data FROM items WHERE id=?",
                                  (iid,)).fetchone()
        return self._row(row) if row else None

    @staticmethod
    def _row(row) -> dict:
        d = json.loads(row[3])
        d.update(id=row[0], relpath=row[1], status=row[2])
        return d

    def items(self, statuses: tuple[str, ...] | None = None) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT id, relpath, status, data FROM items "
                                   "ORDER BY relpath").fetchall()
        out = [self._row(r) for r in rows]
        return [i for i in out if i["status"] in statuses] if statuses else out

    def put(self, item: dict) -> None:
        data = {k: v for k, v in item.items() if k not in ("id", "relpath", "status")}
        with self.lock:
            self.db.execute("INSERT INTO items(id, relpath, status, data) VALUES(?,?,?,?) "
                            "ON CONFLICT(id) DO UPDATE SET status=excluded.status, data=excluded.data",
                            (item["id"], item["relpath"], item["status"], json.dumps(data)))
            self.db.commit()

    def get_meta(self, key: str, default=None):
        with self.lock:
            row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key: str, value) -> None:
        with self.lock:
            self.db.execute("INSERT INTO meta(key, value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET "
                            "value=excluded.value", (key, json.dumps(value)))
            self.db.commit()

    def delete(self, iid: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM faces WHERE item=?", (iid,))
            self.db.execute("DELETE FROM items WHERE id=?", (iid,))
            self.db.commit()
        self.proxy_path(iid).unlink(missing_ok=True)

    def source_files(self) -> list[Path]:
        return sorted(p for p in self.source.rglob("*")
                      if p.suffix.lower() in IMAGE_EXTS and p.is_file()
                      and not any(part.startswith(".") for part in p.relative_to(self.source).parts))

    # ---- people ----------------------------------------------------------
    def people(self) -> dict[str, int | None]:
        with self.lock:
            return dict(self.db.execute("SELECT name, birth_year FROM people").fetchall())

    def set_person(self, name: str, birth_year: int | None) -> None:
        with self.lock:
            self.db.execute("INSERT INTO people(name, birth_year) VALUES(?,?) ON CONFLICT(name) "
                            "DO UPDATE SET birth_year=excluded.birth_year", (name, birth_year))
            self.db.commit()


def throttled(sink=print, every: int = 20):
    """Progress printer for the command line: one line every `every` items, plus warnings and the last one."""
    import re
    pat = re.compile(r"(\d+)/(\d+)")

    def progress(msg: str) -> None:
        m = pat.search(msg)
        if not m or int(m.group(1)) % every == 0 or m.group(1) == m.group(2):
            sink("  " + msg.strip())
    return progress


def final_year(item: dict) -> tuple[int | None, str]:
    """Best year we have for a picture and where it came from."""
    hint = "caption" if item.get("year_from") == "caption" else "folder/file name"
    for key, src in (("year_user", "you"), ("year_hint", hint), ("year_est", "estimated")):
        if item.get(key):
            return int(item[key]), src
    return None, ""


def source_relpath(item: dict) -> str:
    """The scan file a picture comes from. Pictures cut from an album page share their page's file."""
    return item.get("src") or item["relpath"]


def item_stem(item: dict) -> str:
    """File name (no extension) for a picture's copy in the library."""
    from pathlib import PurePosixPath
    stem = PurePosixPath(source_relpath(item)).stem
    if item.get("src") and "#" in item["relpath"]:
        return f"{stem}_{int(item['relpath'].rsplit('#', 1)[1]):02d}"
    return stem
