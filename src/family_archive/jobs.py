"""Background work for the web app: one long task at a time, with progress, a log and a stop button.

Everything is also written to standard output, so `docker logs` (or the Logs
tab in Docker Desktop) shows the same history.
"""
from __future__ import annotations

import datetime
import re
import threading
import time
import traceback
from collections import deque

from .project import Project

LABELS = {"analyze": "Analysing scans", "reprocess": "Re-running the selected pictures", "duplicates": "Looking for duplicates", "quality": "Quality check", "recheck": "Re-checking unapproved pictures", "faces": "Finding faces", "export": "Building the library",
          "video": "Making the video"}
_COUNT = re.compile(r"(\d+)/(\d+)")


class Stopped(Exception):
    pass


def log(source: str, message: str) -> None:
    print(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} [{source}] {message}", flush=True)


class Jobs:
    def __init__(self, proj: Project):
        self.proj = proj
        self.lock = threading.Lock()
        self.job: dict | None = None
        self.seq = 0

    def snapshot(self) -> dict | None:
        with self.lock:
            if not self.job:
                return None
            j = dict(self.job)
            j["log"] = list(j["log"])
            j.pop("stop", None)
            return j

    def running(self) -> bool:
        with self.lock:
            return bool(self.job and self.job["state"] == "running")

    def stop(self) -> None:
        with self.lock:
            if self.job and self.job["state"] == "running":
                self.job["stop"] = True
                self.job["message"] = "Stopping..."

    def start(self, kind: str, params: dict) -> dict:
        if kind not in LABELS:
            raise ValueError(f"Unknown task: {kind}")
        with self.lock:
            if self.job and self.job["state"] == "running":
                raise RuntimeError(f"{self.job['label']} is still running.")
            self.seq += 1
            self.job = {"id": self.seq, "kind": kind, "label": LABELS[kind], "state": "running",
                        "message": "Starting...", "done": 0, "total": 0, "log": deque(maxlen=400),
                        "started": time.time(), "finished": None, "result": "", "link": "", "stop": False}
            job = self.job
        threading.Thread(target=self._run, args=(job, params), daemon=True, name=f"job-{kind}").start()
        return self.snapshot()

    # ------------------------------------------------------------------
    def _note(self, job: dict, message: str, to_log: bool = True) -> None:
        with self.lock:
            job["message"] = message
            if to_log:
                job["log"].append(f"{datetime.datetime.now():%H:%M:%S}  {message}")
        if to_log:
            log(job["kind"], message)

    def _progress(self, job: dict):
        last = {"t": 0.0}

        def progress(message: str) -> None:
            if job["stop"]:
                raise Stopped()
            message = message.strip()
            m = _COUNT.search(message)
            if m:
                done, total = int(m.group(1)), int(m.group(2))
                with self.lock:
                    job["done"], job["total"], job["message"] = done, total, message
                # keep the log readable: a line every few seconds, plus the last one
                now = time.time()
                if done == total or now - last["t"] >= 5:
                    last["t"] = now
                    self._note(job, message)
            else:
                self._note(job, message)
        return progress

    def _run(self, job: dict, params: dict) -> None:
        kind, proj, progress = job["kind"], self.proj, self._progress(job)
        self._note(job, f"{job['label']} started")
        try:
            if kind in ("analyze", "recheck"):
                from .analyze import analyze
                if params.get("faces", True):
                    self._note(job, "Loading the face detector (first time downloads it, about a minute)")
                c = analyze(proj, use_faces=params.get("faces", True), progress=progress,
                            pages="auto" if params.get("pages", True) else "never", recheck=kind == "recheck")
                result = (f"{c['new']} analysed, {c['improved']} re-checked, {c['skipped']} left as they are, "
                          f"{c['failed']} could not be read."
                          + (f" {c['pages']} album pages split into separate pictures." if c["pages"] else ""))
            elif kind == "reprocess":
                from .analyze import reprocess
                ids = [str(i) for i in params.get("ids") or []]
                if not ids:
                    raise SystemExit("No pictures were selected.")
                c = reprocess(proj, ids, use_faces=params.get("faces", True), progress=progress)
                result = (f"{c['pictures']} pictures have a new proposal, {c['pages']} scans split into separate "
                          f"pictures, {c['failed']} failed. They are back under To review.")
            elif kind == "duplicates":
                from .dupes import find_duplicates
                n = find_duplicates(proj, progress=progress)
                result = f"{n} groups of look-alike pictures found. Review them on the Duplicates page." if n \
                    else "No duplicates found."
            elif kind == "quality":
                from .quality import quality_check, summary
                result = summary(quality_check(proj, progress=progress))
            elif kind == "faces":
                from .dates import estimate_years
                from .faces import scan_faces
                self._note(job, "Loading the face models (first time downloads them, a few minutes)")
                n = scan_faces(proj, progress=progress)
                estimate_years(proj)
                result = f"{n} new faces found and grouped. Name them on the People page."
            elif kind == "export":
                from .dates import estimate_years
                from .export import export
                estimate_years(proj)
                fmt = params.get("format") or (proj.get_meta("settings") or {}).get("format") or "jpg"
                only = [str(i) for i in params["ids"]] if params.get("ids") else None
                c = export(proj, fmt=fmt, layout=params.get("layout") or None,
                           progress=progress, only=only)
                result = (f"{c['written']} adjusted pictures made again in the library; nothing else was touched."
                          if only else
                          f"{c['written']} written, {c['moved']} moved to their new folder, "
                          f"{c['unchanged']} unchanged, {c['failed']} failed.")
            else:
                from .video import build_video
                person = (params.get("person") or "").strip() or None
                name = f"{person} through the years.mp4" if person else "family.mp4"
                music = params.get("music") or None
                if music:
                    music_file = (proj.root / "music" / music).resolve()
                    if proj.root / "music" not in music_file.parents or not music_file.is_file():
                        raise SystemExit("Music must be a file in the project's music folder.")
                    music = str(music_file)
                self._note(job, "Preparing slides")
                secs = float(params["seconds"]) if params.get("seconds") else None
                build_video(proj, proj.output / name, person=person, seconds=secs, options=params.get("options"),
                            size=(1280, 720) if params.get("draft") else (1920, 1080),
                            title=(params.get("title") or "").strip() or None, music=music,
                            limit=int(params["limit"]) if params.get("limit") else None, progress=progress)
                result = f"Saved as {name} in the library."
                job["link"] = f"/library/{name}"
            state = "done"
        except Stopped:
            state, result = "stopped", "Stopped. Work finished so far is kept; run it again to continue."
        except SystemExit as e:            # the tool's own "cannot do that" messages
            state, result = "failed", str(e)
        except Exception as e:
            state, result = "failed", f"{type(e).__name__}: {e}"
            log(kind, traceback.format_exc())
        with self.lock:
            job["state"], job["result"], job["finished"] = state, result, time.time()
        self._note(job, f"{job['label']} {state}: {result}")
