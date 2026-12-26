"""Put pictures in time order.

Three sources, strongest first:
  1. a year you typed in the review screen
  2. a year in a folder or file name ("1968 Wedding/...")
  3. an estimate: for each named person with a known birth year, birth year +
     how old they look, blended with what the rest of the same folder suggests
     (a box of slides is usually from the same year or two).

Estimates are rough - age-from-a-face is easily ten years out on adults and on
old black-and-white prints. Children are far more reliable, so they count more.
"""
from __future__ import annotations

import datetime
import statistics
from collections import defaultdict
from pathlib import PurePosixPath

from .faces import load_faces
from .project import Project, final_year


def estimate_years(proj: Project) -> int:
    people = proj.people()
    by_item = defaultdict(list)
    for f in load_faces(proj):
        born = people.get(f["person"]) if f["person"] else None
        if born and f["age"] is not None:
            by_item[f["item"]].append((born + f["age"], 1.0 / (1.0 + f["age"] / 8.0)))
    items = proj.items()
    face_year = {}
    for it in items:
        votes = sorted(by_item.get(it["id"], []))
        if votes:
            half, acc = sum(w for _, w in votes) / 2, 0.0
            for y, w in votes:
                acc += w
                if acc >= half:
                    face_year[it["id"]] = y
                    break
    folders = defaultdict(list)
    for it in items:
        known = it.get("year_user") or it.get("year_hint") or face_year.get(it["id"])
        if known:
            folders[str(PurePosixPath(it["relpath"]).parent)].append(known)
    changed, this_year = 0, datetime.date.today().year
    for it in items:
        folder = folders.get(str(PurePosixPath(it["relpath"]).parent))
        fy = face_year.get(it["id"])
        if fy and folder and len(folder) > 1:
            est = round(0.5 * fy + 0.5 * statistics.median(folder))
        elif fy:
            est = fy
        elif folder:
            est = round(statistics.median(folder))
        else:
            est = None
        if est:
            est = min(est, this_year)
        if it.get("year_est") != est:
            it["year_est"] = est
            proj.put(it)
            changed += 1
    return changed


def chronological(proj: Project, statuses=("approved", "original")) -> list[dict]:
    items = proj.items(statuses)
    dated = [i for i in items if final_year(i)[0]]
    undated = [i for i in items if not final_year(i)[0]]
    dated.sort(key=lambda i: (final_year(i)[0], i["relpath"]))
    return dated + undated
