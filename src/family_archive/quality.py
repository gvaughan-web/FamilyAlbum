"""A second look before you call the archive finished: is any photograph about to be lost?

Nothing is changed. The check lists, for you to look at:
  several   scans treated as ONE picture that look like they hold several (a missed album page)
  lonely    pictures you left out (or flagged for deletion) of which no other copy is kept
  missed    album pages with something photo-sized in no box, not yet marked as checked
  open      album pages not finished (not checked, or pictures still waiting)
  waiting   pictures still to review
  stale     approved pictures whose library copy is missing or older than your last change
"""
from __future__ import annotations

import datetime

from .analyze import parts_of
from .dupes import find_duplicates
from .imaging import load_image
from .pages import split_plain
from .project import Project

OUT = ("excluded", "delete")


def quality_check(proj: Project, progress=print) -> dict:
    items = proj.items()
    singles = [i for i in items if i.get("kind") not in ("page", "part") and proj.proxy_path(i["id"]).exists()]
    several = []
    for n, it in enumerate(singles, 1):
        try:
            if split_plain(load_image(proj.proxy_path(it["id"]))):
                several.append(it["id"])
        except Exception as e:
            progress(f"! {it['relpath']}: {e}")
        progress(f"checked {n}/{len(singles)}")
    find_duplicates(proj, progress=progress)             # so a left-out picture can be matched to a kept copy
    groups = (proj.get_meta("dupes") or {}).get("groups", [])
    status = {i["id"]: i["status"] for i in items}
    has_kept_copy = {i for g in groups for i in g if any(status.get(o) not in OUT and o != i for o in g)}
    lonely = [i["id"] for i in items if i.get("kind") != "page" and i["status"] in OUT and i["id"] not in has_kept_copy]
    pages = [i for i in items if i.get("kind") == "page"]
    result = {
        "made": datetime.datetime.now().isoformat(timespec="minutes"),
        "several": several, "lonely": lonely,
        "missed": sum(1 for p in pages if p.get("missed") and not p.get("checked")),
        "open": sum(1 for p in pages if not p.get("checked")
                    or any(x["status"] == "pending" for x in parts_of(proj, p["relpath"]))),
        "waiting": sum(1 for i in items if i.get("kind") != "page" and i["status"] == "pending"),
        "stale": sum(1 for i in items if i["status"] in ("approved", "original") and not i.get("exported")),
    }
    proj.set_meta("qc", result)
    return result


def summary(r: dict) -> str:
    return (f"{len(r['several'])} scans may hold several pictures, {len(r['lonely'])} left-out pictures have no kept "
            f"copy, {r['missed']} pages may have a missed picture, {r['open']} pages not finished, "
            f"{r['waiting']} pictures still to review, {r['stale']} approved pictures not in the library yet.")
