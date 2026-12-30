"""Command line: farchive init | analyze | review | faces | dates | export | video | status"""
from __future__ import annotations

import argparse
import os
import sys
import shutil
from collections import Counter
from pathlib import Path

from .project import ATTENTION, Project, throttled


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="farchive", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help):
        p = sub.add_parser(name, help=help)
        p.add_argument("-p", "--project", default=".", help="project folder (default: current folder)")
        return p

    p = cmd("init", "create a project for a folder of scans")
    p.add_argument("--source", required=True, help="folder holding the scans (never modified)")
    p.add_argument("--output", help="where the organised library goes (default: <project>/library)")

    p = cmd("analyze", "propose rotation, crop and enhancement for every scan")
    p.add_argument("--no-faces", action="store_true", help="skip face-based rotation check (faster)")
    p.add_argument("--force", action="store_true", help="re-analyse everything and discard past decisions")
    p.add_argument("--pages", choices=["auto", "always", "never"], default="auto",
                   help="split album pages into their pictures: auto = patterned album paper only")

    p = cmd("review", "start the web app (aliases: serve, app)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--host", default=os.environ.get("FARCHIVE_HOST", "127.0.0.1"),
                   help="address to listen on (default 127.0.0.1: this computer only)")

    cmd("faces", "find and group faces (then name them on the People page)")
    cmd("dates", "estimate years from named people's ages and folder names")

    p = cmd("purge", "move scans flagged for deletion out of the scans folder and drop their library copies")
    p.add_argument("--yes", action="store_true", help="really do it (without this, only reports)")
    p = cmd("export", "write the organised library from approved pictures")
    p.add_argument("--format", choices=["jpg", "tiff", "png"], default="jpg")
    p.add_argument("--layout", choices=["source", "source_year", "date"], default=None,
                   help="date: decade/year folders; source: mirror the scan folders")
    p.add_argument("--quality", type=int, default=95)

    p = cmd("video", "make the family video")
    p.add_argument("--out", default=None, help="output .mp4 (default: <library>/family.mp4)")
    p.add_argument("--person", help="make a 'through the years' video for one named person instead")
    p.add_argument("--title", default="Our Family")
    p.add_argument("--seconds", type=float, help="seconds per picture")
    p.add_argument("--music", help="audio file to play underneath (looped, faded out)")
    p.add_argument("--max", type=int, dest="limit", help="use at most this many pictures, evenly spread")
    p.add_argument("--years", help="only this range, e.g. 1960-1985")
    p.add_argument("--size", default="1920x1080")
    p.add_argument("--font", help="path to a .ttf/.otf font for titles")

    cmd("status", "show progress")

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("serve", "app"):
        argv[0] = "review"
    a = ap.parse_args(argv)
    if a.cmd == "init":
        proj = Project.create(a.project, a.source, a.output)
        print(f"Project:  {proj.root}\nScans:    {proj.source}  ({len(proj.source_files())} images, read-only)"
              f"\nLibrary:  {proj.output}\nNext: farchive analyze -p \"{proj.root}\"")
        return
    auto = os.environ.get("FARCHIVE_AUTO_INIT_SOURCE")   # set in the Docker image
    if auto and not (Path(a.project) / "project.json").exists():
        Project.create(a.project, auto)
        print(f"Created a new project in {Path(a.project).resolve()} for the scans in {auto}")
    proj = Project(a.project)
    if a.cmd == "analyze":
        from .analyze import analyze
        c = analyze(proj, use_faces=not a.no_faces, force=a.force, progress=throttled(), pages=a.pages)
        print(f"Done: {c['new']} analysed, {c['improved']} re-checked, {c['skipped']} already done, "
              f"{c['failed']} unreadable, {c['pages']} album pages split.")
        print("Next: farchive review")
    elif a.cmd == "review":
        from .web import serve
        serve(proj, a.port, not a.no_browser, a.host)
    elif a.cmd == "faces":
        from .faces import scan_faces
        n = scan_faces(proj, progress=throttled(every=25))
        print(f"Done: {n} new faces. Name people in `farchive review` → People.")
    elif a.cmd == "dates":
        from .dates import estimate_years
        print(f"Updated the estimated year of {estimate_years(proj)} pictures.")
    elif a.cmd == "purge":
        from .trash import flagged, purge
        todo = flagged(proj)
        print(f"{len(todo['scans'])} flagged scans would be moved to {proj.root / 'deleted-scans'}; "
              f"{len(todo['parts'])} flagged album-page pictures only leave the library.")
        if not a.yes:
            print("Nothing done. Run again with --yes to do it.")
        else:
            r = purge(proj)
            print(f"{r['moved']} scans moved to {r['folder']}, {r['failed']} could not be moved.")
    elif a.cmd == "export":
        from .export import export
        c = export(proj, a.format, a.layout, a.quality, progress=throttled())
        print(f"Done: {c['written']} written, {c['unchanged']} unchanged, {c['failed']} failed → {proj.output}")
        if not c["exiftool"]:
            print("Tip: install exiftool to stamp years and names into the files.")
    elif a.cmd == "video":
        from .video import build_video
        w, h = (int(v) for v in a.size.lower().split("x"))
        years = tuple(int(v) for v in a.years.split("-")) if a.years else None
        default = f"{a.person} through the years.mp4" if a.person else "family.mp4"
        out = build_video(proj, a.out or proj.output / default, person=a.person, seconds=a.seconds,
                          size=(w, h), title=a.title, music=a.music, font=a.font,
                          limit=a.limit, years=years, progress=throttled(every=10))
        print(f"Video: {out}")
    elif a.cmd == "status":
        items = proj.items()
        c = Counter(i["status"] for i in items)
        warn = sum(1 for i in items if i["status"] == "pending" and ATTENTION & set(i.get("flags", [])))
        print(f"Scans folder: {proj.source}\nLibrary:      {proj.output}")
        print(f"{len(items)} pictures: {c['pending']} to review ({warn} with warnings), {c['approved']} approved, "
              f"{c['original']} kept as scanned, {c['excluded']} left out")
        print(f"People named: {len(proj.people())}")
        for tool in ("ffmpeg", "exiftool"):
            print(f"{tool}: {'found' if shutil.which(tool) else 'not installed'}")


if __name__ == "__main__":
    main()
