# Family Archive

Turn folders of scanned family photos and slides into a clean, organised library and a chronological family video. Everything runs on your own computer with open source tools.

- **Non-destructive.** Your scans are only ever read. Every fix is stored as a small "recipe" (turn, mirror, straighten, crop, enhance) that you can change or undo at any time. The library is rebuilt from originals + recipes whenever you export.
- **You stay in charge.** A review screen in your browser shows each original next to the proposed result. Approve it, adjust it, keep the original untouched, or leave it out.
- **Finds people.** Faces are grouped, you name them once, and the tool uses how old people look (plus years in folder names) to put pictures in time order.
- **Makes the video.** A timeline of the whole family, and a "through the years" montage for any one person.

## What you need to install

| Piece | What it does | Install (macOS) |
|---|---|---|
| Python 3.11 – 3.14 | runs the tool | `brew install python@3.12` |
| ffmpeg | encodes the video | `brew install ffmpeg` |
| exiftool (optional) | writes the year and names into the library copies so Photos, digiKam, etc. sort and search them | `brew install exiftool` |
| git | to fetch and share the code | comes with Xcode command line tools |

Windows: `winget install Python.Python.3.12 Gyan.FFmpeg OliverBetz.ExifTool Git.Git`. Linux: `sudo apt install python3-venv ffmpeg libimage-exiftool-perl git`.

The Python libraries are installed automatically in the next step: OpenCV (image work), Pillow (colour profiles, titles), Flask (review screen), SciPy (grouping faces), and uniface + ONNX Runtime (face detection, recognition and age estimate).

## Windows: double-click, nothing to type

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Download this repository (green **Code** button, **Download ZIP**) and unzip it, or clone it.
3. Double-click **Family Album.bat**.

The first time, it asks you to pick your scans folder and an empty results folder, then downloads the program. After that you get a numbered menu: analyse, review, find faces, build the library, make the videos. If Windows shows a blue "Windows protected your PC" box, choose **More info**, then **Run anyway**.

## Run with Docker (Windows, Mac or Linux)

With Docker you install nothing else: Python, ffmpeg, exiftool and the libraries are all inside the image.

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) and start it. Install Git too (`winget install Git.Git`), or download this repository as a ZIP from GitHub.
2. Get the code and create your settings file. In PowerShell:

   ```powershell
   git clone https://github.com/gvaughan-web/FamilyAlbum.git
   cd FamilyAlbum
   copy .env.example .env
   notepad .env
   ```

   Set `SCANS_DIR` to the folder holding your scans and `PROJECT_DIR` to an empty folder outside it, for example `C:/Users/you/FamilyArchive`. Create that folder first.
3. Build the image (a few minutes, once): `docker compose build`

Then the same workflow, run from the `FamilyAlbum` folder:

```powershell
docker compose run --rm farchive analyze        # 1. propose fixes (first run downloads the face models)
docker compose up review                        # 2. review at http://localhost:8765  (Ctrl+C to stop)
docker compose run --rm farchive faces          # 3. group faces, then name them on the People tab
docker compose run --rm farchive export         # 4. write the library
docker compose run --rm farchive video --title "Our Family"
docker compose run --rm farchive video --person "Grandma Rose"
docker compose run --rm farchive status
```

Notes for Docker:

- The project is created automatically on the first command; you do not run `init`.
- Your scans are mounted read-only, so the container cannot change them even by accident.
- The library and videos appear in `PROJECT_DIR\library` on your PC.
- Inside the container your folders are `/scans` and `/project`. To add music, copy the file into `PROJECT_DIR` and pass `--music /project/song.mp3`.
- The review screen is published to this computer only (`127.0.0.1`).
- After `git pull`, run `docker compose build` again to pick up changes.
- Processing runs on the CPU. On Windows, folders on the C: drive are slower to read from a container than native files; a large first `analyze` can simply be left running, and it resumes where it stopped if interrupted.

## Set up without Docker (once)

```bash
git clone https://github.com/gvaughan-web/FamilyAlbum.git
cd FamilyAlbum
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
```

Each time you open a new terminal, run the `source .venv/bin/activate` line again before using `farchive`.

The first run that looks at faces downloads the face models (about 200 MB) and caches them in `~/.uniface`. After that no internet is needed and no picture ever leaves your machine.

## The workflow

```bash
# 0. Point a project at your scans. The project folder must be OUTSIDE the scans folder.
farchive init --source ~/Pictures/Scans --project ~/FamilyArchive
cd ~/FamilyArchive                 # commands below use the current folder as the project

# 1. Analyse: proposes a recipe for every scan. Changes nothing. Safe to re-run as you scan more.
farchive analyze

# 2. Review in your browser: approve, adjust or reject each proposal.
farchive review

# 3. Find and group faces, then name people on the People page of the review screen.
farchive faces
farchive review                    # People tab: name groups, add birth years, "Update date estimates"

# 4. Write the organised library (re-run any time you change a decision).
farchive export

# 5. Make the videos.
farchive video --title "The Vaughan Family" --music ~/Music/song.mp3
farchive video --person "Grandma Rose"
```

`farchive status` shows where you are. Every command has `--help`.

Tip: try it on one small folder first (20 to 50 scans) to see how the proposals suit your scanner before running everything. Analysis takes roughly 1 to 2 seconds per picture.

### What "analyse" proposes

| Check | How | When it flags the picture for a careful look |
|---|---|---|
| Which way up | Looks for faces in all four orientations and picks the one where they are upright | "Not sure which way up" when two orientations score close. "No faces: rotation not checked" for landscapes and objects |
| Straighten and crop | Finds the plain scanner or slide-mount border, measures its tilt, trims to the picture | "Large crop" when more than about two thirds of the frame would go |
| Enhancement for old pictures | Resets each colour channel's black and white point (undoes dye fading and colour casts), normalises exposure, adds mild local contrast. Black-and-white and sepia prints keep their tone | "Strong colour change" when the channels had drifted a long way |

### The review screen

Left: the original scan. Right: the result. Controls along the bottom:

- **↺ ↻ Mirror**: quarter turns, and left-right flip for slides scanned back to front (no software can detect that reliably, so check any picture with writing in it).
- **Straighten**, **Adjust crop** (drag the box or its corners), **No crop**.
- **Enhance** strength from 0 to 100 %, with **Colour & fading** and **Contrast** on or off.
- **Year**: type it if you know it. This beats every estimate.
- **Approve** uses the result. **Keep original** copies the scan into the library exactly as it is. **Leave out** drops it from the library and video (blank frames, duplicates). **Reset** goes back to the automatic proposal.
- **Approve all without warnings** approves everything still to review that has no warning flag. Pick a folder first to approve one box at a time.
- The grid shows 120 pictures per page with a folder filter, so it stays quick with thousands of scans. Decisions save in the background, so you can press `A` as fast as you can judge.

Keys: `A` approve, `O` keep original, `X` leave out, `R` / `Shift+R` turn, `F` mirror, `←` `→` previous and next, `Esc` back to the grid.

Changing anything on an approved picture puts it back in "to review" until you approve again.

### People and dates

`farchive faces` groups faces that look alike. On the People page:

1. Type a name for each group you care about. Give the same name to several groups to join them: a toddler and the same person at forty usually land in different groups.
2. Click a face to remove it from a group it does not belong in.
3. Add each person's birth year, then press **Update date estimates**.

The year of each picture comes from, in order of trust:

1. a year you typed in the review screen
2. a year in a folder or file name, for example `Slides/1974 Cornwall/`
3. an estimate: birth year + apparent age of the named people in it, blended with the rest of its folder (a box of slides is usually from one or two years)

Estimated years show as "c. 1974" in the video. **Treat them as a first guess.** Age-from-a-face is often ten years out for adults and worse on old black-and-white prints. Children are much more reliable. The most effective thing you can do is put a year in folder names when you know it, then fix the handful that look out of order.

### The library

`farchive export` writes to `<project>/library`:

```
library/
  1960s/1968/1968_scan0042.jpg
  1970s/1974/1974_scan0107.jpg
  undated/<original folder>/scan0311.jpg
  manifest.csv        one row per picture: original file, year, where the year came from, people, recipe
```

- `--format tiff` keeps 16-bit depth for archival copies; the default is high quality JPEG. The scan's colour profile is embedded in JPEGs.
- `--layout source` mirrors your scan folders instead of sorting by date.
- With exiftool installed, each copy gets its year and the names of the people in it, so Apple Photos, digiKam, Immich and similar apps can sort and search the library.
- Export only writes inside the library folder. If a picture's year changes, its copy moves; if you un-approve it, its copy is removed. Your scans are untouched throughout.

### The video

```bash
farchive video --title "Our Family" --music song.mp3      # everything, in date order
farchive video --years 1960-1985 --max 300 --seconds 4     # a slice, at most 300 pictures
farchive video --person "Dad"                              # one person, eyes aligned, youngest to oldest
```

Output is a 1080p H.264 `.mp4` that plays on phones, TVs and in messaging apps. Use `--size 3840x2160` for 4K and `--font /path/to/font.ttf` to change the title typeface. Use music you have the right to share.

## How non-destructive works

- The scans folder is never opened for writing. `init` refuses to put the project or library inside it.
- The project folder holds `archive.db` (recipes, decisions, faces, names), `proxy/` (screen-size working copies), `thumbs/` (grid thumbnails) and `faces/` (face thumbnails). Delete the project folder and you are back to just your scans.
- A recipe is plain data, for example:
  `{"rot": 90, "flip": false, "angle": -1.2, "crop": [0.10, 0.10, 0.90, 0.90], "enhance": {"strength": 0.8, "color": true, "contrast": true}}`
- Back up the scans folder and the project folder. Together they reproduce the whole library.

## Limits worth knowing

- One picture per scan. A flatbed scan holding several prints is not split yet.
- Rotation is checked from faces. Pictures without faces keep the orientation they were scanned in and are labelled so you can filter for them.
- Mirrored slides cannot be detected automatically.
- Dust and scratch removal and AI "restoration" are deliberately left out: they invent detail. If you want to experiment on copies, Real-ESRGAN (upscaling) and GFPGAN (faces) are open source and can be run on the exported library.
- Face grouping and age estimates are aids, not answers. You confirm every name.

## Licences

The code in this repository is MIT licensed. It relies on:

| Component | Licence |
|---|---|
| OpenCV | Apache-2.0 |
| Pillow | MIT-CMU |
| Flask | BSD-3-Clause |
| SciPy, NumPy | BSD-3-Clause |
| ONNX Runtime | MIT |
| uniface (code) | MIT |
| ffmpeg | LGPL/GPL (separate program) |
| ExifTool | Artistic/GPL (separate program) |

**Face model weights** downloaded by uniface (SCRFD detector, ArcFace recogniser, InsightFace age model) are published for **non-commercial research use**. That fits a private family project. Do not build a commercial service on them without replacing the models; see <https://yakhyo.github.io/uniface/license-attribution/>.

## Privacy

Everything runs locally and the review screen listens only on `127.0.0.1`. The `.gitignore` excludes databases, but never put scans or a project folder inside this repository.

## Sharing this tool

Send family the repository link: <https://github.com/gvaughan-web/FamilyAlbum>. They follow "Set up" above with their own scans.

## Development

```bash
pip install pytest
pytest
```

Layout: `imaging.py` (recipes, crop detection, enhancement), `analyze.py`, `faces.py`, `dates.py`, `export.py`, `video.py`, `web.py` + `static/index.html` (review screen), `cli.py`.
