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
| Tesseract (optional) | reads typed captions on album pages | `brew install tesseract` |
| exiftool (optional) | writes the year and names into the library copies so Photos, digiKam, etc. sort and search them | `brew install exiftool` |
| git | to fetch and share the code | comes with Xcode command line tools |

Windows: `winget install Python.Python.3.12 Gyan.FFmpeg OliverBetz.ExifTool Git.Git`. Linux: `sudo apt install python3-venv ffmpeg libimage-exiftool-perl git`.

The Python libraries are installed automatically in the next step: OpenCV (image work), Pillow (colour profiles, titles), Flask (review screen), SciPy (grouping faces), and uniface + ONNX Runtime (face detection, recognition and age estimate).

## Run it as an app (Docker)

Family Album runs as one container and you use it in your browser at <http://localhost:8765>. The Home page has a card for each step with a button, a progress bar, a time estimate, a Stop button and an activity log. Photos and People are the review screens.

### Windows: double-click

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Download this repository (green **Code** button, **Download ZIP**) and unzip it, or clone it.
3. Double-click **Family Album.bat**. The first time, pick your scans folder and an empty results folder. The app opens in your browser.

From then on the container is listed in Docker Desktop under **Containers** as **family-album**:

- **Logs** shows everything the app does, with timestamps.
- **Stop** shuts it down; **Start** (or the .bat) brings it back. Long tasks pick up where they left off when you run them again.
- It starts with Docker Desktop unless you stopped it yourself.

Double-click **Family Album - change folders or update.bat** to point it at different folders or fetch the newest version. If Windows shows a blue "Windows protected your PC" box, choose **More info**, then **Run anyway**.

### Mac, Linux, or by hand

```bash
cp .env.example .env        # then set SCANS_DIR and PROJECT_DIR in it
docker compose up -d        # start;  open http://localhost:8765
docker compose logs -f      # watch what it is doing
docker compose down         # stop and remove (scans, decisions and library are kept)
```

Notes:

- Your scans are mounted read-only, so the container cannot change them.
- The library and videos appear in the results folder under `library`.
- For video music, put audio files in a `music` folder inside the results folder; they then appear in the Music list.
- The app is published to this computer only (`127.0.0.1`).
- Command line use still works: `docker exec -it family-album farchive status`.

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

### Album pages

Scan a whole album page and the analysis splits it into its separate prints. Each print becomes its own picture to review, and the page itself is kept under **Left out** so nothing is lost.

- **Finding the prints.** Patterned album paper is recognised by its repeating pattern: wherever the pattern is missing, a print or caption strip is lying on the page. This finds white-bordered and pale prints as well as dark ones. Overlapping prints are separated where the outline steps.
- **Captions.** Typed or printed caption strips are read with Tesseract and attached to the nearest print, preferring the print directly above the strip. A year in a caption ("Terry, Easter 1951") dates the picture and outranks folder names. Captions appear in the review screen, where you can correct them, in the library files' description, in `manifest.csv`, and on the video.
- **What to check.** Captions are a best guess: a strip between two prints goes to the one above. A very pale or torn print can come out cut short; if a page splits badly, open the page under **Left out**, crop it by hand and approve it as one picture.
- **Plain paper.** Black or other plain album pages, and several loose prints scanned together, are split when at least two clean rectangles of similar size stand apart on the paper. Prints may be tilted. Prints that touch or overlap each other can come out as one box, and a page with almost no paper showing may not be recognised: fix those on the **Album pages** screen, or use **Split into pictures** on the scan. Handwritten captions on plain pages are not read.
- Untick the option on the Home page, or use `--pages never`, to treat every scan as a single picture.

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

### Fixing a split, re-running, and learning

- **Split into pictures / Change the split.** On any scan, drag a box around each picture on the left-hand image and press **Save split**. Each box becomes its own picture; a box that matches an earlier picture keeps its caption and year. **Find automatically** runs the automatic splitter again; saving with no boxes makes the scan one picture again. A split you drew by hand is never redone automatically. From a picture cut from a page, **Open its page** takes you to the page.
- **Re-run auto.** Runs the automatic crop, rotation check and enhancement on that one picture again, for example after changing a split or after an update.
- **Note.** Type what was wrong with a proposal; notes go into the correction report.
- **Learning.** The detection rules are fixed code, so they do not change on their own. What adapts is your preferences: when you adjust proposals and approve them, the tool works out your usual enhancement strength (and whether you keep the colour and contrast fixes) and whether you trim crops tighter or looser, once there are at least five similar changes. New proposals use them, and unreviewed pictures pick them up the next time you press Analyse. The Home page shows what has been learned.
- **Correction report.** **Save correction report** on the Home page writes a zip into the `feedback` folder of your results folder: every proposal you had to change (before and after), your notes, hand-made splits, and small copies of up to 80 of those pictures. It stays on your computer unless you send it; it is the material needed to improve the detection rules in a later version.

- **Album pages screen.** The **Album pages** tab shows every page scan with a numbered box over each picture cut from it (green: approved, grey: to review, red dashed: left out). Anything photo-sized on the page that is in no box is marked with a dashed amber area, and **Possible missed pictures** lists only those pages. Click a page to adjust: drag a box to move it, a corner to resize it, the × to remove it, drag on the page to add one, or click an amber area to add it. **Save split** cuts the pictures again: boxes you did not move keep their review, caption and year; new or changed boxes get a fresh proposal. **Looks right** marks a page as checked. Pages you split by hand or marked as checked are never re-split automatically.

- **Re-check unapproved pictures.** On the Home page, **Re-check now** runs the automatic rotation, crop, enhancement and page splitting again on every picture you have not approved or adjusted. Approved, kept, left-out and hand-adjusted pictures are not touched, nor are pages whose pictures you have started reviewing. Tick **Do this every time Family Album starts** to have it run at each start.

### Reviewing faster

- **Quick approve.** On the Photos page, **Quick approve** shows the pictures still to review sixteen at a time, four across and four down. Everything is ticked except pictures carrying a warning. Click a picture to untick or tick it, then **Approve selected** (or Enter) approves the ticked ones and shows the next sixteen. Unticked pictures stay under To review. **Open** on a picture takes you to the full editor and back.
- **Select many.** **Select** turns the grid into a pick list: click pictures, Shift-click for a range, or use **Select this page** / **Select all shown**. Then **Approve**, **Back to review**, **Leave out**, or **Re-run page split + crop and fix**. The re-run checks each scan for separate pictures again and proposes rotation, crop and enhancement afresh, whatever state the pictures were in (it works from the Left out and Approved lists too); they come back under To review.
- **Album pages to the end.** A page is finished when it is checked and none of its pictures is still waiting. **Not finished** on the Album pages screen lists the rest, and **Approve page** in the page editor approves every waiting picture on the page, marks it checked and moves to the next.

### Duplicates

**Find duplicates** (Home or the Duplicates page) compares every picture as it will be exported and groups those that show the same photograph: a print scanned twice, a print on an album page and loose, copies of a file. Each group is shown best copy first (largest scan). Click a picture to switch it between kept and left out, press **Keep only the first**, or **Not duplicates** to dismiss the group for good. Nothing is deleted: the other copies are only marked as left out. It tolerates different crops, small tilts and exposure, but not a mirrored copy or a heavily cropped one.

### People and dates

`farchive faces` groups faces that look alike. On the People page:

1. Type a name for each group you care about.
2. Make each person one identity: a toddler and the same person at forty usually land in different groups. Tick **same person** on those groups and press **Merge into one person** (if they carry different names you choose which to keep), or simply give them the same name. The person then appears as one card, youngest faces first, and the merge survives later face searches.
3. Click a face to remove it from a group it does not belong in.
4. Add each person's birth year, then press **Update date estimates**.

The year of each picture comes from, in order of trust:

1. a year you typed in the review screen
2. a year in a folder or file name, for example `Slides/1974 Cornwall/`
3. an estimate: birth year + apparent age of the named people in it, blended with the rest of its folder (a box of slides is usually from one or two years)

Estimated years show as "c. 1974" in the video. **Treat them as a first guess.** Age-from-a-face is often ten years out for adults and worse on old black-and-white prints. Children are much more reliable. The most effective thing you can do is put a year in folder names when you know it, then fix the handful that look out of order.

### The library

**Build library** (or `farchive export`) writes to `<project>/library`. Choose the folder layout on the Home page (or `--layout`):

```
Same folders as the scans (default, "source")     library/1975 Wedding/scan0042.jpg
Scan folders with a year inside ("source_year")   library/1975 Wedding/1975/scan0042.jpg
By decade and year ("date")                       library/1970s/1975/1975_scan0042.jpg
manifest.csv   one row per picture: original file, library file, year, where the year came from, people, recipe
```

- **It only does what changed.** Each run writes just the pictures that are new or that you changed since the last run (a new crop, a new year, a caption). Go back to an approved picture, adjust it, build again: that one file is replaced, the rest are reported as unchanged.
- **Adding scans later.** Drop new files into the scans folder and press Analyse: only the new files are analysed, and nothing you already reviewed is touched. Build library then writes only those.
- **Changing the layout** moves the existing files to their new folders instead of making them again, and removes folders left empty.
- `--format tiff` keeps 16-bit depth for archival copies; the default is high quality JPEG. The scan's colour profile is embedded in JPEGs.
- With exiftool installed, each copy gets its year and the names of the people in it, so Apple Photos, digiKam, Immich and similar apps can sort and search the library.
- Export only writes inside the library folder. If you un-approve a picture, its copy is removed. Your scans are untouched throughout.

### Your own order, folder names and numbered files

The **Order** page shows the exported library: folders on the left, the pictures of the selected folder on the right, each with its place in the whole library (counted through the folders from 1).

- Drag folders into the order you want, and type a new name for any folder (use `/` for a folder inside a folder).
- Drag pictures into order inside a folder. Click pictures to select several (Shift-click for a range) and drag them together, or use **To start** / **To end**. **Sort folder by year** and **Sort folder by name** give a starting point.
- **Picture size** (Small to Extra large) sets how big the thumbnails are; your choice is remembered. **Select all** and **Clear** work on the open folder.
- Double-click a picture, or press **Open** on it, to see it large with the full editor: adjust the crop, rotate, change the caption. The arrows step through the folder in your order. A picture you adjust is counted as a file to make again.
- **Moving a long way.** Dragging near the top or bottom of the window scrolls. Or select pictures and press **Move here** on the picture they should go in front of, or type the place number shown on the pictures into **Move to place** and press Go.
- **Saving you can see.** A badge shows *Saving...*, *Saved* with the time, or *NOT SAVED*. If a save fails or hangs, a red bar says why, the page stops accepting changes until **Try again** succeeds, and the browser warns before you leave with unsaved changes.
- **Adjusted pictures update themselves.** When you close the editor after changing an approved picture (crop, rotation, caption), only those library files are made again, in place; no full build runs. If another task is running, they are picked up by the next build.
- Every change is saved at once, but the library is not touched until you press **Approve and rename library files**. Then each file gets a five-digit number in front of its name, `00001_`, `00002_`, ... in your order through all folders, and the folders get their new names. Files are renamed and moved, not made again.
- `manifest.csv` lists the files in that order with their numbered names.
- Pictures approved later join the end of their folder, and the numbers after them shift on the next build. **Remove numbers** takes the numbers off again and keeps your order.

Import the library into a video editor sorted by name and the pictures arrive in your order.

### Quality check

**Run quality check** on the Home page looks for photographs about to be lost, and changes nothing:

- scans treated as one picture that look like they hold several (a missed page of prints)
- pictures you left out, or flagged for deletion, of which no other copy is kept
- album pages with something photo-sized in no box, and pages not finished
- pictures still to review, and approved pictures not yet in the library

Each finding is a button that opens exactly those pictures, where **Select** lets you send them back to review or re-run them. The first check works on the small working copies, so it finds prints on plain paper; patterned album paper is recognised when the scan is analysed.

### Deleting scans you do not want

**Flag for deletion** (in the editor, or for many pictures with Select) only marks a picture. Then, on the Home page:

- **Remove their library copies now** deletes the exported copies.
- The scans are **moved, not destroyed**: double-click **Family Album - remove flagged scans.bat** (the app in Docker can only read the scans folder). It lists what is flagged, asks you to type YES, and moves those files into `deleted-scans` inside the results folder, keeping their sub-folders. Look through it and delete that folder yourself when you are sure. Without Docker: `farchive purge --yes`.
- A picture cut from an album page has no scan of its own: only its library copy goes, the page stays.

### The video

```bash
farchive video --title "Our Family" --music song.mp3      # everything, in date order
farchive video --years 1960-1985 --max 300 --seconds 4     # a slice, at most 300 pictures
farchive video --person "Dad"                              # one person, eyes aligned, youngest to oldest
```

Output is a 1080p, 24 frames a second H.264 `.mp4` that plays on phones, TVs and in messaging apps. Rendering time is nearly all video encoding and grows with the length: at 4.5 seconds a picture, 2,000 pictures make a 2.5 hour video. On the Home page, **Seconds per picture** shortens it and **Fast draft** renders at 720p, about twice as quick, for checking the order before the final run.

**Video options** on the Home page are saved with the project:

- **Opening and closing**: title slide on or off, its second line (the span of years unless you type one), and an optional closing slide.
- **Picture order**: once you have set an order on the Order page, the video follows it, folder by folder, without being told. You can also force oldest-first by year. In your own order the section slides show your folder names.
- **Section slides**: one before each decade, each year or each library folder (showing the folder's name), or none.
- **On each picture**: caption, year, the names of the people recognised in it, and the text size.
- **Movement**: the slow zoom on or off, and the cross-fade length (0 gives straight cuts).
- **Which pictures**: a range of years, and a maximum number spread evenly over the years.
- **Seconds per picture** for the family video and **Seconds per face** for a person's video. Use `--size 3840x2160` for 4K and `--font /path/to/font.ttf` to change the title typeface. Use music you have the right to share.

## How non-destructive works

- The scans folder is never opened for writing by analyse, review, export or video. `init` refuses to put the project or library inside it. The one exception is the step you run yourself to remove scans you flagged for deletion, which moves them to a holding folder.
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
| Tesseract | Apache-2.0 (separate program) |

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
