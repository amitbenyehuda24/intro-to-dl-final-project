"""Build notebooks/extract_gps_colab.ipynb with src/extract_gps.py embedded.

The notebook is self-contained: it writes the script into the Colab VM, so
nobody has to copy the project code into Drive. Re-run this after every change
to src/extract_gps.py (a test fails if the notebook is out of date):

    python notebooks/build_colab_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "extract_gps.py"
NOTEBOOK = ROOT / "notebooks" / "extract_gps_colab.ipynb"
WRITEFILE_HEADER = "%%writefile /content/extract_gps.py\n"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str, title: str | None = None) -> dict:
    meta = {"cellView": "form"} if title else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


INTRO = """
# Extract GPS labels from the team's Google Drive folder

Reads the EXIF of every photo in the shared Drive folder and writes `labels.csv`
and `labels_map.html` back into Drive, next to the photos folder.

**How to run**
1. Set `PHOTOS_DIR` in the config cell to the shared photos folder.
2. Runtime > Run all. Allow the Drive access prompt.
3. Re-run whenever new photos are uploaded.

**If the folder was shared with you** (it is under "Shared with me", not in your
own Drive): in Drive, right-click it > Organise > Add shortcut > My Drive.
Colab cannot see "Shared with me" otherwise. A Shared drive is under
`/content/drive/Shareddrives/<drive name>/`.

**Upload rules for the team:** original files from the Drive app or
drive.google.com, phone upright, 4:3, no zoom, no special modes, location on.
Never send photos through WhatsApp/Telegram: they strip the GPS.
After the first upload from each phone, check the per-person table: if all of a
person's photos have no GPS, their upload path removed the location.
"""

MOUNT = """
from google.colab import drive
drive.mount('/content/drive')
"""

CONFIG = """
# --- config ---------------------------------------------------------------
# The shared photos folder (searched recursively; one subfolder per person is ideal).
PHOTOS_DIR = '/content/drive/MyDrive/campus_photos'
# Where labels.csv and labels_map.html go. None = a folder next to PHOTOS_DIR
# named '<photos folder>_labels' (kept outside the photos folder on purpose).
OUT_DIR = None
# Fixed reference point for x_m / y_m. Leave None on the first run, then paste
# the two values the summary prints, so coordinates stay stable as photos are added.
REF_LAT, REF_LON = None, None
# Parallel reads: each file read is a network fetch from Drive.
WORKERS = 16
"""

CHECK = """
from pathlib import Path

photos = Path(PHOTOS_DIR)
if not photos.is_dir():
    # Help find the right path: look for a folder with the same name.
    hits = []
    for root in (Path('/content/drive/MyDrive'), Path('/content/drive/Shareddrives')):
        if root.is_dir():
            for pattern in ('*', '*/*', '*/*/*'):
                hits += [p for p in root.glob(pattern) if p.is_dir() and p.name == photos.name]
    hint = ('\\n'.join(f'  {p}' for p in hits) if hits else
            '  none found. If it is under "Shared with me", add a shortcut to My Drive first.')
    raise FileNotFoundError(f'Photos folder not found: {photos}\\nFolders named {photos.name!r}:\\n{hint}')

out_dir = Path(OUT_DIR) if OUT_DIR else photos.parent / f'{photos.name}_labels'
out_dir.mkdir(parents=True, exist_ok=True)
csv_path, map_path = out_dir / 'labels.csv', out_dir / 'labels_map.html'
print('photos :', photos)
print('output :', out_dir)
"""

INSTALL = """
%pip install -q pillow-heif folium
"""

RUN = """
import importlib, sys
sys.path.insert(0, '/content')
import extract_gps
importlib.reload(extract_gps)  # pick up the freshly written script on re-runs

argv = [str(photos), str(csv_path), '--map', str(map_path), '--workers', str(WORKERS)]
if REF_LAT is not None:
    argv += ['--ref-lat', str(REF_LAT), '--ref-lon', str(REF_LON)]
extract_gps.main(argv)
"""

TABLES = """
import pandas as pd

df = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
df['person'] = df['path'].str.split('/').str[0].where(df['path'].str.contains('/'), '(top level)')

# Per person (top-level subfolder): how many photos, how many usable.
per_person = df.groupby('person').agg(
    images=('path', 'size'),
    with_gps=('lat', lambda s: (s != '').sum()),
    clean=('flags', lambda s: (s == '').sum()),
    portrait=('shape', lambda s: (s == 'portrait').sum()),
    landscape=('shape', lambda s: (s == 'landscape').sum()),
)
display(per_person)

# Every row with a problem.
display(df.loc[df['flags'] != '', ['path', 'flags', 'duplicate_of', 'shape', 'model']])
"""

MAP = """
# Interactive map: one colour per phone, arrow = compass heading,
# faint circle = reported GPS accuracy. Points inside buildings are bad labels.
from IPython.display import HTML, display
if map_path.exists():
    display(HTML(map_path.read_text(encoding='utf-8')))
"""


def build() -> dict:
    script = SCRIPT.read_text(encoding="utf-8")
    cells = [
        md(INTRO),
        code(MOUNT),
        code(CONFIG),
        code(CHECK),
        code(INSTALL),
        md("The extraction script (generated from `src/extract_gps.py`, do not edit here)."),
        {"cell_type": "code", "metadata": {"cellView": "form"}, "execution_count": None,
         "outputs": [], "source": (WRITEFILE_HEADER + script).splitlines(True)},
        code(RUN),
        code(TABLES),
        code(MAP),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"colab": {"provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "cells": cells,
    }


def embedded_script(notebook: dict) -> str:
    """Return the script text embedded in a built notebook."""
    for cell in notebook["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and src.startswith(WRITEFILE_HEADER):
            return src[len(WRITEFILE_HEADER):]
    raise ValueError("no %%writefile cell found")


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {NOTEBOOK}")
