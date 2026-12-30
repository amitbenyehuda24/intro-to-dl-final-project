"""List motion-blurred photos. Nothing is deleted or moved.

    python src/find_blurry.py photos/ blurry.csv

Camera shake wipes out the edges along one direction only, so a photo is scored
by how steep its edges are in its *weaker* direction (relative to the local
contrast, which makes day and night comparable). Low score = smeared.

The default threshold was tuned on 222 night photos sorted by eye (75 smeared,
147 kept), scored from 1600 px previews: it catches 76% of the smeared ones and
flags 5% of the kept ones; on 167 late-afternoon photos it flags 0.6%.
Tuned and measured on the same photos, so expect somewhat worse on new ones.
Look at the flagged photos before removing them.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
SIZE = 800            # long side the photo is scored at
TILE = SIZE // 12
MIN_CONTRAST = 25     # flat tiles (sky, dark areas) say nothing about blur
THRESHOLD = 0.076


def sharpness(path) -> float | None:
    """Score of one photo, or None when it has no usable edges."""
    if str(path).lower().endswith((".heic", ".heif")):
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L")
        scale = SIZE / max(img.size)
        img = img.resize((round(img.width * scale), round(img.height * scale)),
                         Image.Resampling.LANCZOS)
        a = np.asarray(img.filter(ImageFilter.GaussianBlur(1.0)), float)
    gx = np.abs(np.diff(a, axis=1))[:-1]
    gy = np.abs(np.diff(a, axis=0))[:, :-1]
    scores = []
    for y in range(0, gx.shape[0] - TILE, TILE):
        for x in range(0, gx.shape[1] - TILE, TILE):
            tile = (slice(y, y + TILE), slice(x, x + TILE))
            contrast = np.percentile(a[tile], 99) - np.percentile(a[tile], 1)
            if contrast > MIN_CONTRAST:
                steep = [np.percentile(g[tile], 99.5) / contrast for g in (gx, gy)]
                scores.append(min(steep))
    return float(np.median(scores)) if scores else None


def score_or_error(path):
    try:
        return sharpness(path), ""
    except Exception as e:  # one broken file must not stop the run
        return None, f"{type(e).__name__}: {e}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="List motion-blurred photos (deletes nothing).")
    p.add_argument("photos", type=Path)
    p.add_argument("output_csv", type=Path)
    p.add_argument("--threshold", type=float, default=THRESHOLD,
                   help="higher flags more photos (default %(default)s)")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)

    paths = sorted(f for f in args.photos.rglob("*") if f.suffix.lower() in EXTENSIONS)
    if not paths:
        print(f"no photos in {args.photos}")
        return 1
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(score_or_error, paths, chunksize=4))
    rows = []
    for path, (score, error) in zip(paths, results):
        status = ("error" if error else "no_edges" if score is None
                  else "blurry" if score < args.threshold else "ok")
        rows.append((path.relative_to(args.photos).as_posix(),
                     "" if score is None else f"{score:.4f}", status, error))
    rows.sort(key=lambda r: float(r[1] or -1))
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("path", "sharpness", "status", "error"), *rows])
    for status in ("blurry", "ok", "no_edges", "error"):
        print(f"{status}: {sum(r[2] == status for r in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
