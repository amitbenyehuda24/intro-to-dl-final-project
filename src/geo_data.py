"""Load labels.csv, clean it, split it, and load images.

Every experiment must go through this file and metrics.py, so that all runs
are measured on the same images in the same way.

The split comes from the folder names agreed by the team:

    <person>/<YYYY-MM-DD>_<day|night>_<zoneN|val|test>/IMG_0001.jpg

Sessions ending in `val` are validation, `test` is the locked internal test,
everything else is training. Never split by single image: neighbouring shots
of one spot are near-duplicates and would leak.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

BAD_FLAGS = {"missing_gps", "read_error", "duplicate", "digital_zoom", "not_4_3"}
OUTLIER_M = 1000.0  # farther than this from the median point = broken GPS
NIGHT_HOURS = (17, 6)  # used only when the folder does not say day/night

# A new spot starts when the photographer paused or moved.
SPOT_GAP_S = 12.0
SPOT_MOVE_M = 6.0
# Spots closer than this (e.g. the day and night visits) are one location.
LOCATION_RADIUS_M = 5.0


def parse_session(path: str) -> dict:
    """Person, session, lighting and split role from a relative path."""
    parts = path.split("/")
    person = parts[0].lower() if len(parts) > 1 else ""
    session = "/".join(parts[:-1])
    tokens = re.split(r"[_\-\s]+", parts[-2].lower()) if len(parts) > 1 else []
    lighting = next((t for t in tokens if t in ("day", "night")), "")
    role = next((t for t in tokens if t in ("val", "test")), "train")
    return {"person": person, "session": session, "lighting": lighting, "split": role}


def load_labels(csv_path, verbose=True) -> pd.DataFrame:
    """Read labels.csv, drop unusable rows (and say how many), add split columns."""
    df = pd.read_csv(csv_path, keep_default_na=False, dtype=str)
    flags = df["flags"].str.split(";").apply(set)
    bad = flags.apply(lambda s: bool(s & BAD_FLAGS))
    if verbose:
        for flag in sorted(BAD_FLAGS):
            n = int(flags.apply(lambda s: flag in s).sum())
            if n:
                print(f"dropped, {flag}: {n}")
    df = df[~bad].copy()
    for col in ("lat", "lon", "x_m", "y_m", "img_direction_deg", "h_error_m"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if len(df):
        dist = np.hypot(df["x_m"] - df["x_m"].median(), df["y_m"] - df["y_m"].median())
        far = dist > OUTLIER_M
        if verbose and far.any():
            print(f"dropped, more than {OUTLIER_M:.0f} m from the median point: {int(far.sum())}")
        df = df[~far].copy()

    # Local wall-clock time; the UTC offset is cut off on purpose.
    df["time"] = pd.to_datetime(df["datetime"].str.slice(0, 19), errors="coerce")
    meta = pd.DataFrame([parse_session(p) for p in df["path"]], index=df.index,
                        columns=["person", "session", "lighting", "split"])
    df = pd.concat([df, meta], axis=1)
    hour = df["time"].dt.hour
    guess = np.where(hour.isna(), "unknown",
                     np.where((hour >= NIGHT_HOURS[0]) | (hour < NIGHT_HOURS[1]), "night", "day"))
    df["lighting"] = df["lighting"].where(df["lighting"] != "", guess)
    return df.reset_index(drop=True)


def split_frames(df, val_person=None, final_test=False):
    """Return (train, evaluation) frames. The locked test is never in train."""
    split = df["split"].copy()
    if val_person:
        split[(df["person"] == val_person.lower()) & (split != "test")] = "val"
    train = df[split == "train"].reset_index(drop=True)
    evaluation = df[split == ("test" if final_test else "val")].reset_index(drop=True)
    return train, evaluation


def assign_spots(df) -> pd.DataFrame:
    """Add `spot` (one stop of the photographer), `shot` (order inside the
    spot) and `location` (spots of all sessions at the same physical place)."""
    df = df.sort_values(["session", "time", "path"]).reset_index(drop=True)
    spots, shots = [], []
    spot, shot, prev, start = -1, 0, None, None
    for row in df.itertuples():
        new = prev is None or row.session != prev.session
        if not new:
            gap = (row.time - prev.time).total_seconds()
            moved = np.hypot(row.x_m - start.x_m, row.y_m - start.y_m)
            new = gap > SPOT_GAP_S or moved > SPOT_MOVE_M
        if new:
            spot, shot, start = spot + 1, 0, row
        spots.append(spot)
        shots.append(shot)
        shot, prev = shot + 1, row
    df["spot"], df["shot"] = spots, shots

    centers, spot_to_loc = [], {}
    for sid, xy in df.groupby("spot")[["x_m", "y_m"]].median().iterrows():
        xy = xy.to_numpy()
        dists = [np.hypot(*(xy - c)) for c in centers]
        if dists and min(dists) <= LOCATION_RADIUS_M:
            spot_to_loc[sid] = int(np.argmin(dists))
        else:
            spot_to_loc[sid] = len(centers)
            centers.append(xy)
    df["location"] = df["spot"].map(spot_to_loc)
    return df


def load_image(path, height, width):
    """RGB image, turned upright, scaled to height x width.

    Upright 3:4 photos keep the whole frame; other shapes are centre-cropped.
    """
    from PIL import Image, ImageOps
    if str(path).lower().endswith((".heic", ".heif")):
        import pillow_heif
        pillow_heif.register_heif_opener()
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        return ImageOps.fit(img, (width, height), Image.Resampling.BICUBIC)
