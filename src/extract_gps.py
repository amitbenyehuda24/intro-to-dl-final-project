"""Extract GPS labels and capture metadata from the EXIF of phone photos.

Walks a folder recursively, reads every .jpg/.jpeg/.heic/.heif image and
writes one CSV row per image: signed decimal latitude/longitude, altitude,
compass heading, GPS accuracy, capture time, phone, image geometry, and local
metric coordinates (x east, y north, in metres) around a reference point.

Nothing is dropped silently: problematic images stay in the table with a
`flags` value (missing_gps, not_4_3, digital_zoom, missing_heading,
duplicate, read_error).

The input folder can be a shared Google Drive folder: mounted in Colab
(/content/drive/MyDrive/...) or synced by Google Drive for desktop ("G:/My Drive/...").
Files are read in parallel (--workers) because each read is a network fetch there,
and the same photo uploaded twice by different teammates is flagged `duplicate`.

Usage:
    python src/extract_gps.py data/raw labels.csv
    python src/extract_gps.py data/raw labels.csv --map map.html
    python src/extract_gps.py data/raw labels.csv --ref-lat 31.2622 --ref-lon 34.8035
    python src/extract_gps.py /content/drive/MyDrive/campus_photos labels.csv --workers 16
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from PIL import Image

EARTH_RADIUS_M = 6371008.8  # mean Earth radius (IUGG)

JPEG_EXTS = {".jpg", ".jpeg"}
HEIC_EXTS = {".heic", ".heif"}

# EXIF tag ids
IFD_EXIF = 0x8769
IFD_GPS = 0x8825
TAG_MAKE = 0x010F
TAG_MODEL = 0x0110
TAG_ORIENTATION = 0x0112
TAG_DATETIME = 0x0132
TAG_DATETIME_ORIGINAL = 0x9003
TAG_OFFSET_TIME_ORIGINAL = 0x9011
TAG_SUBSEC_TIME_ORIGINAL = 0x9291
TAG_FOCAL_LENGTH = 0x920A
TAG_DIGITAL_ZOOM = 0xA404
TAG_FOCAL_35MM = 0xA405
GPS_LAT_REF, GPS_LAT, GPS_LON_REF, GPS_LON = 1, 2, 3, 4
GPS_ALT_REF, GPS_ALT = 5, 6
GPS_IMG_DIR_REF, GPS_IMG_DIR = 16, 17
GPS_H_POS_ERROR = 31

FLAG_MISSING_GPS = "missing_gps"
FLAG_NOT_4_3 = "not_4_3"
FLAG_DIGITAL_ZOOM = "digital_zoom"
FLAG_MISSING_HEADING = "missing_heading"
FLAG_DUPLICATE = "duplicate"
FLAG_READ_ERROR = "read_error"

ASPECT_TOLERANCE = 0.01  # relative deviation allowed from 4:3

COLUMNS = [
    "path",
    "lat",
    "lon",
    "x_m",
    "y_m",
    "altitude_m",
    "img_direction_deg",
    "img_direction_ref",
    "h_error_m",
    "datetime",
    "make",
    "model",
    "width",
    "height",
    "orientation",
    "shape",
    "focal_length_mm",
    "focal_length_35mm",
    "digital_zoom_ratio",
    "file_size",
    "flags",
    "duplicate_of",
]


# --------------------------------------------------------------------------
# Pure helpers (unit tested)
# --------------------------------------------------------------------------

def to_float(value) -> float | None:
    """Convert an EXIF number (rational, (num, den) tuple, int, float) to float.

    Returns None for missing values, zero denominators and non-finite results.
    """
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2:
            num, den = value
            if den == 0:
                return None
            result = float(num) / float(den)
        else:
            result = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return result if math.isfinite(result) else None


def dms_to_decimal(dms, ref) -> float | None:
    """Convert EXIF (degrees, minutes, seconds) plus a hemisphere ref to
    signed decimal degrees. South and West are negative.

    Returns None if any part is unreadable.
    """
    try:
        parts = [to_float(p) for p in dms]
    except TypeError:
        return None
    if len(parts) != 3 or any(p is None for p in parts):
        return None
    deg, minutes, seconds = parts
    decimal = abs(deg) + minutes / 60.0 + seconds / 3600.0
    ref_str = clean_str(ref).upper()
    if ref_str in ("S", "W") or deg < 0:
        decimal = -decimal
    return decimal


def latlon_to_local_xy(lat, lon, ref_lat, ref_lon) -> tuple[float, float]:
    """Equirectangular projection to local metres around (ref_lat, ref_lon).

    x points east, y points north. The error is negligible (centimetres)
    over the few hundred metres of a campus.
    """
    x = math.radians(lon - ref_lon) * math.cos(math.radians(ref_lat)) * EARTH_RADIUS_M
    y = math.radians(lat - ref_lat) * EARTH_RADIUS_M
    return x, y


def local_xy_to_latlon(x, y, ref_lat, ref_lon) -> tuple[float, float]:
    """Inverse of latlon_to_local_xy."""
    lat = ref_lat + math.degrees(y / EARTH_RADIUS_M)
    lon = ref_lon + math.degrees(x / (EARTH_RADIUS_M * math.cos(math.radians(ref_lat))))
    return lat, lon


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance in metres (same sphere as the projection)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def is_4_3(width, height, tolerance=ASPECT_TOLERANCE) -> bool:
    """True for 4:3 and 3:4 (phone held upright) within the tolerance."""
    if not width or not height:
        return False
    ratio = max(width, height) / min(width, height)
    return abs(ratio - 4.0 / 3.0) <= tolerance * (4.0 / 3.0)


def display_shape(width, height, orientation) -> str:
    """'portrait' or 'landscape' as the photo is shown, after EXIF rotation.

    JPEGs keep the sensor's pixel layout and say how to rotate it in the
    orientation tag (5-8 mean a 90 degree turn). pillow-heif already applies
    the rotation to HEIC photos and resets the tag to 1, so the same rule
    works for both.
    """
    if not width or not height:
        return ""
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    if width == height:
        return "square"
    return "portrait" if height > width else "landscape"


def clean_str(value) -> str:
    """EXIF strings often carry NUL padding or arrive as bytes."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="ignore")
    return str(value).replace("\x00", "").strip()


def exif_datetime_to_iso(value, offset=None) -> str:
    """'2026:12:18 10:30:00' (+ optional '+02:00') -> ISO 8601 string."""
    text = clean_str(value)
    if not text:
        return ""
    try:
        parsed = datetime.strptime(text[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return ""
    iso = parsed.isoformat()
    offset = clean_str(offset)
    if len(offset) == 6 and offset[0] in "+-" and offset[3] == ":":
        iso += offset
    return iso


# --------------------------------------------------------------------------
# EXIF reading
# --------------------------------------------------------------------------

def enable_heic() -> bool:
    """Register the HEIC opener if pillow-heif is installed."""
    try:
        import pillow_heif
    except ImportError:
        return False
    pillow_heif.register_heif_opener()
    return True


def find_images(root: Path, heic_ok: bool) -> tuple[list[Path], list[Path]]:
    """Return (images to read, HEIC files skipped because pillow-heif is missing)."""
    images, skipped = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith("._"):
            continue  # "._x.jpg" are macOS metadata files, not photos
        ext = path.suffix.lower()
        if ext in JPEG_EXTS:
            images.append(path)
        elif ext in HEIC_EXTS:
            (images if heic_ok else skipped).append(path)
    return images, skipped


def read_image(path: Path, root: Path) -> dict:
    """Read one image into a row dict. Never raises: failures become a flag."""
    row = {col: "" for col in COLUMNS}
    row["path"] = path.relative_to(root).as_posix()
    flags = []
    try:
        row["file_size"] = path.stat().st_size
        with Image.open(path) as img:
            width, height = img.size
            exif = img.getexif()
            exif_ifd = exif.get_ifd(IFD_EXIF)
            gps = exif.get_ifd(IFD_GPS)
    except Exception as exc:  # corrupt file, unsupported variant, ...
        row["flags"] = FLAG_READ_ERROR
        row["_error"] = f"{type(exc).__name__}: {exc}"
        return row

    row["width"], row["height"] = width, height
    row["make"] = clean_str(exif.get(TAG_MAKE))
    row["model"] = clean_str(exif.get(TAG_MODEL))
    orientation = exif.get(TAG_ORIENTATION)
    row["orientation"] = orientation if isinstance(orientation, int) else ""
    row["shape"] = display_shape(width, height, row["orientation"])
    row["_subsec"] = clean_str(exif_ifd.get(TAG_SUBSEC_TIME_ORIGINAL))
    row["datetime"] = exif_datetime_to_iso(
        exif_ifd.get(TAG_DATETIME_ORIGINAL) or exif.get(TAG_DATETIME),
        exif_ifd.get(TAG_OFFSET_TIME_ORIGINAL),
    )
    focal = to_float(exif_ifd.get(TAG_FOCAL_LENGTH))
    row["focal_length_mm"] = "" if focal is None else round(focal, 3)
    focal35 = to_float(exif_ifd.get(TAG_FOCAL_35MM))
    row["focal_length_35mm"] = "" if not focal35 else round(focal35, 1)
    zoom = to_float(exif_ifd.get(TAG_DIGITAL_ZOOM))
    row["digital_zoom_ratio"] = "" if zoom is None else round(zoom, 3)

    lat = dms_to_decimal(gps.get(GPS_LAT, ()), gps.get(GPS_LAT_REF))
    lon = dms_to_decimal(gps.get(GPS_LON, ()), gps.get(GPS_LON_REF))
    valid = (
        lat is not None
        and lon is not None
        and -90 <= lat <= 90
        and -180 <= lon <= 180
        and not (lat == 0 and lon == 0)  # "null island" = no fix
    )
    if valid:
        row["lat"], row["lon"] = round(lat, 8), round(lon, 8)
    else:
        flags.append(FLAG_MISSING_GPS)

    altitude = to_float(gps.get(GPS_ALT))
    if altitude is not None:
        alt_ref = gps.get(GPS_ALT_REF)
        if isinstance(alt_ref, bytes):
            alt_ref = alt_ref[0] if alt_ref else 0
        if alt_ref == 1:  # 1 = below sea level
            altitude = -altitude
        row["altitude_m"] = round(altitude, 2)

    heading = to_float(gps.get(GPS_IMG_DIR))
    if heading is not None and 0 <= heading <= 360:
        row["img_direction_deg"] = round(heading % 360, 2)
        row["img_direction_ref"] = clean_str(gps.get(GPS_IMG_DIR_REF)).upper()
    else:
        flags.append(FLAG_MISSING_HEADING)

    h_error = to_float(gps.get(GPS_H_POS_ERROR))
    if h_error is not None and h_error >= 0:
        row["h_error_m"] = round(h_error, 2)

    if not is_4_3(width, height):
        flags.append(FLAG_NOT_4_3)
    if zoom is not None and zoom > 1.0 + 1e-6:
        flags.append(FLAG_DIGITAL_ZOOM)

    row["flags"] = ";".join(flags)
    return row


def flag_duplicates(rows) -> None:
    """Flag the same photo uploaded more than once (e.g. by two teammates).

    Two files are the same photo when capture time (to the sub-second), phone
    and file size all match. Duplicates would leak between train and
    validation. The first path (sorted) is kept clean; later copies get the
    `duplicate` flag and `duplicate_of` = the kept path.
    """
    first_seen = {}
    for r in rows:
        if not r["datetime"] or FLAG_READ_ERROR in r["flags"]:
            continue
        key = (r["datetime"], r.get("_subsec", ""), r["make"], r["model"], r["file_size"])
        if key in first_seen:
            r["duplicate_of"] = first_seen[key]
            r["flags"] = ";".join(f for f in (r["flags"], FLAG_DUPLICATE) if f)
        else:
            first_seen[key] = r["path"]


def read_all(images, root: Path, workers: int, progress_every: int = 200) -> list[dict]:
    """Read every image, in parallel threads, keeping the input order."""
    rows = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, row in enumerate(pool.map(lambda p: read_image(p, root), images), 1):
            rows.append(row)
            if i % progress_every == 0 and i < len(images):
                print(f"  read {i}/{len(images)} images...", flush=True)
    return rows


def add_local_coordinates(rows, ref_lat=None, ref_lon=None):
    """Fill x_m / y_m for rows with GPS. Returns the reference used (or None)."""
    located = [r for r in rows if r["lat"] != ""]
    if not located:
        return None
    if ref_lat is None:
        ref_lat = sum(r["lat"] for r in located) / len(located)
    if ref_lon is None:
        ref_lon = sum(r["lon"] for r in located) / len(located)
    for r in located:
        x, y = latlon_to_local_xy(r["lat"], r["lon"], ref_lat, ref_lon)
        r["x_m"], r["y_m"] = round(x, 3), round(y, 3)
    return ref_lat, ref_lon


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def write_csv(rows, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def phone_name(row) -> str:
    name = f"{row['make']} {row['model']}".strip()
    return name or "unknown"


def print_summary(rows, skipped_heic, reference, ref_is_default) -> None:
    print()
    print(f"Images read: {len(rows)}")
    if skipped_heic:
        print(f"HEIC files skipped (pillow-heif not installed): {len(skipped_heic)}")

    print("Per phone model:")
    for name, count in Counter(phone_name(r) for r in rows).most_common():
        print(f"  {name}: {count}")

    print("Photo shape after rotation:")
    for shape, count in Counter(r["shape"] or "unknown" for r in rows).most_common():
        print(f"  {shape}: {count}")

    flag_counts = Counter(f for r in rows for f in r["flags"].split(";") if f)
    print("Flags:")
    for flag in (FLAG_MISSING_GPS, FLAG_NOT_4_3, FLAG_DIGITAL_ZOOM,
                 FLAG_MISSING_HEADING, FLAG_DUPLICATE, FLAG_READ_ERROR):
        print(f"  {flag}: {flag_counts.get(flag, 0)}")
    print(f"  (clean rows: {sum(1 for r in rows if not r['flags'])})")

    for flag, title in ((FLAG_MISSING_GPS, "Images without GPS"),
                        (FLAG_READ_ERROR, "Images that could not be read")):
        bad = [r for r in rows if flag in r["flags"].split(";")]
        if bad:
            print(f"{title}:")
            for r in bad:
                detail = f"  ({r['_error']})" if r.get("_error") else ""
                print(f"  {r['path']}{detail}")
    dups = [r for r in rows if r["duplicate_of"]]
    if dups:
        print("Duplicate uploads (same photo twice):")
        for r in dups:
            print(f"  {r['path']}  =  {r['duplicate_of']}")

    located = [r for r in rows if r["lat"] != ""]
    if located:
        lats = [r["lat"] for r in located]
        lons = [r["lon"] for r in located]
        print(f"Bounding box: lat {min(lats):.6f} .. {max(lats):.6f}, "
              f"lon {min(lons):.6f} .. {max(lons):.6f}")
        height = haversine_m(min(lats), min(lons), max(lats), min(lons))
        width = haversine_m(min(lats), min(lons), min(lats), max(lons))
        print(f"  extent: {width:.1f} m east-west, {height:.1f} m north-south")
        ref_lat, ref_lon = reference
        source = "dataset mean" if ref_is_default else "from CLI"
        print(f"Reference point for x_m/y_m ({source}): "
              f"--ref-lat {ref_lat:.8f} --ref-lon {ref_lon:.8f}")
        if ref_is_default:
            print("  NOTE: the mean moves when photos are added. Pass these two "
                  "flags on later runs to keep x_m/y_m stable.")
    else:
        print("No image had usable GPS: x_m/y_m are empty and no map is drawn.")


MAP_COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
              "#a65628", "#f781bf", "#17becf", "#666666", "#bcbd22"]
ARROW_LENGTH_M = 6.0


def write_map(rows, out_path: Path, reference) -> bool:
    """Plot located images on an interactive map. Returns False if folium is missing."""
    try:
        import folium
    except ImportError:
        return False
    located = [r for r in rows if r["lat"] != ""]
    ref_lat, ref_lon = reference
    fmap = folium.Map(location=[ref_lat, ref_lon], zoom_start=18, max_zoom=22,
                      tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap",
                     max_zoom=22, max_native_zoom=19).add_to(fmap)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/"
              "World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite",
        max_zoom=22, max_native_zoom=19,
    ).add_to(fmap)

    phones = sorted({phone_name(r) for r in located})
    colors = {p: MAP_COLORS[i % len(MAP_COLORS)] for i, p in enumerate(phones)}
    groups = {p: folium.FeatureGroup(name=f"{p} ({colors[p]})") for p in phones}

    for r in located:
        phone = phone_name(r)
        color = colors[phone]
        popup = "<br>".join(
            f"<b>{key}</b>: {r[key]}" for key in
            ("path", "datetime", "lat", "lon", "x_m", "y_m", "img_direction_deg",
             "h_error_m", "flags") if r[key] != ""
        )
        folium.CircleMarker(
            [r["lat"], r["lon"]], radius=5, color=color, weight=2,
            fill=True, fill_color=color, fill_opacity=0.8,
            popup=folium.Popup(popup, max_width=350), tooltip=r["path"],
        ).add_to(groups[phone])
        if r["h_error_m"] != "":
            folium.Circle([r["lat"], r["lon"]], radius=float(r["h_error_m"]),
                          color=color, weight=1, fill=False,
                          opacity=0.4).add_to(groups[phone])
        if r["img_direction_deg"] != "":
            # Heading is clockwise from north: east = sin, north = cos.
            x0, y0 = latlon_to_local_xy(r["lat"], r["lon"], ref_lat, ref_lon)

            def point(bearing_deg, length, base=(x0, y0)):
                b = math.radians(bearing_deg)
                return list(local_xy_to_latlon(base[0] + length * math.sin(b),
                                               base[1] + length * math.cos(b),
                                               ref_lat, ref_lon))

            heading = float(r["img_direction_deg"])
            b = math.radians(heading)
            tip_xy = (x0 + ARROW_LENGTH_M * math.sin(b), y0 + ARROW_LENGTH_M * math.cos(b))
            tip = list(local_xy_to_latlon(*tip_xy, ref_lat, ref_lon))
            folium.PolyLine(
                [[r["lat"], r["lon"]], tip,
                 point(heading + 150, 2.0, tip_xy), tip,
                 point(heading - 150, 2.0, tip_xy)],
                color=color, weight=2, opacity=0.9,
            ).add_to(groups[phone])

    for group in groups.values():
        group.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    if located:
        lats = [r["lat"] for r in located]
        lons = [r["lon"] for r in located]
        if max(lats) > min(lats) or max(lons) > min(lons):
            fmap.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]],
                            padding=(30, 30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmap.save(str(out_path))
    return True


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract GPS labels and metadata from the EXIF of phone photos.")
    parser.add_argument("input_dir", type=Path, help="folder with photos (searched recursively)")
    parser.add_argument("output_csv", type=Path, help="CSV file to write")
    parser.add_argument("--ref-lat", type=float, default=None,
                        help="reference latitude for x_m/y_m (default: dataset mean)")
    parser.add_argument("--ref-lon", type=float, default=None,
                        help="reference longitude for x_m/y_m (default: dataset mean)")
    parser.add_argument("--map", type=Path, default=None, metavar="OUT.html",
                        help="also write an interactive map of the points (needs folium)")
    parser.add_argument("--workers", type=int, default=8,
                        help="parallel file reads; raise to 16-32 on a Google Drive mount "
                             "(default: 8)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.input_dir.is_dir():
        print(f"ERROR: input folder not found: {args.input_dir}", file=sys.stderr)
        return 2
    if (args.ref_lat is None) != (args.ref_lon is None):
        print("ERROR: pass both --ref-lat and --ref-lon, or neither.", file=sys.stderr)
        return 2

    heic_ok = enable_heic()
    images, skipped_heic = find_images(args.input_dir, heic_ok)
    if skipped_heic:
        print(f"WARNING: {len(skipped_heic)} HEIC file(s) skipped because pillow-heif "
              f"is not installed (pip install pillow-heif):", file=sys.stderr)
        for path in skipped_heic:
            print(f"  {path.relative_to(args.input_dir).as_posix()}", file=sys.stderr)
    if not images:
        print(f"No .jpg/.jpeg/.heic images found under {args.input_dir}")

    print(f"Reading {len(images)} images with {args.workers} workers...", flush=True)
    rows = read_all(images, args.input_dir, args.workers)
    flag_duplicates(rows)
    reference = add_local_coordinates(rows, args.ref_lat, args.ref_lon)
    write_csv(rows, args.output_csv)
    print(f"Wrote {len(rows)} rows to {args.output_csv}")
    print_summary(rows, skipped_heic, reference, ref_is_default=args.ref_lat is None)

    if args.map is not None:
        if reference is None:
            print("Map not written: no image has GPS.")
        elif write_map(rows, args.map, reference):
            print(f"Wrote map to {args.map}")
        else:
            print("WARNING: map not written because folium is not installed "
                  "(pip install folium).", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
