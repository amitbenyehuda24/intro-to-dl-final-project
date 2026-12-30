"""Generate tiny synthetic photos with EXIF GPS tags, to exercise
extract_gps.py before real photos exist.

    python tests/make_synthetic_images.py synthetic_demo/photos

The images are plain coloured rectangles; only their EXIF matters.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import piexif
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from extract_gps import local_xy_to_latlon  # noqa: E402

BASE_LAT, BASE_LON = 31.262, 34.802  # roughly the BGU campus


def to_dms_rationals(value: float):
    """Decimal degrees -> EXIF ((deg,1),(min,1),(sec*10000,10000))."""
    value = abs(value)
    deg = int(value)
    minutes = int((value - deg) * 60)
    seconds = (value - deg - minutes / 60) * 3600
    return ((deg, 1), (minutes, 1), (round(seconds * 10000), 10000))


def build_exif(*, make, model, lat=None, lon=None, altitude=None, heading=None,
               h_error=None, zoom=(1, 1), when="2026:12:18 10:30:05",
               orientation=1) -> bytes:
    zeroth = {piexif.ImageIFD.Make: make, piexif.ImageIFD.Model: model,
              piexif.ImageIFD.Orientation: orientation}
    exif = {
        piexif.ExifIFD.DateTimeOriginal: when,
        piexif.ExifIFD.OffsetTimeOriginal: "+02:00",
        piexif.ExifIFD.FocalLength: (57, 10),
        piexif.ExifIFD.FocalLengthIn35mmFilm: 26,
        piexif.ExifIFD.DigitalZoomRatio: zoom,
    }
    gps = {}
    if lat is not None and lon is not None:
        gps[piexif.GPSIFD.GPSLatitudeRef] = "N" if lat >= 0 else "S"
        gps[piexif.GPSIFD.GPSLatitude] = to_dms_rationals(lat)
        gps[piexif.GPSIFD.GPSLongitudeRef] = "E" if lon >= 0 else "W"
        gps[piexif.GPSIFD.GPSLongitude] = to_dms_rationals(lon)
    if altitude is not None:
        gps[piexif.GPSIFD.GPSAltitudeRef] = 0 if altitude >= 0 else 1
        gps[piexif.GPSIFD.GPSAltitude] = (round(abs(altitude) * 100), 100)
    if heading is not None:
        gps[piexif.GPSIFD.GPSImgDirectionRef] = "T"
        gps[piexif.GPSIFD.GPSImgDirection] = (round(heading * 100), 100)
    if h_error is not None:
        gps[piexif.GPSIFD.GPSHPositioningError] = (round(h_error * 100), 100)
    return piexif.dump({"0th": zeroth, "Exif": exif, "GPS": gps})


def make_synthetic_images(out_dir: Path) -> list[Path]:
    """Create the synthetic set under out_dir and return the file paths."""
    out_dir = Path(out_dir)
    made = []

    def save(rel, size, color, exif=None):
        path = out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", size, color)
        if exif is None:
            img.save(path)
        else:
            img.save(path, exif=exif)
        made.append(path)

    # 1. Clean: 4:3, GPS, heading, accuracy.
    save("phoneA/clean_landscape.jpg", (640, 480), (200, 120, 60),
         build_exif(make="TestMake", model="Phone A", lat=BASE_LAT, lon=BASE_LON,
                    altitude=287.5, heading=135.0, h_error=4.7))

    # 2. Upright photo the way phones store it: landscape pixels plus
    #    orientation 6. Uppercase extension, 100 m north and 50 m east of #1,
    #    no heading.
    lat2, lon2 = local_xy_to_latlon(50.0, 100.0, BASE_LAT, BASE_LON)
    save("phoneA/upright.JPG", (640, 480), (60, 160, 200),
         build_exif(make="TestMake", model="Phone A", lat=lat2, lon=lon2,
                    altitude=288.0, orientation=6, when="2026:12:18 10:31:40"))

    # 3. EXIF but no GPS block (location services off).
    save("phoneB/no_gps.jpg", (640, 480), (90, 200, 90),
         build_exif(make="OtherMake", model="Phone B"))

    # 4. No EXIF at all (what WhatsApp leaves behind).
    save("phoneB/no_exif_at_all.jpg", (640, 480), (128, 128, 128))

    # 5. 16:9 with 2x digital zoom.
    lat5, lon5 = local_xy_to_latlon(-40.0, 30.0, BASE_LAT, BASE_LON)
    save("phoneB/zoomed_16_9.jpg", (640, 360), (200, 60, 160),
         build_exif(make="OtherMake", model="Phone B", lat=lat5, lon=lon5,
                    heading=270.0, zoom=(2, 1), when="2026:12:18 19:45:00"))

    # 6. Southern/western hemisphere and below sea level: checks the signs.
    save("phoneB/southwest.jpg", (640, 480), (40, 40, 160),
         build_exif(make="OtherMake", model="Phone B", lat=-33.865, lon=-151.21,
                    altitude=-12.0, heading=10.0))

    # 7. Corrupt file with a .jpg name.
    corrupt = out_dir / "broken/corrupt.jpg"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"this is not a jpeg")
    made.append(corrupt)

    # 8. HEIC, as iPhones save by default (only if pillow-heif is installed).
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        lat8, lon8 = BASE_LAT + 0.0005, BASE_LON + 0.0003
        save("phoneC/iphone_style.heic", (640, 480), (220, 200, 80),
             build_exif(make="Apple", model="iPhone Test", lat=lat8, lon=lon8,
                        altitude=290.0, heading=45.0, h_error=8.0, orientation=6))
    except ImportError:
        print("pillow-heif not installed: skipping the synthetic HEIC image")

    # 9. The same file uploaded again by a teammate into their own folder.
    dup = out_dir / "teammate/IMG_0001 (1).jpg"
    dup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_dir / "phoneA/clean_landscape.jpg", dup)
    made.append(dup)

    # 10. macOS metadata file: must be ignored, so it is not in `made`.
    (out_dir / "teammate/._IMG_0001.jpg").write_bytes(b"\x00\x05\x16\x07 AppleDouble")

    return made


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("synthetic_demo/photos")
    for p in make_synthetic_images(target):
        print(p.as_posix())
