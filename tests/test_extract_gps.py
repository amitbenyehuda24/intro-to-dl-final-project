"""Unit tests for extract_gps: DMS conversion, metric projection, and an
end-to-end run on synthetic images with EXIF written by piexif.

Run from the project root:  python -m pytest
"""

import csv
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import extract_gps as eg  # noqa: E402
from make_synthetic_images import make_synthetic_images  # noqa: E402


# ---- DMS -> decimal -------------------------------------------------------

def test_dms_to_decimal_north_east():
    # 31 deg 15' 43.2" N = 31 + 15/60 + 43.2/3600 = 31.262
    assert eg.dms_to_decimal(((31, 1), (15, 1), (432, 10)), "N") == pytest.approx(31.262, abs=1e-9)
    assert eg.dms_to_decimal(((34, 1), (48, 1), (72, 10)), "E") == pytest.approx(34.802, abs=1e-9)


def test_dms_to_decimal_south_west_are_negative():
    assert eg.dms_to_decimal((33, 51, 54.0), "S") == pytest.approx(-33.865, abs=1e-9)
    assert eg.dms_to_decimal((151, 12, 36.0), b"W\x00") == pytest.approx(-151.21, abs=1e-9)


def test_dms_to_decimal_bad_input_is_none():
    assert eg.dms_to_decimal((), "N") is None
    assert eg.dms_to_decimal(((31, 1), (15, 0), (0, 1)), "N") is None  # zero denominator
    assert eg.dms_to_decimal(None, "N") is None


# ---- projection -----------------------------------------------------------

REF = (31.2620, 34.8020)  # roughly the BGU campus


def test_projection_reference_is_origin():
    assert eg.latlon_to_local_xy(*REF, *REF) == (0.0, 0.0)


def test_projection_known_distance_north():
    # One arc-minute of latitude on the sphere = R * pi / (180 * 60) ~ 1853.25 m
    x, y = eg.latlon_to_local_xy(REF[0] + 1 / 60, REF[1], *REF)
    assert x == pytest.approx(0.0, abs=1e-9)
    assert y == pytest.approx(eg.EARTH_RADIUS_M * math.pi / 10800, rel=1e-12)
    assert y == pytest.approx(1853.25, abs=0.01)


def test_projection_axes_signs():
    x, y = eg.latlon_to_local_xy(REF[0] - 0.001, REF[1] + 0.001, *REF)
    assert x > 0 and y < 0  # east is +x, south is -y
    # 0.001 deg of longitude at this latitude is ~95 m, of latitude ~111 m
    assert x == pytest.approx(95.05, abs=0.05)
    assert y == pytest.approx(-111.19, abs=0.05)


def test_projection_matches_haversine_over_campus_scale():
    lat, lon = REF[0] + 0.0018, REF[1] - 0.0025  # ~310 m away
    x, y = eg.latlon_to_local_xy(lat, lon, *REF)
    assert math.hypot(x, y) == pytest.approx(eg.haversine_m(*REF, lat, lon), abs=0.01)


def test_projection_round_trip():
    lat, lon = eg.local_xy_to_latlon(120.0, -75.0, *REF)
    x, y = eg.latlon_to_local_xy(lat, lon, *REF)
    assert (x, y) == pytest.approx((120.0, -75.0), abs=1e-6)


# ---- small helpers --------------------------------------------------------

def test_is_4_3_accepts_both_orientations():
    assert eg.is_4_3(4032, 3024)
    assert eg.is_4_3(3024, 4032)
    assert not eg.is_4_3(4032, 2268)  # 16:9
    assert not eg.is_4_3(3024, 3024)  # 1:1


def test_exif_datetime_to_iso():
    assert eg.exif_datetime_to_iso("2026:12:18 10:30:05") == "2026-12-18T10:30:05"
    assert eg.exif_datetime_to_iso("2026:12:18 10:30:05", "+02:00") == "2026-12-18T10:30:05+02:00"
    assert eg.exif_datetime_to_iso("garbage") == ""


# ---- end to end on synthetic images ---------------------------------------

def test_end_to_end_on_synthetic_images(tmp_path, capsys):
    photos = tmp_path / "photos"
    made = make_synthetic_images(photos)
    out_csv = tmp_path / "labels.csv"
    out_map = tmp_path / "map.html"

    # Pin the reference: the default (dataset mean) would be dragged away by
    # the deliberately far-away southwest.jpg.
    assert eg.main([str(photos), str(out_csv), "--map", str(out_map),
                    "--ref-lat", "31.262", "--ref-lon", "34.802"]) == 0
    summary = capsys.readouterr().out

    with open(out_csv, newline="", encoding="utf-8") as fh:
        rows = {r["path"]: r for r in csv.DictReader(fh)}
    assert len(rows) == len(made)

    clean = rows["phoneA/clean_landscape.jpg"]
    assert clean["flags"] == ""
    assert float(clean["lat"]) == pytest.approx(31.262, abs=1e-6)
    assert float(clean["lon"]) == pytest.approx(34.802, abs=1e-6)
    assert float(clean["altitude_m"]) == pytest.approx(287.5)
    assert float(clean["img_direction_deg"]) == pytest.approx(135.0)
    assert clean["img_direction_ref"] == "T"
    assert float(clean["h_error_m"]) == pytest.approx(4.7)
    assert clean["datetime"] == "2026-12-18T10:30:05+02:00"
    assert (clean["make"], clean["model"]) == ("TestMake", "Phone A")
    assert (clean["width"], clean["height"], clean["orientation"]) == ("640", "480", "1")
    assert clean["shape"] == "landscape"
    assert clean["file_size"] != "" and clean["duplicate_of"] == ""
    assert float(clean["focal_length_mm"]) == pytest.approx(5.7)
    assert float(clean["digital_zoom_ratio"]) == pytest.approx(1.0)
    assert (float(clean["x_m"]), float(clean["y_m"])) == pytest.approx((0.0, 0.0), abs=0.01)

    # Upright photo with an uppercase extension: stored 640x480 + orientation 6
    # is shown portrait, still 4:3, and sits 100 m north / 50 m east of #1.
    upright = rows["phoneA/upright.JPG"]
    assert upright["flags"] == "missing_heading"
    assert (upright["orientation"], upright["shape"]) == ("6", "portrait")
    assert float(upright["x_m"]) - float(clean["x_m"]) == pytest.approx(50.0, abs=0.05)
    assert float(upright["y_m"]) - float(clean["y_m"]) == pytest.approx(100.0, abs=0.05)

    assert rows["phoneB/no_gps.jpg"]["flags"] == "missing_gps;missing_heading"
    assert rows["phoneB/no_gps.jpg"]["lat"] == ""
    assert rows["phoneB/no_gps.jpg"]["x_m"] == ""
    assert rows["phoneB/no_exif_at_all.jpg"]["flags"] == "missing_gps;missing_heading"
    assert set(rows["phoneB/zoomed_16_9.jpg"]["flags"].split(";")) == {"not_4_3", "digital_zoom"}
    assert float(rows["phoneB/southwest.jpg"]["lat"]) < 0
    assert float(rows["phoneB/southwest.jpg"]["lon"]) < 0
    assert float(rows["phoneB/southwest.jpg"]["altitude_m"]) == pytest.approx(-12.0)
    assert rows["broken/corrupt.jpg"]["flags"] == "read_error"

    if "phoneC/iphone_style.heic" in rows:  # only when pillow-heif is installed
        heic = rows["phoneC/iphone_style.heic"]
        assert heic["flags"] == ""
        assert heic["shape"] == "portrait"  # pillow-heif applies the rotation
        assert float(heic["lat"]) == pytest.approx(31.2625, abs=1e-6)

    dup = rows["teammate/IMG_0001 (1).jpg"]
    assert dup["flags"] == "duplicate"
    assert dup["duplicate_of"] == "phoneA/clean_landscape.jpg"
    assert not any("._" in p for p in rows)  # macOS metadata file ignored

    assert "missing_gps: 2" in summary
    assert "duplicate: 1" in summary
    assert "read_error: 1" in summary
    assert "TestMake Phone A: 3" in summary
    assert "Bounding box" in summary
    assert out_map.exists() and out_map.stat().st_size > 1000


def test_display_shape():
    assert eg.display_shape(4032, 3024, 6) == "portrait"   # typical upright JPEG
    assert eg.display_shape(4032, 3024, 1) == "landscape"
    assert eg.display_shape(3024, 4032, 1) == "portrait"
    assert eg.display_shape(3024, 3024, 1) == "square"
    assert eg.display_shape(0, 0, 1) == ""


def test_parallel_read_matches_serial(tmp_path):
    photos = tmp_path / "photos"
    make_synthetic_images(photos)
    out1, out8 = tmp_path / "w1.csv", tmp_path / "w8.csv"
    assert eg.main([str(photos), str(out1), "--workers", "1"]) == 0
    assert eg.main([str(photos), str(out8), "--workers", "8"]) == 0
    assert out1.read_text(encoding="utf-8") == out8.read_text(encoding="utf-8")


def test_no_images_does_not_crash(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert eg.main([str(empty), str(tmp_path / "labels.csv")]) == 0


# ---- Colab notebook stays in sync with the script ---------------------------

def test_colab_notebook_embeds_current_script():
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))
    import build_colab_notebook as bnb

    notebook = json.loads(bnb.NOTEBOOK.read_text(encoding="utf-8"))
    assert bnb.embedded_script(notebook) == bnb.SCRIPT.read_text(encoding="utf-8"), (
        "notebooks/extract_gps_colab.ipynb is out of date: "
        "run python notebooks/build_colab_notebook.py")
