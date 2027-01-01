import sys
from pathlib import Path

import pytest
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import augment_night
import extract_gps
from make_synthetic_images import build_exif


def test_night_copies_keep_labels_and_originals(tmp_path):
    src, out = tmp_path / "day", tmp_path / "night"
    photo = src / "ofek" / "IMG_1.jpg"
    photo.parent.mkdir(parents=True)
    # stored sideways, like an upright iPhone JPEG
    Image.new("RGB", (400, 300), "white").save(photo, exif=build_exif(
        make="Apple", model="iPhone 17", lat=31.2620, lon=34.8020, heading=90, h_error=5, orientation=6))
    before = photo.read_bytes()
    (src / "broken.jpg").write_bytes(b"not a photo")

    invert = ImageOps.invert
    assert augment_night.convert_folder(src, out, invert, 288, 384) == (1, 1)
    copy = out / "ofek" / "IMG_1_jpg_night.jpg"
    assert [p for p in out.rglob("*") if p.is_file()] == [copy]
    assert photo.read_bytes() == before
    with Image.open(copy) as img:
        assert img.size == (288, 384)
        assert max(img.convert("L").getextrema()) < 10  # the converted image was saved

    a, b = extract_gps.read_image(photo, src), extract_gps.read_image(copy, out)
    for key in ("lat", "lon", "img_direction_deg", "h_error_m", "datetime"):
        assert a[key] == b[key], key
    # a second run converts nothing again
    assert augment_night.convert_folder(src, out, invert, 288, 384) == (0, 1)


def test_refuses_to_write_into_the_photos_folder(tmp_path):
    with pytest.raises(SystemExit):
        augment_night.main([str(tmp_path), str(tmp_path / "night")])
