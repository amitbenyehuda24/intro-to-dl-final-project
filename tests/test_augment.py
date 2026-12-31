import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import augment
import extract_gps
from make_synthetic_images import build_exif

SKY, WALL, UMBRELLA = (90, 150, 235), (150, 140, 125), (20, 70, 180)


def scene() -> Image.Image:
    """Blue sky over a grey wall, with a blue umbrella in front of the wall."""
    pixels = np.zeros((384, 288, 3), np.uint8)
    pixels[:130], pixels[130:] = SKY, WALL
    pixels[200:320, 130:160] = UMBRELLA
    return Image.fromarray(pixels)


def mean(img, rows, cols):
    return np.asarray(img, float)[rows, cols].reshape(-1, 3).mean(0)


@pytest.mark.parametrize("name", sorted(augment.KINDS))
def test_every_kind_changes_the_photo_and_repeats_with_the_seed(name):
    img = scene()
    a = augment.KINDS[name](img, np.random.default_rng(3))
    b = augment.KINDS[name](img, np.random.default_rng(3))
    assert (a.size, a.mode) == (img.size, "RGB")
    assert np.array_equal(a, b)
    assert not np.array_equal(a, img)


def test_overcast_greys_the_sky_and_keeps_a_blue_umbrella():
    out = augment.overcast(scene(), np.random.default_rng(0))
    sky = mean(out, slice(20, 100), slice(None))
    umbrella = mean(out, slice(220, 300), slice(138, 152))
    assert sky.max() - sky.min() < 60 < SKY[2] - SKY[0]
    assert umbrella[2] > 1.6 * umbrella[0]


def test_soften_night_stops_a_glowing_umbrella_and_keeps_lit_walls():
    night = np.full((384, 288, 3), 12, np.uint8)
    night[200:320, 130:160] = 250  # the network turned the umbrella into a lamp
    night[150:180, 20:60] = 230  # a lit window
    for reference in (None, Image.new("RGB", (60, 80), (40, 35, 30))):
        out = augment.soften_night(scene(), Image.fromarray(night), np.random.default_rng(0), reference)
        umbrella = mean(out, slice(220, 300), slice(138, 152))
        window = mean(out, slice(158, 172), slice(30, 50))
        assert umbrella[2] > 1.3 * umbrella[0]
        assert umbrella.mean() < 0.7 * window.mean()


def test_augment_uses_the_chances():
    img = scene()
    assert np.array_equal(augment.Augment({})(img, np.random.default_rng(0)), img)
    assert not np.array_equal(augment.Augment({"overcast": 1})(img, np.random.default_rng(0)), img)
    with pytest.raises(ValueError):
        augment.Augment({"flip": 1})


def test_command_keeps_the_gps_label(tmp_path):
    src, out = tmp_path / "day", tmp_path / "cloudy"
    src.mkdir()
    photo = src / "IMG_1.jpg"
    scene().save(photo, exif=build_exif(make="Apple", model="iPhone 17", lat=31.2620, lon=34.8020,
                                        heading=90, h_error=5, orientation=1))
    assert augment.main([str(src), str(out), "--kinds", "overcast", "exposure"]) == 0
    a = extract_gps.read_image(photo, src)
    b = extract_gps.read_image(out / "IMG_1_jpg_exposure_overcast.jpg", out)
    for key in ("lat", "lon", "img_direction_deg", "datetime"):
        assert a[key] == b[key], key
