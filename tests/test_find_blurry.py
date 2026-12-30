import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import find_blurry


def scene():
    rng = np.random.default_rng(0)
    return np.kron(rng.integers(0, 255, (40, 30)), np.ones((20, 20))).astype(np.uint8)


def smear(a, axis, n=25):
    return np.mean([np.roll(a, k, axis) for k in range(n)], axis=0).astype(np.uint8)


def test_flags_shake_in_either_direction_and_deletes_nothing(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    a = scene()
    for name, img in {"sharp": a, "dark": a // 4, "h": smear(a, 1), "v": smear(a, 0),
                      "flat": np.full_like(a, 90)}.items():
        Image.fromarray(img).save(photos / f"{name}.png")
    (photos / "broken.jpg").write_bytes(b"not a photo")
    out = tmp_path / "out.csv"
    assert find_blurry.main([str(photos), str(out), "--workers", "1"]) == 0
    status = {r["path"]: r["status"] for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert status == {"sharp.png": "ok", "dark.png": "ok", "h.png": "blurry", "v.png": "blurry",
                      "flat.png": "no_edges", "broken.jpg": "error"}
    assert len(list(photos.iterdir())) == 6
