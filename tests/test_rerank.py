import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("cv2")
pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rerank


def scene(seed) -> Image.Image:
    """A random pattern with corners to match."""
    rng = np.random.default_rng(seed)
    small = (rng.random((40, 30, 3)) * 255).astype(np.uint8)
    return Image.fromarray(small).resize((600, 800), Image.Resampling.NEAREST)


def moved(img) -> Image.Image:
    return img.transform(img.size, Image.Transform.AFFINE, (1.03, 0.02, -12, -0.02, 1.03, 9),
                         Image.Resampling.BICUBIC)


def test_points_pick_the_right_place():
    checker = rerank.PointChecker(patches=False, device="cpu")
    stored = [checker.describe(np.asarray(scene(s))) for s in range(4)]
    counts = checker.count(checker.describe(np.asarray(moved(scene(2)))), stored)
    assert counts[0].argmax() == 2
    assert counts[0][2] > 3 * np.delete(counts[0], 2).max(), counts[0]


def test_empty_photo_gives_zero_and_not_an_error():
    checker = rerank.PointChecker(patches=False, device="cpu")
    blank = checker.describe(np.zeros((400, 300, 3), np.uint8))
    assert checker.count(blank, [blank, checker.describe(np.asarray(scene(0)))])[0].tolist() == [0, 0]


def test_position_follows_the_points():
    xy = [(0, 0), (50, 0), (100, 0)]
    scores = [0.90, 0.89, 0.88]
    alone = rerank.corrected_position(scores, [], xy)
    fixed = rerank.corrected_position(scores, [np.array([5, 5, 200]), np.array([10, 10, 150])], xy)
    assert alone[0] < 20 and fixed[0] > 80
    assert np.isfinite(rerank.corrected_position([0.5, 0.5], [np.array([0, 0])], xy[:2])).all()


def test_command(tmp_path, capsys):
    photos = tmp_path / "photos"
    names = {"a/2026-12-24_day_zone1/0.jpg": scene(0), "a/2026-12-24_day_zone1/1.jpg": scene(1),
             "a/2026-12-24_day_zone1/2.jpg": scene(2), "a/2026-12-24_day_zone1/3.jpg": scene(3),
             "a/2026-12-25_day_val/q.jpg": moved(scene(1))}
    rows = []
    for (name, img), x in zip(names.items(), (0, 40, 10, 5, 41)):
        (photos / name).parent.mkdir(parents=True, exist_ok=True)
        img.save(photos / name, quality=95)
        rows.append({"path": name, "lat": 31.26, "lon": 34.80, "x_m": x, "y_m": 0, "h_error_m": 5,
                     "img_direction_deg": 0, "flags": "", "datetime": name.split("/")[1][:10] + "T12:00:00"})
    labels, found = tmp_path / "labels.csv", tmp_path / "candidates.csv"
    pd.DataFrame(rows).to_csv(labels, index=False)
    a, b, c, d, q = names
    pd.DataFrame({"query": [q] * 5, "stored": [a, b, c, d, "gone.jpg"],
                  "score": [0.90, 0.89, 0.88, 0.87, 0.5]}).to_csv(found, index=False)
    args = ["--candidates", str(found), "--labels", str(labels), "--photos", str(photos),
            "--no-patches", "--out", str(tmp_path / "out")]
    assert rerank.main(args) == 0
    out = capsys.readouterr()
    assert "misses fixed: 1 of 1" in out.out and "dropped" in out.err and "WARNING" not in out.err
    assert pd.read_csv(tmp_path / "out" / "predictions.csv")["error_m"][0] < 5
