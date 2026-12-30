"""Tests for the split, the metrics and the nearest-neighbour baseline.
No PyTorch needed: the end-to-end run uses the "pixels" backbone."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import baseline_knn as knn  # noqa: E402
import extract_gps  # noqa: E402
import geo_data  # noqa: E402
import metrics  # noqa: E402
from make_synthetic_campus import make_synthetic_campus  # noqa: E402


@pytest.fixture(scope="module")
def campus(tmp_path_factory):
    root = tmp_path_factory.mktemp("campus")
    make_synthetic_campus(root / "photos")
    extract_gps.main([str(root / "photos"), str(root / "labels.csv")])
    return root


def test_parse_session():
    s = geo_data.parse_session("ofek/2026-12-25_day_zone1/IMG_1.jpg")
    assert (s["person"], s["lighting"], s["split"]) == ("ofek", "day", "train")
    assert geo_data.parse_session("Amit/2026-12-27_night_VAL/a.jpg")["split"] == "val"
    # "test"/"val" inside another word is not a role
    assert geo_data.parse_session("ofek/2026-12-25_day_latest/a.jpg")["split"] == "train"
    assert geo_data.parse_session("a.jpg")["split"] == "train"


def test_metrics_known_values():
    err = metrics.errors_m([[3, 4], [0, 0], [0, 30]], [[0, 0], [0, 0], [0, 0]])
    assert err.tolist() == [5, 0, 30]
    s = metrics.summarize(err)
    assert s["median"] == 5 and s["within_10m"] == pytest.approx(2 / 3)
    lo, hi = metrics.median_interval(err, [0, 1, 2])
    assert lo <= 5 <= hi


def test_knn_predict():
    train = np.eye(3)
    xy = np.array([[0.0, 0], [10, 0], [0, 10]])
    assert knn.knn_predict(train, xy, train, k=1) == pytest.approx(xy)
    middle = np.array([[1.0, 1, 0]]) / np.sqrt(2)  # equally similar to the first two
    assert knn.knn_predict(train, xy, middle, k=2)[0] == pytest.approx([5, 0])


def test_split_never_leaks(campus):
    df = geo_data.load_labels(campus / "labels.csv")
    train, val = geo_data.split_frames(df)
    _, test = geo_data.split_frames(df, final_test=True)
    assert (len(train), len(val), len(test)) == (384, 80, 80)
    assert not set(train["session"]) & set(val["session"])
    assert set(test["person"]) == {"idan"}
    # --val-person must not pull the locked test into validation
    _, val = geo_data.split_frames(df, val_person="idan")
    assert not set(val["path"]) & set(test["path"])


def test_spots_and_locations(campus):
    train, _ = geo_data.split_frames(geo_data.load_labels(campus / "labels.csv"))
    train = geo_data.assign_spots(train)
    assert train["spot"].nunique() == 48  # 24 places, day and night
    assert set(train.groupby("spot").size()) == {8}
    assert 24 <= train["location"].nunique() < 48  # day and night visits mostly merge


def test_bad_rows_are_dropped(campus, tmp_path):
    df = pd.read_csv(campus / "labels.csv", keep_default_na=False, dtype=str)
    df.loc[0, "flags"] = "missing_gps;missing_heading"
    df.loc[1, "x_m"] = "50000"                      # broken GPS far away
    df.loc[2, "flags"] = "missing_heading"          # still usable
    df.to_csv(tmp_path / "l.csv", index=False)
    kept = set(geo_data.load_labels(tmp_path / "l.csv")["path"])
    assert df["path"][0] not in kept and df["path"][1] not in kept
    assert df["path"][2] in kept


def test_reference_is_recovered(campus):
    df = geo_data.load_labels(campus / "labels.csv")
    lat, lon = extract_gps.local_xy_to_latlon(df["x_m"][5], df["y_m"][5], *knn.recover_reference(df))
    assert extract_gps.haversine_m(lat, lon, df["lat"][5], df["lon"][5]) < 0.01


def test_baseline_end_to_end(campus, tmp_path, capsys):
    args = ["--labels", str(campus / "labels.csv"), "--photos", str(campus / "photos"),
            "--backbone", "pixels", "--out", str(tmp_path), "--ablations", "--repeats", "2"]
    assert knn.main(args) == 0
    text = capsys.readouterr().out
    assert "locked test 80 (not used)" in text
    pred = pd.read_csv(tmp_path / "pixels_val" / "predictions.csv")
    assert len(pred) == 80 and set(pred["person"]) == {"amit"}
    df = geo_data.load_labels(campus / "labels.csv", verbose=False)
    train, _ = geo_data.split_frames(df)
    center = train[["x_m", "y_m"]].median().to_numpy()
    center_err = np.median(np.hypot(*(pred[["x_m", "y_m"]].to_numpy() - center).T))
    assert pred["error_m"].median() < center_err
    for name in ("error_map.html", "ablations.csv", "learning_curve.png"):
        assert (tmp_path / "pixels_val" / name).stat().st_size > 100
    # second run reuses the features and adds a line to the shared table
    first = (tmp_path / "features" / "pixels_336x252.npz").stat().st_mtime_ns
    assert knn.main(args[:-3]) == 0
    assert (tmp_path / "features" / "pixels_336x252.npz").stat().st_mtime_ns == first
    assert len(pd.read_csv(tmp_path / "results.csv")) == 2


def test_missing_validation_is_explained(campus, tmp_path, capsys):
    df = pd.read_csv(campus / "labels.csv", keep_default_na=False, dtype=str)
    df[df["path"].str.startswith("ofek")].to_csv(tmp_path / "l.csv", index=False)
    assert knn.main(["--labels", str(tmp_path / "l.csv"), "--photos", "x", "--backbone", "pixels"]) == 2
    assert "--val-person" in capsys.readouterr().err
