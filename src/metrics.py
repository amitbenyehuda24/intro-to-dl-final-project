"""The one place where prediction error is measured. All runs use it."""

from __future__ import annotations

import csv
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

THRESHOLDS_M = (5, 10, 20)


def errors_m(pred_xy, true_xy) -> np.ndarray:
    """Straight-line error in metres, one value per image."""
    diff = np.asarray(pred_xy, float) - np.asarray(true_xy, float)
    return np.hypot(diff[:, 0], diff[:, 1])


def summarize(err) -> dict:
    err = np.asarray(err, float)
    if len(err) == 0:
        return {"n": 0}
    out = {"n": len(err), "median": float(np.median(err)), "mean": float(err.mean()),
           "p90": float(np.percentile(err, 90))}
    for t in THRESHOLDS_M:
        out[f"within_{t}m"] = float((err <= t).mean())
    return out


def median_interval(err, groups, n_boot=1000, seed=0) -> tuple[float, float]:
    """95% bootstrap interval of the median error.

    Whole groups (spots) are resampled, because photos of one spot are not
    independent. Two runs whose intervals overlap a lot may not really differ.
    """
    err, groups = np.asarray(err, float), np.asarray(groups)
    members = [err[groups == g] for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    medians = [np.median(np.concatenate([members[i] for i in
               rng.integers(len(members), size=len(members))])) for _ in range(n_boot)]
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def format_summary(name, s) -> str:
    if not s["n"]:
        return f"{name:<24} n=0"
    within = "  ".join(f"<{t}m {s[f'within_{t}m']:4.0%}" for t in THRESHOLDS_M)
    return (f"{name:<24} n={s['n']:<5} median {s['median']:6.1f}  "
            f"mean {s['mean']:6.1f}  p90 {s['p90']:6.1f}  {within}")


def code_version() -> str:
    try:
        root = Path(__file__).resolve().parent
        run = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True,
                                        text=True, check=True).stdout.strip()
        return run("rev-parse", "--short", "HEAD") + ("-dirty" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return ""


RESULT_COLUMNS = ["time", "run", "eval_set", "code", "n_train", "n_eval", "median", "median_lo",
                  "median_hi", "mean", "p90", "within_10m", "median_day", "median_night"]


def append_result(path, row: dict) -> None:
    """Add one line to the shared results table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": datetime.now().isoformat(timespec="seconds"), "code": code_version(), **row}
    row = {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
