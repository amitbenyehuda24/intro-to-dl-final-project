"""Second step after any photo search: check which of the found photos really
show the same place, by counting matching points, and correct the position.

On a list of search results (from any model):

    python src/rerank.py --candidates candidates.csv --labels labels.csv --photos campus_photos

candidates.csv has the columns query, stored, score: for every query photo its
best stored photos (about 20) and the search score, higher is better. Paths are
as in labels.csv. Give only stored photos from other dates than the query, or
the result looks better than it is. Writes predictions.csv and prints the error
before and after.

Inside predict_gps(image):

    checker = PointChecker()                       # once, at start-up
    stored = [checker.describe(img) for img in the 20 found photos]
    counts = checker.count(checker.describe(image), stored)
    x, y = corrected_position(scores, counts, xy)  # xy: positions of the 20
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

import geo_data
import metrics

HEIGHT, WIDTH = 800, 600  # photo size for the SIFT points
PATCH = 14
PATCH_ROWS, PATCH_COLS = 24, 18  # DINOv2 sees the photo at 336 x 252
MIN_PATCH_SIMILARITY = 0.45
RATIO = 0.8  # a SIFT match must be clearly better than the second best
SHARPNESS = 1.5
NEIGHBOURS = 5


def count_consistent(a, b, tolerance_px) -> int:
    """How many point pairs agree with one camera movement."""
    import cv2
    if len(a) < 8:
        return 0
    try:
        _, mask = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, tolerance_px, 0.999, 2000)
    except cv2.error:  # no valid geometry
        return 0
    return 0 if mask is None else int(mask.sum())


def standardise(values) -> np.ndarray:
    values = np.asarray(values, float)
    return (values - values.mean()) / (values.std() + 1e-6)


def corrected_position(search_scores, counts, xy) -> np.ndarray:
    """Weighted mean position of the best stored photos.

    counts: one array of matching points per method (see PointChecker.count).
    Without counts this is the search alone, with the same sharpness.
    """
    parts = [standardise(search_scores)] + [standardise(np.log1p(c)) for c in counts]
    total = sum(parts) * (3 / len(parts))
    best = np.argsort(-total, kind="stable")[:NEIGHBOURS]
    weights = np.exp(SHARPNESS * (total[best] - total[best[0]]))
    return (np.asarray(xy, float)[best] * weights[:, None]).sum(0) / weights.sum()


class PointChecker:
    """Counts matching points with SIFT (fine detail) and DINOv2 patches
    (works better between day and night). Both together did best."""

    def __init__(self, patches=True, sift_points=2000, device=None, model=None):
        import cv2
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sift = cv2.SIFT_create(sift_points)
        self.contrast = cv2.createCLAHE(3, (8, 8))
        self.model = None
        if patches:
            if model is None:
                import timm
                model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True,
                                          num_classes=0, dynamic_img_size=True)
            self.model = model.eval().to(self.device)
        rows, cols = np.mgrid[0:PATCH_ROWS, 0:PATCH_COLS]
        self.grid = (np.stack([cols.ravel(), rows.ravel()], 1) * PATCH + PATCH / 2).astype(np.float32)

    def describe(self, image: np.ndarray) -> dict:
        """image: RGB uint8 array, upright, of any size."""
        import cv2
        import torch
        from PIL import Image, ImageOps
        fitted = np.asarray(ImageOps.fit(Image.fromarray(image), (WIDTH, HEIGHT), Image.Resampling.BICUBIC))
        grey = self.contrast.apply(cv2.cvtColor(fitted, cv2.COLOR_RGB2GRAY))
        points, desc = self.sift.detectAndCompute(grey, None)
        out = {"xy": np.float32([p.pt for p in points]).reshape(-1, 2), "sift": None, "patches": None}
        if desc is not None:
            desc = torch.from_numpy(desc).to(self.device)
            out["sift"] = (desc / desc.sum(1, keepdim=True).clamp(min=1e-6)).sqrt()
        if self.model is not None:
            small = Image.fromarray(fitted).resize((PATCH_COLS * PATCH, PATCH_ROWS * PATCH),
                                                   Image.Resampling.BICUBIC)
            x = (np.asarray(small, np.float32) / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
            x = torch.from_numpy(x.astype(np.float32).transpose(2, 0, 1))[None].to(self.device)
            with torch.inference_mode():
                tokens = self.model.forward_features(x)[0, -PATCH_ROWS * PATCH_COLS:]
            out["patches"] = torch.nn.functional.normalize(tokens.float(), dim=1)
        return out

    def _count_sift(self, a, b) -> int:
        import torch
        if a["sift"] is None or b["sift"] is None or len(b["sift"]) < 2:
            return 0
        similar, index = (a["sift"] @ b["sift"].T).topk(2, dim=1)
        distance = (2 - 2 * similar).clamp(min=0).sqrt()
        good = distance[:, 0] < RATIO * distance[:, 1]
        pairs = torch.stack([torch.nonzero(good)[:, 0], index[good, 0]], 1).cpu().numpy()
        return count_consistent(a["xy"][pairs[:, 0]], b["xy"][pairs[:, 1]], 3)

    def _count_patches(self, a, b) -> int:
        import torch
        similar = a["patches"] @ b["patches"].T
        forward, back = similar.argmax(1), similar.argmax(0)
        here = torch.arange(len(forward), device=forward.device)
        good = (back[forward] == here) & (similar[here, forward] > MIN_PATCH_SIMILARITY)
        return count_consistent(self.grid[good.cpu().numpy()], self.grid[forward[good].cpu().numpy()], 10)

    def count(self, query: dict, stored: list[dict]) -> list[np.ndarray]:
        """Matching points with each stored photo, one array per method."""
        counts = [np.array([self._count_sift(query, s) for s in stored])]
        if self.model is not None:
            counts.append(np.array([self._count_patches(query, s) for s in stored]))
        return counts


def compare(before, after, limit=10.0) -> str:
    missed = np.asarray(before) > limit
    after = np.asarray(after)
    return (f"misses fixed: {int((after[missed] <= limit).sum())} of {int(missed.sum())}, "
            f"correct answers broken: {int((after[~missed] > limit).sum())} of {int((~missed).sum())}")


def main(argv=None) -> int:
    import pandas as pd

    parser = argparse.ArgumentParser(description="Correct search results by matching points.")
    parser.add_argument("--candidates", type=Path, required=True, help="CSV: query, stored, score")
    parser.add_argument("--labels", type=Path, required=True, help="labels.csv from extract_gps.py")
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--no-patches", action="store_true", help="SIFT only, needs no network weights")
    parser.add_argument("--out", type=Path, default=Path("runs/rerank"))
    args = parser.parse_args(argv)

    table = pd.read_csv(args.candidates)
    if not {"query", "stored", "score"} <= set(table.columns):
        parser.error("the candidates file needs the columns query, stored and score")
    labels = geo_data.load_labels(args.labels).set_index("path")
    unknown = ~(table["query"].isin(labels.index) & table["stored"].isin(labels.index))
    if unknown.any():
        print(f"dropped, photo not in the usable labels: {int(unknown.sum())} rows", file=sys.stderr)
        table = table[~unknown]
    if table.empty:
        parser.error("no usable rows in the candidates file")
    day = lambda paths: labels.loc[paths, "datetime"].astype(str).str.slice(0, 10).to_numpy()
    same_day = int((day(table["query"]) == day(table["stored"])).sum())
    if same_day:
        print(f"WARNING: {same_day} stored photos are from the same date as their query, "
              "so the errors will look too small", file=sys.stderr)

    checker = PointChecker(patches=not args.no_patches)

    @lru_cache(maxsize=200)
    def describe(path):
        return checker.describe(np.asarray(geo_data.load_image(args.photos / path, HEIGHT, WIDTH)))

    rows = []
    groups = table.groupby("query", sort=False)
    for i, (query, found) in enumerate(groups, 1):
        xy = labels.loc[found["stored"], ["x_m", "y_m"]].to_numpy()
        counts = checker.count(describe(query), [describe(p) for p in found["stored"]])
        rows.append([query, *labels.loc[query, ["x_m", "y_m"]],
                     *corrected_position(found["score"], [], xy),
                     *corrected_position(found["score"], counts, xy)])
        if i % 20 == 0:
            print(f"  {i}/{len(groups)}", flush=True)
    result = pd.DataFrame(rows, columns=["query", "x_m", "y_m", "search_x", "search_y", "pred_x", "pred_y"])
    true = result[["x_m", "y_m"]]
    result["search_error_m"] = metrics.errors_m(result[["search_x", "search_y"]], true)
    result["error_m"] = metrics.errors_m(result[["pred_x", "pred_y"]], true)
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "predictions.csv", index=False)
    print(metrics.format_summary("search alone", metrics.summarize(result["search_error_m"])))
    print(metrics.format_summary("with matching points", metrics.summarize(result["error_m"])))
    print(compare(result["search_error_m"], result["error_m"]))
    print(f"wrote {args.out / 'predictions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
