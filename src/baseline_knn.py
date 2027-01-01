"""Baseline without training: find the most similar training photos and average
their positions.

    python src/baseline_knn.py --labels labels.csv --photos campus_photos
    python src/baseline_knn.py --labels labels.csv --photos campus_photos --backbone resnet50
    python src/baseline_knn.py --labels labels.csv --photos campus_photos --ablations

Writes to runs/<backbone>_<val|test>/: predictions.csv, error_map.html and, with
--ablations, ablations.csv and learning_curve.png. Adds a line to runs/results.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import geo_data
import metrics

# Short name -> timm model. "pixels" needs no download: it only checks the pipeline.
BACKBONES = {
    "dinov2_s": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
    "resnet50": "resnet50.a1_in1k",
    "convnext_t": "convnext_tiny.fb_in22k",
    "pixels": None,
}
K_VALUES = (1, 3, 5, 10)
TEMPERATURE = 0.07  # softness of the similarity weights


# ---- features -------------------------------------------------------------

class PhotoDataset:
    """Normalised image arrays (channels, height, width). Defined at module
    level so that loader processes can use it on Windows too."""

    def __init__(self, paths, height, width, mean, std):
        self.paths, self.height, self.width = paths, height, width
        self.mean, self.std = np.float32(mean), np.float32(std)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = np.asarray(geo_data.load_image(self.paths[i], self.height, self.width), np.float32)
        return ((img / 255.0 - self.mean) / self.std).transpose(2, 0, 1)


def compute_features(paths, backbone, height, width, batch_size, workers) -> np.ndarray:
    if backbone == "pixels":
        feats = [np.asarray(geo_data.load_image(p, 16, 12), np.float32).ravel() for p in paths]
        feats = np.stack(feats)
        return feats - feats.mean(axis=1, keepdims=True)

    import timm
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"dynamic_img_size": True} if backbone.startswith("dinov2") else {}
    model = timm.create_model(BACKBONES[backbone], pretrained=True, num_classes=0, **kwargs)
    model.eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)

    loader = torch.utils.data.DataLoader(
        PhotoDataset(paths, height, width, cfg["mean"], cfg["std"]),
        batch_size=batch_size, num_workers=workers)
    out = []
    print(f"extracting features: {backbone}, {len(paths)} photos, {device}", flush=True)
    with torch.inference_mode():
        for i, batch in enumerate(loader, 1):
            with torch.autocast(device, enabled=device == "cuda"):
                feats = model(batch.to(device))
            out.append(feats.float().cpu().numpy())
            if i % 20 == 0:
                print(f"  {min(i * batch_size, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(out)


def get_features(df, photos_dir, backbone, height, width, batch_size, workers, cache_dir):
    """L2-normalised features in the order of df, computed once per photo."""
    config = f"{BACKBONES[backbone]}_{height}x{width}"
    keys = [hashlib.sha1(f"{p}|{s}".encode()).hexdigest()
            for p, s in zip(df["path"], df["file_size"])]
    cache_file = Path(cache_dir) / f"{backbone}_{height}x{width}.npz"
    cache = {}
    if cache_file.exists():
        with np.load(cache_file) as data:
            if str(data["config"]) == config:
                cache = dict(zip(data["keys"].tolist(), data["feats"]))
    todo = [i for i, k in enumerate(keys) if k not in cache]
    if todo:
        paths = [Path(photos_dir) / df["path"].iloc[i] for i in todo]
        feats = compute_features(paths, backbone, height, width, batch_size, workers)
        cache.update((keys[i], f) for i, f in zip(todo, feats))
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, config=config, keys=np.array(list(cache)),
                 feats=np.stack(list(cache.values())))
    feats = np.stack([cache[k] for k in keys])
    return feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)


# ---- nearest neighbours ----------------------------------------------------

def knn_predict(train_feats, train_xy, query_feats, k) -> np.ndarray:
    """Similarity-weighted mean position of the k most similar photos."""
    k = min(k, len(train_feats))
    sims = query_feats @ train_feats.T
    top = np.argsort(-sims, axis=1)[:, :k]
    top_sims = np.take_along_axis(sims, top, axis=1)
    weights = np.exp((top_sims - top_sims[:, :1]) / TEMPERATURE)
    weights /= weights.sum(axis=1, keepdims=True)
    return (np.asarray(train_xy)[top] * weights[..., None]).sum(axis=1)


# ---- how much data, and which data -----------------------------------------

def spaced_locations(train, spacing_m) -> set:
    """Greedy subset of locations that are at least spacing_m apart."""
    centers = train.groupby("location")[["x_m", "y_m"]].median()
    kept = []
    for loc, xy in centers.iterrows():
        if all(np.hypot(*(xy - centers.loc[o])) >= spacing_m for o in kept):
            kept.append(loc)
    return set(kept)


def ablation_subsets(train, repeats, seed=0):
    """Yield (experiment, setting, repeat, mask over train)."""
    locations = train["location"].unique()
    rng = np.random.default_rng(seed)
    for frac in (0.1, 0.25, 0.5, 0.75):
        n = max(1, round(frac * len(locations)))
        for r in range(repeats):
            chosen = rng.choice(locations, n, replace=False)
            yield "locations", f"{frac:.0%}", r, train["location"].isin(chosen).to_numpy()
    yield "locations", "100%", 0, np.ones(len(train), bool)
    for step, name in ((1, "all"), (2, "every 2nd"), (4, "every 4th")):
        yield "directions", name, 0, (train["shot"] % step == 0).to_numpy()
    for spacing in (15, 20, 30):  # GPS noise makes a 10 m threshold drop true 10 m neighbours
        keep = spaced_locations(train, spacing)
        yield "spacing", f"min {spacing} m", 0, train["location"].isin(keep).to_numpy()
    for light in ("day", "night"):
        mask = (train["lighting"] == light).to_numpy()
        if mask.any():
            yield "lighting", f"{light} only", 0, mask


def run_ablations(train, evaluation, train_feats, eval_feats, k, repeats) -> pd.DataFrame:
    train_xy = train[["x_m", "y_m"]].to_numpy()
    eval_xy = evaluation[["x_m", "y_m"]].to_numpy()
    rows = []
    for experiment, setting, repeat, mask in ablation_subsets(train, repeats):
        err = metrics.errors_m(knn_predict(train_feats[mask], train_xy[mask], eval_feats, k), eval_xy)
        row = {"experiment": experiment, "setting": setting, "repeat": repeat,
               "n_train": int(mask.sum()), "median": np.median(err), "mean": err.mean(),
               "p90": np.percentile(err, 90)}
        for light in ("day", "night"):
            sel = (evaluation["lighting"] == light).to_numpy()
            row[f"median_{light}"] = np.median(err[sel]) if sel.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_learning_curve(table, out_path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = table[table["experiment"] == "locations"].groupby("setting", sort=False).agg(
        n=("n_train", "mean"), mid=("median", "mean"), lo=("median", "min"), hi=("median", "max"))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(data["n"], data["lo"], data["hi"], alpha=0.2, label="range over random subsets")
    ax.plot(data["n"], data["mid"], marker="o", label="mean of the medians")
    ax.set(xlabel="training photos", ylabel="median validation error (m)", ylim=(0, None),
           title="Error vs amount of training data")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---- error map --------------------------------------------------------------

def error_color(err) -> str:
    return "#1a9850" if err <= 5 else "#fdae61" if err <= 15 else "#d73027"


def write_error_map(result, reference, out_path) -> None:
    import folium
    from extract_gps import local_xy_to_latlon
    fmap = folium.Map(location=[result["lat"].median(), result["lon"].median()],
                      zoom_start=18, max_zoom=22, control_scale=True, tiles=None)
    folium.TileLayer("OpenStreetMap", max_zoom=22, max_native_zoom=19).add_to(fmap)
    for r in result.itertuples():
        true = [r.lat, r.lon]
        pred = list(local_xy_to_latlon(r.pred_x, r.pred_y, *reference))
        color = error_color(r.error_m)
        folium.PolyLine([true, pred], color=color, weight=1.5, opacity=0.6).add_to(fmap)
        folium.CircleMarker(true, radius=5, color=color, fill=True, fill_opacity=0.9,
                            tooltip=f"{r.error_m:.1f} m, {r.lighting}, {r.path}").add_to(fmap)
    fmap.save(str(out_path))


def recover_reference(df) -> tuple[float, float]:
    """The lat/lon that labels.csv used as (0, 0), from any two of its points."""
    lat = df["lat"] - np.degrees(df["y_m"] / 6371008.8)
    ref_lat = float(lat.median())
    lon = df["lon"] - np.degrees(df["x_m"] / (6371008.8 * np.cos(np.radians(ref_lat))))
    return ref_lat, float(lon.median())


# ---- main ---------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Nearest-neighbour baseline (no training).")
    p.add_argument("--labels", type=Path, required=True, help="labels.csv from extract_gps.py")
    p.add_argument("--photos", type=Path, required=True, help="folder the paths in labels.csv start from")
    p.add_argument("--backbone", choices=BACKBONES, default="dinov2_b")
    p.add_argument("--k", type=int, default=5, help="neighbours for the reported result")
    p.add_argument("--ablations", action="store_true", help="also run the data-amount experiments")
    p.add_argument("--repeats", type=int, default=5, help="random subsets per learning-curve point")
    p.add_argument("--val-person", help="use this person's photos as validation "
                                        "(when no folder name ends in _val)")
    p.add_argument("--final-test", action="store_true",
                   help="measure on the locked internal test. Once, at the very end")
    p.add_argument("--height", type=int, default=336)
    p.add_argument("--width", type=int, default=252)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=0, help="image loading processes")
    p.add_argument("--out", type=Path, default=Path("runs"))
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    df = geo_data.load_labels(args.labels)
    locked = int((df["split"] == "test").sum())
    train, evaluation = geo_data.split_frames(df, args.val_person, args.final_test)
    eval_name = "test" if args.final_test else "val"
    print(f"train {len(train)}, {eval_name} {len(evaluation)}"
          + ("" if args.final_test else f", locked test {locked} (not used)"))
    if train.empty or evaluation.empty:
        print(f"ERROR: need both training and {eval_name} photos. Name session folders "
              "<date>_<day|night>_<zoneN|val|test>, or pass --val-person NAME.", file=sys.stderr)
        return 2
    shared = set(train["model"]) & set(evaluation["model"])
    if shared:
        print(f"NOTE: phone model(s) in both train and {eval_name}: {', '.join(sorted(shared))}")

    train = geo_data.assign_spots(train)
    evaluation = geo_data.assign_spots(evaluation)
    both = pd.concat([train, evaluation], ignore_index=True)
    feats = get_features(both, args.photos, args.backbone, args.height, args.width,
                         args.batch_size, args.workers, args.out / "features")
    train_feats, eval_feats = feats[:len(train)], feats[len(train):]
    train_xy = train[["x_m", "y_m"]].to_numpy()
    eval_xy = evaluation[["x_m", "y_m"]].to_numpy()

    print()
    center = np.tile(np.median(train_xy, axis=0), (len(eval_xy), 1))
    print(metrics.format_summary("always the centre",
                                 metrics.summarize(metrics.errors_m(center, eval_xy))))
    for k in sorted({*K_VALUES, args.k}):
        err = metrics.errors_m(knn_predict(train_feats, train_xy, eval_feats, k), eval_xy)
        print(metrics.format_summary(f"{args.backbone} k={k}", metrics.summarize(err)))

    pred = knn_predict(train_feats, train_xy, eval_feats, args.k)
    result = evaluation.assign(pred_x=pred[:, 0], pred_y=pred[:, 1],
                               error_m=metrics.errors_m(pred, eval_xy))
    print(f"\nreported result, k={args.k}:")
    medians = {}
    for col in ("lighting", "person"):
        for name, part in result.groupby(col):
            s = metrics.summarize(part["error_m"])
            medians[name] = s["median"]
            print(metrics.format_summary(f"  {name}", s))
    lo, hi = metrics.median_interval(result["error_m"], result["spot"])
    print(f"  median {result['error_m'].median():.1f} m, 95% interval {lo:.1f} to {hi:.1f}")

    out_dir = args.out / f"{args.backbone}_{eval_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    result[["path", "person", "lighting", "lat", "lon", "x_m", "y_m", "pred_x", "pred_y",
            "error_m"]].to_csv(out_dir / "predictions.csv", index=False)
    write_error_map(result, recover_reference(df), out_dir / "error_map.html")
    s = metrics.summarize(result["error_m"])
    metrics.append_result(args.out / "results.csv", {
        "run": f"knn_{args.backbone}_k{args.k}_{args.height}x{args.width}", "eval_set": eval_name,
        "n_train": len(train), "n_eval": len(result), "median": s["median"], "median_lo": lo,
        "median_hi": hi, "mean": s["mean"], "p90": s["p90"], "within_10m": s["within_10m"],
        "median_day": medians.get("day", ""), "median_night": medians.get("night", "")})

    if args.ablations:
        table = run_ablations(train, evaluation, train_feats, eval_feats, args.k, args.repeats)
        table.round(3).to_csv(out_dir / "ablations.csv", index=False)
        plot_learning_curve(table, out_dir / "learning_curve.png")
        print("\nablations (medians in metres, mean over repeats):")
        cols = ["n_train", "median", "p90", "median_day", "median_night"]
        print(table.groupby(["experiment", "setting"], sort=False)[cols].mean().round(1).to_string())
    print(f"\nwrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
