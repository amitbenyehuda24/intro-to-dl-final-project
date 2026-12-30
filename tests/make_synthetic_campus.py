"""Render a toy campus: coloured pillars seen from known positions, saved as
photos with EXIF, in the team's folder layout. It checks that the pipeline
works; its error in metres says nothing about the real campus.

    python tests/make_synthetic_campus.py synthetic_campus
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_gps import local_xy_to_latlon  # noqa: E402
from make_synthetic_images import BASE_LAT, BASE_LON, build_exif  # noqa: E402

WIDTH, HEIGHT, FOV_DEG = 240, 320, 55


def render(x, y, heading, pillars, night) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT), (150, 190, 230))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, HEIGHT // 2, WIDTH, HEIGHT], fill=(170, 160, 140))
    dist = np.hypot(pillars["x"] - x, pillars["y"] - y)
    for i in np.argsort(-dist):  # far pillars first
        bearing = np.degrees(np.arctan2(pillars["x"][i] - x, pillars["y"][i] - y))
        rel = (bearing - heading + 180) % 360 - 180
        if abs(rel) > FOV_DEG or dist[i] < 1:
            continue
        cx = WIDTH * (0.5 + rel / FOV_DEG)
        half_w, half_h = 600 / dist[i], 1500 / dist[i]
        draw.rectangle([cx - half_w, HEIGHT / 2 - half_h, cx + half_w, HEIGHT / 2 + half_h / 2],
                       fill=tuple(int(c) for c in pillars["color"][i]))
    return img.point(lambda v: int(v * 0.35)) if night else img


def make_synthetic_campus(out_dir, nx=6, ny=4, spacing=10.0, n_eval=20, seed=0) -> int:
    """nx x ny spots, 8 directions, day and night; plus random val/test walks."""
    out_dir, rng, count = Path(out_dir), np.random.default_rng(seed), 0
    w, h = (nx - 1) * spacing, (ny - 1) * spacing
    pillars = {"x": rng.uniform(-15, w + 15, 50), "y": rng.uniform(-15, h + 15, 50),
               "color": rng.integers(20, 256, (50, 3))}

    def shoot(folder, model, points, n_dirs, night):
        nonlocal count
        when = datetime(2026, 12, 27, 18 if night else 11)
        (out_dir / folder).mkdir(parents=True, exist_ok=True)
        for x, y in points:
            gps = (x + rng.normal(0, 1.5), y + rng.normal(0, 1.5))
            lat, lon = local_xy_to_latlon(*gps, BASE_LAT, BASE_LON)
            start = rng.uniform(0, 360) if n_dirs < 8 else 0
            for d in range(n_dirs):
                heading = (start + d * 360 / n_dirs + rng.normal(0, 4)) % 360
                exif = build_exif(make="Test", model=model, lat=lat, lon=lon, heading=heading,
                                  when=when.strftime("%Y:%m:%d %H:%M:%S"))
                render(x, y, heading, pillars, night).save(
                    out_dir / folder / f"IMG_{count:05d}.jpg", exif=exif)
                count, when = count + 1, when + timedelta(seconds=3)
            when += timedelta(seconds=20)

    grid = [(i * spacing, j * spacing) for j in range(ny) for i in range(nx)]
    walk = lambda: np.column_stack([rng.uniform(0, w, n_eval), rng.uniform(0, h, n_eval)])
    for night, light in ((False, "day"), (True, "night")):
        shoot(f"ofek/2026-12-27_{light}_zone1", "Phone O", grid, 8, night)
        shoot(f"amit/2026-12-27_{light}_val", "Phone A", walk(), 2, night)
        shoot(f"idan/2026-12-27_{light}_test", "Phone I", walk(), 2, night)
    return count


if __name__ == "__main__":
    print(make_synthetic_campus(sys.argv[1] if len(sys.argv) > 1 else "synthetic_campus"), "photos")
