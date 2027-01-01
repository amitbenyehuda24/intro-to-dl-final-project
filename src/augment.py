"""Lighting and camera augmentations, for TRAINING only.

In a training loop (PIL in, PIL out, needs only numpy and Pillow):

    aug = Augment({"exposure": .3, "overcast": .3, "occlude": .2})
    img = aug(img, random_generator)            # numpy.random.default_rng(seed)

As files, one changed copy per photo, EXIF (GPS label) kept:

    python src/augment.py data/train_day data/train_overcast --kinds overcast

Nothing here flips, zooms or moves the scene, so the GPS label stays correct.
tilt() only turns the camera a little on the spot.
DAY kinds are for day photos. NIGHT kinds are for real night photos.
soften_night() and dusk() work on the output of augment_night.py. Try each kind as its own
run before mixing them.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _linear(img: Image.Image) -> np.ndarray:
    return (np.asarray(img.convert("RGB"), np.float32) / 255) ** 2.2


def _image(linear: np.ndarray) -> Image.Image:
    return Image.fromarray((np.clip(linear, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8))


def _blur(channel: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur of a 0..1 array."""
    small = Image.fromarray((np.clip(channel, 0, 1) * 255).astype(np.uint8))
    return np.asarray(small.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255


def _shoulder(x: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """Compress values above the knee instead of clipping them to flat white."""
    room = 1 - knee
    return np.where(x > knee, knee + room * (1 - np.exp(-(x - knee) / room)), x)


def exposure(img, rng):
    """Darker or brighter by up to about one stop."""
    return _image(_shoulder(_linear(img) * 2 ** rng.uniform(-1.2, 0.8)))


def white_balance(img, rng):
    """Colder or warmer light."""
    warm = rng.uniform(-0.18, 0.18)
    return _image(_linear(img) * np.array([1 + warm, 1, 1 - warm], np.float32))


def sky_mask(linear: np.ndarray) -> np.ndarray:
    """Soft mask of blue sky: bright, bluish, smooth, and joined to the top edge.

    The top-edge rule keeps blue umbrellas and signs out of it.
    """
    r, g, b = (linear[..., i] for i in range(3))
    blue = np.clip((b - r) / (b + 1e-3) * 4 - 0.6, 0, 1) * np.clip((b - 0.18) * 6, 0, 1)
    mask = blue * np.clip(1.5 - np.abs(g - _blur(g, 2)) * 25, 0, 1)
    h, w = mask.shape
    small = Image.fromarray((mask * 255).astype(np.uint8)).resize((48, 64), Image.Resampling.BOX)
    allowed = np.asarray(small) > 90
    joined = np.zeros_like(allowed)
    joined[0] = allowed[0]
    while True:  # grow from the top edge
        grown = joined.copy()
        grown[1:] |= joined[:-1]
        grown[:-1] |= joined[1:]
        grown[:, 1:] |= joined[:, :-1]
        grown[:, :-1] |= joined[:, 1:]
        grown &= allowed
        if (grown == joined).all():
            break
        joined = grown
    near = Image.fromarray((joined * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    near = np.asarray(near.resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255
    return _blur(mask * near, 1.2)


def overcast(img, rng):
    """Cloudy day: grey sky, weak shadows, less colour, slightly cold and dim."""
    x = _linear(img)
    strength = rng.uniform(0.6, 1.0)
    sky = sky_mask(x)
    luma = np.sqrt(x @ LUMA)
    # even out the light: divide by the wide-area brightness of the ground part
    light = _blur(luma, max(img.size) / 25) ** 2 + 0.02
    level = float(np.median(light))
    gain = np.clip((level / light) ** (0.5 * strength), 0.5, 2.5)
    y = x * gain[..., None]
    grey = (y @ LUMA)[..., None]
    y = grey + (y - grey) * (1 - 0.4 * strength)
    y = y * rng.uniform(0.6, 0.95) * np.array([0.97, 1.0, 1.04], np.float32)
    cloud = rng.uniform(0.45, 0.8) * (0.85 + 0.3 * _clouds(x.shape[:2], rng))
    mix = (sky * strength)[..., None]
    y = y * (1 - mix) + (cloud[..., None] * np.array([0.96, 0.99, 1.03], np.float32)) * mix
    return _image(_shoulder(y))


def _clouds(shape, rng) -> np.ndarray:
    """Smooth 0..1 noise."""
    noise = Image.fromarray((rng.random((5, 4)) * 255).astype(np.uint8))
    return np.asarray(noise.resize((shape[1], shape[0]), Image.Resampling.BICUBIC), np.float32) / 255


def low_sun(img, rng):
    """Early or late sun: warm light and deeper shadows."""
    x = _linear(img)
    power = rng.uniform(1.1, 1.45)
    tint = np.array([1.12, 1.0, rng.uniform(0.68, 0.85)], np.float32)
    return _image(_shoulder(0.9 * x ** power * tint))


def cast_shadow(img, rng):
    """A soft-edged shadow over part of the photo, as at another hour."""
    x = _linear(img)
    h, w = x.shape[:2]
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    side = (xx / w - rng.uniform(0.3, 0.7)) * np.cos(angle) + (yy / h - rng.uniform(0.4, 0.8)) * np.sin(angle)
    shade = np.clip(side * 40 + 0.5, 0, 1) * (1 - sky_mask(x))
    dark = np.array([0.36, 0.40, 0.48], np.float32) * rng.uniform(0.8, 1.4)
    return _image(x * (1 - shade[..., None] * (1 - dark)))


def occlude(img, rng):
    """Cover 1 to 3 small areas, as people, umbrellas and cars do."""
    out = np.asarray(img.convert("RGB")).copy()
    h, w = out.shape[:2]
    for _ in range(rng.integers(1, 4)):
        bh, bw = int(h * rng.uniform(0.12, 0.35)), int(w * rng.uniform(0.06, 0.2))
        top, left = rng.integers(h // 4, h - bh + 1), rng.integers(0, w - bw + 1)
        out[top:top + bh, left:left + bw] = rng.integers(0, 256, 3)
    return Image.fromarray(out)


def camera(img, rng):
    """Slight blur, sensor noise and JPEG-like loss of detail."""
    soft = img.convert("RGB").filter(ImageFilter.GaussianBlur(rng.uniform(0, max(img.size) / 500)))
    x = np.asarray(soft, np.float32)
    return Image.fromarray(np.clip(x + rng.normal(0, rng.uniform(1, 7), x.shape), 0, 255).astype(np.uint8))


def tilt(img, rng):
    """Phone held slightly crooked: roll up to 5 degrees, up or down up to 4.

    Same scale, no zoom. The thin empty edges are filled by stretching the border pixels.
    """
    w, h = img.size
    roll, pitch = np.radians(rng.uniform(-5, 5)), np.radians(rng.uniform(-4, 4))
    focal = 0.72 * max(w, h)  # main phone camera, 26 mm equivalent
    pad = int(0.15 * max(w, h))
    padded = np.pad(np.asarray(img.convert("RGB")), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    turn = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    nod = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    lens = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]])
    shift = np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]])
    m = shift @ lens @ nod @ turn @ np.linalg.inv(lens)  # output pixel to padded input pixel
    return Image.fromarray(padded).transform((w, h), Image.Transform.PERSPECTIVE,
                                             (m / m[2, 2]).ravel()[:8], Image.Resampling.BICUBIC)


def motion_blur(img, rng):
    """Real night photo, smeared in one direction by a hand that moved."""
    x = _linear(img)
    h, w = x.shape[:2]
    length = max(w, h) * rng.uniform(0.006, 0.03)
    angle = rng.uniform(0, np.pi)
    steps = max(3, int(np.ceil(length)))
    pad = int(length) + 2
    padded = np.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    total = np.zeros_like(x)
    for t in np.linspace(-0.5, 0.5, steps):
        top = pad + round(t * length * np.sin(angle))
        left = pad + round(t * length * np.cos(angle))
        total += padded[top:top + h, left:left + w]
    return _image(total / steps)


def night_exposure(img, rng):
    """Real night photo, taken with a shorter or longer exposure, with its noise."""
    x = _shoulder(_linear(img) * 2 ** rng.uniform(-1.3, 1.0), 0.7)
    noise = rng.normal(0, 1, x.shape).astype(np.float32) * np.sqrt(x + 0.002) * rng.uniform(0.01, 0.05)
    return _image(x + noise)


def lamp_colour(img, rng):
    """Real night photo under lamps of another colour (orange to cold white)."""
    warm = rng.uniform(-0.3, 0.35)
    return _image(_linear(img) * np.array([1 + warm, 1, 1 - warm], np.float32))


def lamp_glare(img, rng):
    """Real night photo with stronger halos around the lamps."""
    x = _linear(img)
    bright = np.clip(x - 0.6, 0, 1)
    radius = max(img.size) * rng.uniform(0.015, 0.05)
    halo = np.stack([_blur(np.sqrt(bright[..., c]), radius) ** 2 for c in range(3)], -1)
    return _image(_shoulder(x + halo * rng.uniform(2.0, 6.0)))


def soften_night(day: Image.Image, night: Image.Image, rng, reference: Image.Image | None = None):
    """Fix the glowing umbrellas and trees that the night network paints.

    Colourful things in the day photo (umbrellas, plants, chairs) are not lamps:
    they keep their colour and get a plain darkening. Grey things (walls,
    windows, paving) keep the light that the network painted. With a reference
    (any real night photo from the TRAINING set) the average brightness
    and contrast also move towards that photo.
    """
    d = _linear(day)
    n = _linear(night.resize(day.size, Image.Resampling.BILINEAR) if night.size != day.size else night)
    day_luma, night_luma = d @ LUMA, n @ LUMA
    sky = sky_mask(d)
    colourful = np.clip((d.max(-1) - d.min(-1)) / (d.max(-1) + 0.008) * 2.5 - 0.9, 0, 1) * (1 - sky)
    colourful = _blur(colourful, max(day.size) / 200)
    dark = day_luma * rng.uniform(0.1, 0.25)
    keep = rng.uniform(0.75, 1.0) * (1 - 0.8 * colourful)
    luma = np.exp(keep * np.log(night_luma + 1e-3) + (1 - keep) * np.log(dark + 1e-3)) - 1e-3
    luma = np.clip(luma, 0, 1)
    if reference is not None:
        own, ref = np.log(luma + 3e-3), np.log(_linear(reference) @ LUMA + 3e-3)
        spread = np.clip(ref.std() / (own.std() + 1e-3), 0.7, 1.4)
        moved = (own - own.mean()) * spread + ref.mean()
        luma = np.clip(np.exp(0.4 * own + 0.6 * moved) - 3e-3, 0, None)
    lamp = np.array([1.12, 1.0, 0.72], np.float32)
    day_tint = np.clip(d / (day_luma[..., None] + 1e-3), 0, 3) * lamp
    night_tint = np.clip(n / (night_luma[..., None] + 1e-3), 0, 3)
    share = np.maximum(0.5, colourful)[..., None] * (1 - sky[..., None])
    tint = share * day_tint + (1 - share) * night_tint
    tint /= (tint @ LUMA)[..., None] + 1e-3
    return _image(_shoulder(luma[..., None] * tint))


def dusk(day: Image.Image, night: Image.Image, rng):
    """Twilight: what is left of the daylight, dim and blue, plus the night lamps."""
    soft = _linear(soften_night(day, night, rng))
    x = _linear(day)
    sky = sky_mask(x)[..., None]
    tint = sky * np.array([0.6, 0.85, 1.6], np.float32) + (1 - sky) * np.array([0.85, 0.97, 1.2], np.float32)
    left = x * tint * rng.uniform(0.03, 0.14) * (1 + sky)
    return _image(_shoulder(left + soft * rng.uniform(1.0, 1.8)))


DAY = {f.__name__: f for f in (exposure, white_balance, overcast, low_sun, cast_shadow, tilt, occlude, camera)}
NIGHT = {f.__name__: f for f in (night_exposure, lamp_colour, lamp_glare, motion_blur, tilt, occlude, camera)}
KINDS = {**DAY, **NIGHT}


class Augment:
    """Apply each named kind with its own probability, in a fixed order."""

    def __init__(self, chances: dict[str, float]):
        unknown = set(chances) - set(KINDS)
        if unknown:
            raise ValueError(f"unknown kinds {sorted(unknown)}, choose from {sorted(KINDS)}")
        self.chances = chances

    def __call__(self, img: Image.Image, rng: np.random.Generator) -> Image.Image:
        for name, function in KINDS.items():
            if rng.random() < self.chances.get(name, 0):
                img = function(img, rng)
        return img


def main(argv=None) -> int:
    from augment_night import convert_folder

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--kinds", nargs="+", required=True, choices=sorted(KINDS))
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not args.photos.is_dir():
        parser.error(f"no such folder: {args.photos}")
    if args.out.resolve().is_relative_to(args.photos.resolve()):
        parser.error("the output folder must be outside the photos folder")
    rng = np.random.default_rng(args.seed)
    aug = Augment({kind: 1.0 for kind in args.kinds})
    done, failed = convert_folder(args.photos, args.out, lambda img: aug(img, rng),
                                  args.width, args.height, tag="_".join(sorted(args.kinds)))
    print(f"converted {done}, failed {failed}: {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
