"""Make night versions of day photos, for TRAINING only.

    python src/augment_night.py data/train_day data/train_night

Every photo in the input folder gets a night copy in the output folder, under
the same subfolders. Copies keep the EXIF, so extract_gps.py reads the same GPS
label, heading and capture time from them. Never convert validation or test
photos: they must stay real.

Generator: day-to-night GANs from "Dark Side Augmentation" (Mohwald, Jenicek,
Chum, ICCV 2023), https://github.com/mohwald/gandtr (MIT), built for finding
places across day and night. The network code and the weights (45 MB) are
downloaded to --cache on the first run, so on a cluster run it once on a node
that has internet. Needs only torch, about 1.5 GB of GPU memory or less.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from augment import dusk, soften_night

CODE_URL = ("https://raw.githubusercontent.com/mohwald/gandtr/HEAD/"
            "mdir/components/model/network/p2p_networks.py")
WEIGHTS_URL = ("http://ptak.felk.cvut.cz/personal/jenicto2/download/iccv23_gan/"
               "hedngan_generator_X.pth")
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".heic", ".heif"}
ORIENTATION, SOFTWARE = 0x0112, 0x0131


def fetch(url: str, folder: Path) -> Path:
    target = folder / url.rsplit("/", 1)[1]
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.replace(target)
    return target


def load_generator(cache: Path, device: str):
    import torch

    spec = importlib.util.spec_from_file_location("p2p_networks", fetch(CODE_URL, cache))
    networks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(networks)
    model = networks.ResnetGenerator(3, 3, norm_layer="batch", n_blocks=9,
                                     no_antialias=True, no_antialias_up=True)
    # weights_only: the file may hold tensors and plain values, never code
    state = torch.load(fetch(WEIGHTS_URL, cache), map_location="cpu", weights_only=True)
    model.load_state_dict(state["net"]["model_state"] if "net" in state else state["model_state"])
    return model.eval().to(device)


def to_night(model, img: Image.Image, device: str) -> Image.Image:
    import torch
    from torchvision.transforms.functional import to_pil_image, to_tensor

    x = (to_tensor(img) * 2 - 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        y = model(x)[0]
    return to_pil_image((y.float().cpu() * 0.5 + 0.5).clamp(0, 1))


def convert_folder(src: Path, out: Path, convert, width: int, height: int,
                   tag: str = "night") -> tuple[int, int]:
    """Convert every photo under src. Returns (converted, failed)."""
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        print("pillow-heif is missing, HEIC photos will fail", file=sys.stderr)
    files = [f for f in sorted(src.rglob("*"))
             if f.suffix.lower() in PHOTO_SUFFIXES and not f.name.startswith("._")]
    done = failed = 0
    for f in files:
        # the extension stays in the name so IMG_1.HEIC and IMG_1.JPG do not collide
        target = out / f.relative_to(src).parent / f"{f.stem}_{f.suffix[1:].lower()}_{tag}.jpg"
        if target.exists():
            continue
        try:
            with Image.open(f) as img:
                exif = img.getexif()
                upright = ImageOps.exif_transpose(img).convert("RGB")
        except Exception as error:
            print(f"failed: {f}: {error}", file=sys.stderr)
            failed += 1
            continue
        size = (width, height) if upright.height >= upright.width else (height, width)
        night = convert(ImageOps.fit(upright, size, Image.Resampling.LANCZOS))
        exif[ORIENTATION] = 1  # already upright
        exif[SOFTWARE] = f"synthetic {tag}"
        target.parent.mkdir(parents=True, exist_ok=True)
        night.save(target, quality=93, exif=exif)
        done += 1
        if done % 50 == 0:
            print(f"{done} converted")
    return done, failed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=576, help="multiple of 4")
    parser.add_argument("--height", type=int, default=768, help="multiple of 4")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "gandtr")
    parser.add_argument("--soften", action="store_true",
                        help="keep object colours and stop umbrellas and trees from glowing")
    parser.add_argument("--dusk", action="store_true",
                        help="twilight instead of full night: dim blue daylight plus the lamps")
    parser.add_argument("--reference", type=Path,
                        help="folder of real night TRAINING photos (JPEG) that set the brightness, with --soften")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not args.photos.is_dir():
        parser.error(f"no such folder: {args.photos}")
    if args.out.resolve().is_relative_to(args.photos.resolve()):
        parser.error("the output folder must be outside the photos folder")
    if args.dusk and args.soften:
        parser.error("choose --dusk or --soften")
    if args.reference and not args.soften:
        parser.error("--reference needs --soften")
    references = [f for f in sorted(args.reference.rglob("*"))
                  if f.suffix.lower() in {".jpg", ".jpeg"}] if args.reference else []
    if args.reference and not references:
        parser.error(f"no JPEG photos in {args.reference}")

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_generator(args.cache, device)
    rng = np.random.default_rng(args.seed)

    def convert(img):
        night = to_night(model, img, device)
        if args.dusk:
            return dusk(img, night, rng)
        if not args.soften:
            return night
        reference = None
        if references:
            with Image.open(references[rng.integers(len(references))]) as photo:
                photo.draft("RGB", (800, 800))
                reference = photo.convert("RGB")
        return soften_night(img, night, rng, reference)

    done, failed = convert_folder(args.photos, args.out, convert, args.width, args.height,
                                  tag="dusk" if args.dusk else "softnight" if args.soften else "night")
    print(f"converted {done}, failed {failed}, on {device}: {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
