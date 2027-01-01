# Campus Image-to-GPS Regression

Deep-learning final project: predict the GPS position of the camera from a single
photo taken on the BGU campus (buildings 26-35 and the plaza east of them).

## Setup

```bash
python -m pip install -r requirements.txt
```

Tested with Python 3.11 on Windows.

## 1. Extracting GPS labels from photos

`src/extract_gps.py` reads the EXIF metadata of every `.jpg`/`.jpeg`/`.heic`
photo under a folder (recursively) and writes one CSV row per image.

```bash
python src/extract_gps.py data/raw labels.csv
python src/extract_gps.py data/raw labels.csv --map labels_map.html
python src/extract_gps.py data/raw labels.csv --ref-lat 31.26200000 --ref-lon 34.80200000
```

### Collecting photos in the shared Google Drive folder

The team uploads all photos into one shared Drive folder, one subfolder per
person (e.g. `campus_photos/ofek/`). Shooting rules: camera app, phone held
upright, 4:3, no zoom, no special modes, location access on for the camera.

- Upload the **original files** with the Google Drive app or drive.google.com.
  **Never through WhatsApp or Telegram**: they strip the EXIF, so the photo
  loses its GPS label. iPhone photos can stay `.heic`.
- After the first upload from each phone, run the extractor once and check that
  person's photos are not all `missing_gps`. Some upload paths drop the location
  (e.g. iPhone "Options > Location" switched off in the share sheet).

There are two ways to run on that folder:

**Colab (the team's default, no download needed).** The notebook
`notebooks/extract_gps_colab.ipynb` is self-contained: the script is embedded in
it, so no code has to be copied to Drive.

1. Go to colab.research.google.com > File > Upload notebook, and pick
   `notebooks/extract_gps_colab.ipynb` (or put it in Drive and open it with Colab).
2. In the config cell set `PHOTOS_DIR`, e.g. `/content/drive/MyDrive/campus_photos`.
3. Runtime > Run all, and allow Drive access.

It writes `labels.csv` and `labels_map.html` to `<photos folder>_labels/` next to
the photos folder, and shows a per-person table (one row per top-level
subfolder) and the map. If `PHOTOS_DIR` is wrong, it lists folders with the same
name it can find. If the folder was shared with you, first add it to your Drive
(right-click > Organise > Add shortcut > My Drive), otherwise Colab cannot see it.

After changing `src/extract_gps.py`, rebuild the notebook (a test fails until you do):

```bash
python notebooks/build_colab_notebook.py
```

**Your computer with Google Drive for desktop.** The folder appears as a local
path, so the script runs on it directly:

```bash
python src/extract_gps.py "G:/My Drive/campus_photos" labels.csv --map labels_map.html --workers 16
```

Each file read on a Drive mount is a network fetch, so files are read in
parallel (`--workers`, default 8). The first run over thousands of photos can
take a few minutes. If two teammates upload the same photo, the later copy gets
the `duplicate` flag (same capture time, phone and file size), so it cannot leak
between training and validation.

### Output columns

| column | meaning |
|---|---|
| `path` | path relative to the input folder (always `/` separators) |
| `lat`, `lon` | signed decimal degrees (WGS84); South and West are negative |
| `x_m`, `y_m` | local metres east / north of the reference point |
| `altitude_m` | GPS altitude (negative below sea level) |
| `img_direction_deg`, `img_direction_ref` | compass heading of the camera (0 = north, clockwise); `T` = true north, `M` = magnetic |
| `h_error_m` | horizontal accuracy in metres (`GPSHPositioningError`, written by iPhones; usually empty on Android) |
| `datetime` | capture time, ISO 8601, with the UTC offset when the phone writes it |
| `make`, `model` | phone |
| `width`, `height`, `orientation` | stored pixel size and EXIF orientation (1 = as stored, 6/8 = rotated 90 degrees) |
| `shape` | `portrait` / `landscape` as the photo is shown, after the EXIF rotation. Upright JPEGs are usually stored 4032x3024 with orientation 6; HEIC is already rotated on reading |
| `focal_length_mm`, `focal_length_35mm`, `digital_zoom_ratio` | lens info |
| `file_size` | bytes |
| `flags` | `;`-separated problems, empty when the row is clean (see below) |
| `duplicate_of` | for a `duplicate` row, the path of the copy that is kept |

Latitude is the angle north (+) or south (-) of the equator; longitude is the
angle east (+) or west (-) of the Greenwich meridian. EXIF stores each as
degrees, minutes, seconds plus a hemisphere letter; the script converts them to
`deg + min/60 + sec/3600`, negated for S and W.

### Flags

Rows are never dropped silently; they get a flag instead:

- `missing_gps`: no usable GPS (location off, EXIF stripped, or a (0, 0) fix).
- `not_4_3`: the image is not 4:3 (3:4 upright photos count as 4:3).
- `digital_zoom`: `DigitalZoomRatio` > 1. Note this does not detect switching to
  the tele or ultra-wide lens; check `focal_length_35mm` for that (about 24-28 mm
  is the main lens).
- `missing_heading`: no compass heading (still usable for training).
- `duplicate`: the same photo is already in the table under another path
  (`duplicate_of`). Drop these rows before training.
- `read_error`: the file could not be opened; the reason is printed.

macOS `._*.jpg` metadata files are ignored. At the end the script prints counts
per phone, per shape and per flag, the list of images
without GPS, the bounding box, and the reference point.

### Local metric coordinates

`x_m`/`y_m` use an equirectangular projection around a reference point:

```
x = (lon - lon0) * cos(lat0) * R      (east, metres, angles in radians)
y = (lat - lat0) * R                  (north)
R = 6371008.8 m
```

Over a few hundred metres the error is a few centimetres, far below GPS noise.
By default the reference is the mean of all images with GPS, which **moves
whenever photos are added** (and a single bad point far away distorts it). Once
the real dataset exists, take the reference printed by the first run and always
pass it with `--ref-lat/--ref-lon`, so `x_m`/`y_m` stay comparable between runs.

### Map for checking labels

`--map out.html` writes an interactive map (OpenStreetMap and satellite layers):
one colour per phone, an arrow for the compass heading, and a faint circle for
the reported accuracy. Click a point to see its file and metadata. Points inside
buildings or outside the campus area are bad labels.

## 2. Baseline without training

`src/baseline_knn.py` turns every photo into a feature vector with a pretrained
network, finds the most similar training photos, and averages their positions.
It gives the first error in metres and shows how much data is needed.

```bash
python src/baseline_knn.py --labels data/labels.csv --photos data/campus_photos --ablations
```

`--photos` is the folder that the paths in `labels.csv` start from. Backbones:
`dinov2_b` (default), `dinov2_s`, `resnet50`, `convnext_t`. The first use of each
downloads its weights; if the cluster's compute nodes have no internet, run it
once on a node that has. On a Slurm cluster: `sbatch scripts/run_baseline.sbatch`.

### Split

The split comes from the session folder names, never from single images:

```
ofek/2026-12-25_day_zone1/     training
amit/2026-12-27_day_val/       validation: every experiment is measured here
idan/2026-12-27_night_test/    locked internal test: only with --final-test, once
```

If no folder ends in `_val`, `--val-person amit` uses that person's photos instead.
Rows flagged `missing_gps`, `read_error`, `duplicate`, `digital_zoom` or `not_4_3`,
and points more than 1 km from the median, are dropped, and the counts are printed.

### Output (`runs/`)

| file | content |
|---|---|
| `results.csv` | one line per run: median, mean, p90, day and night, 95% interval of the median |
| `<backbone>_val/predictions.csv` | true and predicted position and error per image |
| `<backbone>_val/error_map.html` | line from each true position to its prediction; green up to 5 m, orange up to 15 m, red above |
| `<backbone>_val/ablations.csv` | error with fewer locations, fewer directions, wider spacing, day or night only |
| `<backbone>_val/learning_curve.png` | error against the number of training photos |

"Fewer directions" keeps every 2nd or 4th shot of a spot in shooting order, so it
assumes the photographer turned steadily in one direction.

New training code should load data with `src/geo_data.py` and report through
`src/metrics.py`, so that all runs are comparable.

### Checking search results with matching points

`src/rerank.py` takes the 20 or so stored photos that any search found, counts the
points that really match, and corrects the position:

```bash
python src/rerank.py --candidates candidates.csv --labels data/labels.csv --photos data/campus_photos
```

`candidates.csv` has the columns `query,stored,score` (higher score is better), with
paths as in `labels.csv`. List only stored photos from other dates than the query. It
prints the error before and after, the misses fixed and the correct answers broken, and
writes `runs/rerank/predictions.csv`. To use it inside `predict_gps`, see the top of the file.

Pilot of 1 Jan 2027: 630 stored photos, 220 test photos, frozen DINOv2 search. For the
135 test photos that have a stored photo from another date within 7 m and 35 degrees:

| method | median error | within 10 m |
|---|---|---|
| search only | 17.0 m | 32% |
| search + SIFT | 13.7-16.0 m | 36-39% |
| search + DINOv2 patches | 14.0 m | 38% |
| search + both | 11.0-11.4 m | 44-49% |

The ranges are the pilot script and this packaged version, run on the same photos. This
version fixed 21 of 92 misses and broke 4 of 43 correct answers. For the other 85 photos
there is no clear gain. This search is much weaker than the team's model, so **the gain on
top of that model is not known yet**. It takes about 3 seconds per photo on a laptop CPU,
not counting the DINOv2 network.

## 3. Tests

```bash
python -m pytest
```

The tests cover the DMS-to-decimal conversion, the projection (against a known
distance and against haversine), and an end-to-end run on synthetic images.
To generate the synthetic images yourself:

```bash
python tests/make_synthetic_images.py synthetic_demo/photos
python src/extract_gps.py synthetic_demo/photos synthetic_demo/labels.csv --map synthetic_demo/map.html
```

## Finding blurry photos

```
python src/find_blurry.py photos/ blurry.csv
```

Scores every photo and marks motion-blurred ones as `blurry`; it deletes nothing.
Look at the marked photos before removing them. Raise `--threshold` to flag more.

## Augmentations (training only)

Never change validation or test photos.

### Night versions of day photos

```
python src/augment_night.py data/train_day data/train_night
python src/augment_night.py data/train_day data/train_softnight --soften --reference data/train_night_real
python src/augment_night.py data/train_day data/train_dusk --dusk
```

Turns day photos into night photos with a day-to-night GAN made for recognising
places ([Dark Side Augmentation](https://github.com/mohwald/gandtr), ICCV 2023).
Copies keep the GPS label, heading and capture time. The first run downloads
45 MB, so run it once on a node with internet.

The GAN sometimes paints umbrellas and trees as lamps. `--soften` gives colourful
objects their own colour and a plain darkening, and keeps the light on walls and
windows. `--reference` moves the brightness towards our real night photos; use
training photos only, as JPEG. Very dark trees can still glow a little.
`--dusk` makes twilight instead: dim, slightly blue daylight plus the lamps.

**It helps when the search itself is trained on it.** Idan's run of 31 Dec 2026,
day photos only for training and storage, 1,432 real evening photos as queries:

| method | average error | within 10 m |
|---|---|---|
| no training, no augmentation | 7.5 m | 81% |
| changed copies added to the stored photos | 7.5-7.6 m | 81-82% |
| search trained without augmentation | 9.0 m | 77% |
| search trained with crop, colour and blur | 9.5 m | 77% |
| search trained with the same plus night versions | 6.9 m | 84% |

With frozen features it does not help (30 Dec, 300 day photos, 200 night queries,
median error 10.9 m without and 12.9 m with night versions), which agrees with the
second row.

### Light, weather and camera

`src/augment.py` changes photos while training, or writes changed copies:

```python
from augment import Augment
aug = Augment({"overcast": 0.3, "exposure": 0.3})
img = aug(img, rng)  # PIL image, numpy.random.default_rng(seed)
```

```
python src/augment.py data/train_day data/train_overcast --kinds overcast
```

| kind | for | what it does |
|---|---|---|
| `exposure` | day | darker or brighter by up to about one stop |
| `white_balance` | day | colder or warmer light |
| `overcast` | day | grey sky, weaker shadows, less colour |
| `low_sun` | day | warm light, deeper shadows |
| `cast_shadow` | day | soft-edged shadow over part of the photo |
| `night_exposure` | real night | shorter or longer exposure, with noise |
| `lamp_colour` | real night | lamps from orange to cold white |
| `lamp_glare` | real night | halos around lamps |
| `motion_blur` | real night | smear in one direction, from a hand that moved |
| `tilt` | both | phone held crooked: roll up to 5 degrees, up or down up to 4, no zoom |
| `occlude` | both | covers small areas, as people and umbrellas do |
| `camera` | both | slight blur and sensor noise |

There is no flip, zoom or crop: they show a place that does not exist or change
the apparent distance.

### Runs to compare

Only the night versions without `--soften` have been measured in a trained search.
A small head trained on frozen features (300 day photos, CPU) did not reproduce that
gain, so it cannot rank the other kinds. Train the search once per row, change one
thing at a time, and test on evening and on day photos from days left out:

| run | training photos |
|---|---|
| A | day + night versions (the 6.9 m run) |
| B | day + `--soften` night versions |
| C | day + `--soften --reference` night versions |
| D | A + `overcast` |
| E | A + `exposure` |
| F | A + `low_sun` and `cast_shadow` |
| G | A + `occlude` |
| H | A + real night photos |
| I | H + `night_exposure`, `lamp_colour` and `lamp_glare` on the real night photos |
| J | A + `--dusk` versions |
| K | A + `tilt` |
| L | H + `motion_blur` on the real night photos |

Then combine only the kinds that beat A.
