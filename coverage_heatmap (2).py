"""
coverage_heatmap.py
-------------------
Builds a data-coverage heatmap for the Campus Image-to-GPS project.

Scans a folder (recursively) of photos, reads the GPS / time / phone model
from EXIF, and produces:
  * coverage_map.html  - interactive map: heatmap + grid of cells colored by
                         image count + (optional) individual points
  * photos_index.csv   - one row per image (path, lat, lon, x/y meters, time,
                         phone, ...). Re-runs only read NEW files (cache).

Usage (Colab):
    from google.colab import drive
    drive.mount('/content/drive')
    !pip install -q folium pillow pillow-heif
    !python coverage_heatmap.py "/content/drive/MyDrive/<your project folder>" --cell 10

Usage (local):
    pip install folium pillow pillow-heif
    python coverage_heatmap.py path/to/photos --cell 10 --min-count 5
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime

from PIL import Image

try:  # iPhone HEIC support (optional)
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_OK = True
except ImportError:
    HEIC_OK = False

import folium
from folium.plugins import HeatMap
from folium.elements import JSCSSMixin


class _HeatJS(JSCSSMixin, folium.MacroElement):
    """Adds only the leaflet.heat script (in the right order); the heatmap
    itself is drawn in the browser."""
    default_js = HeatMap.default_js

VERSION = "1.6 (2026-12-28: day/dark by sunset, 2-hour blocks)"

# Time filters on the map
BLOCK_HOURS = 2                 # size of the hour blocks
BLOCK_START, BLOCK_END = 7, 21  # blocks cover 07:00-21:00
DARK_AFTER_SUNSET_MIN = 20      # "dark" starts this many minutes after sunset
                                # (and ends this many minutes before sunrise)
LOCAL_TZ = "Asia/Jerusalem"     # EXIF times are local phone time

IMG_EXT = {".jpg", ".jpeg", ".heic", ".heif", ".png"}
GPS_IFD = 0x8825
EXIF_IFD = 0x8769
EARTH_R = 6378137.0  # meters (WGS84 equatorial radius)

CSV_FIELDS = ["path", "size", "lat", "lon", "x_m", "y_m", "datetime", "sunset", "light",
              "hour", "phone", "has_gps"]


# ----------------------------------------------------------------- EXIF utils
def _to_deg(dms, ref):
    d, m, s = (float(v) for v in dms)
    deg = d + m / 60.0 + s / 3600.0
    return -deg if ref in ("S", "W") else deg


def read_exif(path):
    """Return dict with lat, lon, datetime, phone (None where missing)."""
    out = {"lat": None, "lon": None, "datetime": None, "phone": None}
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            if not exif:
                return out
            make = (exif.get(0x010F) or "").strip()
            model = (exif.get(0x0110) or "").strip()
            phone = model if model.startswith(make) else f"{make} {model}".strip()
            out["phone"] = phone or None

            sub = exif.get_ifd(EXIF_IFD)
            dt = sub.get(0x9003) or exif.get(0x0132)  # DateTimeOriginal / DateTime
            if dt:
                try:
                    out["datetime"] = datetime.strptime(str(dt).strip("\x00 "), "%Y:%m:%d %H:%M:%S")
                except ValueError:
                    pass

            gps = exif.get_ifd(GPS_IFD)
            if gps and 2 in gps and 4 in gps:
                lat = _to_deg(gps[2], gps.get(1, "N"))
                lon = _to_deg(gps[4], gps.get(3, "E"))
                if not (lat == 0 and lon == 0):
                    out["lat"], out["lon"] = lat, lon
    except Exception as e:  # corrupt / unsupported file
        print(f"  ! could not read {path}: {e}", file=sys.stderr)
    return out


# ----------------------------------------------------------- sunrise/sunset
def sun_times(day, lat, lon):
    """Sunrise and sunset (local datetimes) for a date and place.

    NOAA solar-position formulas, no internet needed; accurate to ~1 minute.
    """
    from datetime import timedelta, timezone
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(LOCAL_TZ)
    except Exception:  # no tz database: Israel standard time
        tz = timezone(timedelta(hours=2))
    n = day.timetuple().tm_yday
    g = 2 * math.pi / 365 * (n - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
            - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
            - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    phi = math.radians(lat)
    cos_ha = (math.cos(math.radians(90.833)) / (math.cos(phi) * math.cos(decl))
              - math.tan(phi) * math.tan(decl))
    ha = math.degrees(math.acos(max(-1.0, min(1.0, cos_ha))))
    midnight = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    rise = midnight + timedelta(minutes=720 - 4 * (lon + ha) - eqt)
    sset = midnight + timedelta(minutes=720 - 4 * (lon - ha) - eqt)
    return (rise.astimezone(tz).replace(tzinfo=None),
            sset.astimezone(tz).replace(tzinfo=None))


def light_of(dt, lat, lon):
    """'day' or 'dark' for a local datetime, from that date's sunrise/sunset."""
    from datetime import timedelta
    rise, sset = sun_times(dt.date(), lat, lon)
    margin = timedelta(minutes=DARK_AFTER_SUNSET_MIN)
    return ("day" if rise - margin <= dt < sset + margin else "dark"), sset


# ----------------------------------------------------------- geo projection
def make_projection(lat0, lon0):
    """Local equirectangular projection (accurate to cm over a campus)."""
    k = math.cos(math.radians(lat0))

    def to_xy(lat, lon):
        x = math.radians(lon - lon0) * EARTH_R * k
        y = math.radians(lat - lat0) * EARTH_R
        return x, y

    def to_latlon(x, y):
        lat = lat0 + math.degrees(y / EARTH_R)
        lon = lon0 + math.degrees(x / (EARTH_R * k))
        return lat, lon

    return to_xy, to_latlon


# ---------------------------------------------------------------- scanning
def scan(folder, cache_csv):
    cache = {}
    if os.path.exists(cache_csv):
        with open(cache_csv, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cache[(r["path"], r["size"])] = r

    rows, new = [], 0
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            if fn.lower().endswith((".heic", ".heif")) and not HEIC_OK:
                print(f"  ! skipping HEIC (pip install pillow-heif): {fn}", file=sys.stderr)
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, folder)
            size = str(os.path.getsize(p))
            if (rel, size) in cache:
                rows.append(cache[(rel, size)])
                continue
            e = read_exif(p)
            new += 1
            rows.append({
                "path": rel, "size": size,
                "lat": e["lat"] if e["lat"] is not None else "",
                "lon": e["lon"] if e["lon"] is not None else "",
                "datetime": e["datetime"].isoformat() if e["datetime"] else "",
                "hour": e["datetime"].hour if e["datetime"] else "",
                "phone": e["phone"] or "",
                "has_gps": int(e["lat"] is not None),
            })
            if new % 100 == 0:
                print(f"  read {new} new images...")
    print(f"Scanned {len(rows)} images ({new} new, {len(rows) - new} from cache).")
    return rows


# ---------------------------------------------------------------- map
def count_color(c, vmax):
    """Red (few) -> yellow -> green (many)."""
    t = min(c / vmax, 1.0) if vmax else 0
    if t < 0.5:
        r, g = 220, int(60 + 340 * t)
    else:
        r, g = int(220 - 360 * (t - 0.5)), 200
    return f"#{r:02x}{g:02x}50"


def build_map(rows, cell, min_count, out_html, show_points, sat_zoom=18, map_zoom=18):
    pts = [r for r in rows if str(r["has_gps"]) == "1"]
    if not pts:
        raise SystemExit("No images with GPS found - check that location tagging is on.")

    lats = [float(r["lat"]) for r in pts]
    lons = [float(r["lon"]) for r in pts]
    lat0, lon0 = sum(lats) / len(lats), sum(lons) / len(lons)
    to_xy, _ = make_projection(lat0, lon0)

    # ---- per-image fields: meters, decimal hour, day/dark from that date's sunset
    phones = sorted({r["phone"] or "?" for r in pts})
    data = []
    for r in pts:
        lat, lon = float(r["lat"]), float(r["lon"])
        x, y = to_xy(lat, lon)
        r["x_m"], r["y_m"] = round(x, 2), round(y, 2)
        hour, light = None, None
        r["light"], r["sunset"] = "", ""
        if r["datetime"]:
            dt = datetime.fromisoformat(r["datetime"])
            hour = round(dt.hour + dt.minute / 60, 3)
            light, sset = light_of(dt, lat, lon)
            r["light"], r["sunset"] = light, sset.strftime("%H:%M")
        data.append([round(lat, 7), round(lon, 7), r["x_m"], r["y_m"], hour,
                     {"day": 1, "dark": 0}.get(light, -1), phones.index(r["phone"] or "?"),
                     os.path.basename(r["path"]), r["datetime"][:16].replace("T", " "),
                     r["sunset"]])

    blocks = [(h, min(h + BLOCK_HOURS, BLOCK_END))
              for h in range(BLOCK_START, BLOCK_END, BLOCK_HOURS)]

    # ---- map + base layers ---------------------------------------------------
    m = folium.Map(location=[lat0, lon0], zoom_start=18, max_zoom=22,
                   tiles=None, control_scale=True, prefer_canvas=True)
    # With tiles=None folium drops max_zoom, so Leaflet would fall back to a
    # layer's limit and block deeper zoom. Set it on the map.
    m.options["maxZoom"] = 22
    # Base maps from Esri's public tile servers: unlike OpenStreetMap's and
    # CARTO's they need no Referer and no API key, so they load inside Colab
    # and in a locally opened HTML file. max_native_zoom = deepest zoom Esri
    # has images for here; beyond it Leaflet enlarges those images (if set too
    # high, Esri returns "Map data not yet available" tiles instead).
    esri = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
    folium.TileLayer(
        tiles=esri.format("World_Street_Map"), attr="Esri, HERE, Garmin, OpenStreetMap",
        name="Map", max_zoom=22, max_native_zoom=map_zoom,
    ).add_to(m)
    folium.TileLayer(
        tiles=esri.format("World_Imagery"), attr="Esri World Imagery",
        name="Satellite", max_zoom=22, max_native_zoom=sat_zoom,
    ).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)   # base maps only
    _HeatJS().add_to(m)   # loads leaflet.heat after Leaflet itself

    # ---- the overlays are built in the browser from `data`, so any time
    # filter costs nothing extra in file size ---------------------------------
    cfg = {
        "lat0": lat0, "lon0": lon0, "cell": cell, "minCount": min_count,
        "blocks": blocks, "phones": phones, "showPoints": bool(show_points),
        "noGps": len(rows) - len(pts), "darkMin": DARK_AFTER_SUNSET_MIN,
    }
    panel = """
    <style>.leaflet-heatmap-layer { pointer-events: none; }</style>
    <div id="cov-panel" style="position: fixed; top: 90px; left: 12px; z-index: 9999;
         background: white; padding: 8px 12px; border-radius: 8px; max-height: 70vh;
         overflow-y: auto; box-shadow: 0 1px 6px rgba(0,0,0,.3);
         font: 13px sans-serif; line-height: 1.6">
      <b>Time filter</b>
      <label style="display:block"><input type="radio" name="tmode" value="all" checked> All hours</label>
      <label style="display:block"><input type="radio" name="tmode" value="light"> Daylight / dark</label>
      <label style="display:block"><input type="radio" name="tmode" value="blocks"> 2-hour blocks</label>
      <div id="cov-opts" style="margin:2px 0 0 18px"></div>
      <hr style="margin:6px 0;border:0;border-top:1px solid #ddd">
      <b>Layers</b>
      <label style="display:block"><input type="checkbox" class="ltype" value="heat" checked> Heatmap</label>
      <label style="display:block"><input type="checkbox" class="ltype" value="grid"> Grid CELLm (count)</label>
      <label style="display:block"><input type="checkbox" class="ltype" value="sparse"> Sparse cells (&lt; MINC)</label>
      POINTS
    </div>
    <div style="position: fixed; bottom: 20px; left: 20px; z-index: 9999;
         background: white; padding: 10px 12px; border-radius: 8px;
         box-shadow: 0 1px 6px rgba(0,0,0,.3); font: 13px sans-serif; line-height:1.5">
      <b>Dataset coverage</b> &ndash; <span id="cov-slot"></span><br>
      Images with GPS: <span id="cov-n"></span> <span id="cov-of"></span><br>
      Without GPS (all hours): NOGPS<br>
      Cells (CELLm): <span id="cov-cells"></span> &nbsp;|&nbsp;
        sparse (&lt;MINC): <span id="cov-sparse"></span><br>
      Phones: <span id="cov-phones"></span><br>
      <span style="color:#666">Dark = from DARKMIN min after sunset<br>to DARKMIN min before sunrise (per date)</span><br>
      Grid: <span style="color:#dc3c32">&#9632;</span> few &rarr;
      <span style="color:#dcc832">&#9632;</span> &rarr;
      <span style="color:#32c832">&#9632;</span> many<br>
      Heatmap: <span style="color:#2c7bb6">&#9632;</span> sparse &rarr;
      <span style="color:#d7191c">&#9632;</span> dense
    </div>"""
    points_box = ('<label style="display:block"><input type="checkbox" class="ltype" '
                  'value="points"> Points (by phone)</label>') if show_points else ""
    panel = (panel.replace("CELL", f"{cell:g}").replace("MINC", str(min_count))
             .replace("NOGPS", str(cfg["noGps"])).replace("DARKMIN", str(DARK_AFTER_SUNSET_MIN))
             .replace("POINTS", points_box))

    js = """
    <script>
    window.addEventListener("load", function () {
      var map = MAPVAR, D = DATA, C = CFG;
      var R = 6378137, k = Math.cos(C.lat0 * Math.PI / 180);
      function toLatLon(x, y) {
        return [C.lat0 + (y / R) * 180 / Math.PI,
                C.lon0 + (x / (R * k)) * 180 / Math.PI];
      }
      function pad(h) { return (h < 10 ? "0" : "") + h + ":00"; }
      // filter options for each mode: [key, label, test(row)]
      var OPTS = {
        all: [["all", "All hours", function () { return true; }]],
        light: [["day", "Daylight", function (r) { return r[5] === 1; }],
                ["dark", "Dark", function (r) { return r[5] === 0; }]],
        blocks: C.blocks.map(function (b) {
          return [b[0] + "", pad(b[0]) + "-" + pad(b[1]),
                  function (r) { return r[4] !== null && r[4] >= b[0] && r[4] < b[1]; }];
        })
      };
      var PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b",
                 "#e377c2", "#17becf", "#bcbd22"];
      var HEAT_GRAD = {0.2: "#2c7bb6", 0.45: "#abd9e9", 0.65: "#ffffbf",
                       0.85: "#fdae61", 1.0: "#d7191c"};
      var layers = {heat: null, grid: L.layerGroup(), sparse: L.layerGroup(),
                    points: L.layerGroup()};
      function color(c, vmax) {           // red (few) -> yellow -> green (many)
        var t = vmax ? Math.min(c / vmax, 1) : 0, r, g;
        if (t < 0.5) { r = 220; g = Math.round(60 + 340 * t); }
        else { r = Math.round(220 - 360 * (t - 0.5)); g = 200; }
        return "rgb(" + r + "," + g + ",80)";
      }
      function esc(s) { return String(s).replace(/[&<>"']/g, function (c) {
        return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]; }); }
      function mode() { return document.querySelector('input[name="tmode"]:checked').value; }

      function drawOptions() {
        var m = mode(), box = document.getElementById("cov-opts");
        box.innerHTML = "";
        if (m === "all") { box.style.display = "none"; return; }
        box.style.display = "block";
        OPTS[m].forEach(function (o, i) {
          var n = D.filter(o[2]).length;
          var lab = document.createElement("label");
          lab.style.display = "block";
          lab.innerHTML = '<input type="radio" name="topt" value="' + o[0] + '"' +
                          (i === 0 ? " checked" : "") + "> " + o[1] + " (" + n + ")";
          box.appendChild(lab);
        });
        box.querySelectorAll("input").forEach(function (el) {
          el.addEventListener("change", render); });
      }

      function render() {
        var m = mode(), opts = OPTS[m], sel = opts[0];
        if (m !== "all") {
          var v = document.querySelector('input[name="topt"]:checked').value;
          sel = opts.filter(function (o) { return o[0] === v; })[0];
        }
        var rows = D.filter(sel[2]);
        var on = {};
        document.querySelectorAll(".ltype").forEach(function (c) { on[c.value] = c.checked; });

        // cells
        var cells = {}, vmax = 1;
        rows.forEach(function (r) {
          var key = Math.floor(r[2] / C.cell) + "," + Math.floor(r[3] / C.cell);
          (cells[key] = cells[key] || []).push(r);
        });
        Object.keys(cells).forEach(function (key) { vmax = Math.max(vmax, cells[key].length); });

        // heatmap
        if (layers.heat) map.removeLayer(layers.heat);
        layers.heat = L.heatLayer(rows.map(function (r) { return [r[0], r[1]]; }), {
          radius: 20, blur: 18, minOpacity: 0.25, maxZoom: 18,
          max: Math.max(3, 0.8 * vmax), gradient: HEAT_GRAD});
        if (on.heat && rows.length) map.addLayer(layers.heat);

        // grid + sparse
        layers.grid.clearLayers(); layers.sparse.clearLayers();
        var nSparse = 0;
        Object.keys(cells).forEach(function (key) {
          var ij = key.split(",").map(Number), items = cells[key], n = items.length;
          var b = [toLatLon(ij[0] * C.cell, ij[1] * C.cell),
                   toLatLon((ij[0] + 1) * C.cell, (ij[1] + 1) * C.cell)];
          // tooltip: split of this cell by the current mode's options, and phones
          var tip = "<b>" + n + " images</b> (" + esc(sel[1]) + ")";
          if (m !== "all") {
            var all = D.filter(function (r) {
              return Math.floor(r[2] / C.cell) === ij[0] && Math.floor(r[3] / C.cell) === ij[1]; });
            tip += "<br>" + opts.map(function (o) {
              return esc(o[1]) + ": " + all.filter(o[2]).length; }).join("<br>");
          }
          var ph = {};
          items.forEach(function (r) { ph[r[6]] = (ph[r[6]] || 0) + 1; });
          tip += "<br>" + Object.keys(ph).map(function (p) {
            return esc(C.phones[p]) + ": " + ph[p]; }).join("<br>");
          L.rectangle(b, {stroke: false, fillColor: color(n, vmax), fillOpacity: 0.55})
            .bindTooltip(tip).addTo(layers.grid);
          if (n < C.minCount) {
            nSparse++;
            L.rectangle(b, {color: "#d62728", weight: 2, fill: false})
              .bindTooltip("only " + n + " images (" + esc(sel[1]) + ")").addTo(layers.sparse);
          }
        });

        // points
        layers.points.clearLayers();
        if (C.showPoints) rows.forEach(function (r) {
          L.circleMarker([r[0], r[1]], {radius: 3, color: PAL[r[6] % PAL.length],
            fillOpacity: 0.9, weight: 0, fill: true})
            .bindTooltip(esc(r[7]) + "<br>" + esc(C.phones[r[6]]) + "<br>" + esc(r[8]) +
                         (r[9] ? "<br>sunset " + esc(r[9]) : ""))
            .addTo(layers.points);
        });
        ["grid", "sparse", "points"].forEach(function (t) {
          if (on[t] && !map.hasLayer(layers[t])) map.addLayer(layers[t]);
          if (!on[t] && map.hasLayer(layers[t])) map.removeLayer(layers[t]);
        });

        // legend
        var usedPh = {};
        rows.forEach(function (r) { usedPh[r[6]] = 1; });
        document.getElementById("cov-slot").textContent = sel[1];
        document.getElementById("cov-n").textContent = rows.length;
        document.getElementById("cov-of").textContent = m === "all" ? "" : "of " + D.length;
        document.getElementById("cov-cells").textContent = Object.keys(cells).length;
        document.getElementById("cov-sparse").textContent = nSparse;
        document.getElementById("cov-phones").textContent = Object.keys(usedPh).length;
      }

      document.querySelectorAll('input[name="tmode"]').forEach(function (el) {
        el.addEventListener("change", function () { drawOptions(); render(); }); });
      document.querySelectorAll(".ltype").forEach(function (el) {
        el.addEventListener("change", render); });
      L.DomEvent.disableClickPropagation(document.getElementById("cov-panel"));
      L.DomEvent.disableScrollPropagation(document.getElementById("cov-panel"));
      drawOptions(); render();
    });
    </script>"""
    js = (js.replace("MAPVAR", m.get_name())
            .replace("DATA", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
            .replace("CFG", json.dumps(cfg, ensure_ascii=False)))
    m.get_root().html.add_child(folium.Element(panel + js))
    m.save(out_html)

    # ---- console summary -----------------------------------------------------
    def summary(label, sub):
        cells = Counter((math.floor(r["x_m"] / cell), math.floor(r["y_m"] / cell)) for r in sub)
        sp = sum(1 for c in cells.values() if c < min_count)
        print(f"  {label:>13}: {len(sub):5d} images | cells {len(cells)} | sparse (<{min_count}) {sp}")

    print(f"\nWith GPS: {len(pts)} | without GPS: {cfg['noGps']}")
    summary("All hours", pts)
    summary("Daylight", [r for r in pts if r["light"] == "day"])
    summary("Dark", [r for r in pts if r["light"] == "dark"])
    for a, b in blocks:
        summary(f"{a:02d}:00-{b:02d}:00",
                [r for r in pts if r["datetime"] and a <= datetime.fromisoformat(r["datetime"]).hour < b])
    no_time = sum(1 for r in pts if not r["datetime"])
    if no_time:
        print(f"  no time in EXIF: {no_time} (shown only under All hours)")
    print(f"Map saved to {out_html}")


def write_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the photos (searched recursively)")
    ap.add_argument("--cell", type=float, default=10.0, help="grid cell size in meters (default 10)")
    ap.add_argument("--min-count", type=int, default=5, help="cells below this are marked sparse")
    ap.add_argument("--out", default="coverage_map.html")
    ap.add_argument("--csv", default="photos_index.csv", help="index/cache CSV")
    ap.add_argument("--no-points", action="store_true", help="skip individual point layer")
    ap.add_argument("--sat-zoom", type=int, default=18,
                    help="deepest zoom with real satellite images (default 18, checked on BGU campus). If you see "
                         "'Map data not yet available' when zoomed in, lower it; if the "
                         "image looks blurry, try 18 or 19")
    ap.add_argument("--map-zoom", type=int, default=18,
                    help="same, for the street map layer (default 18)")
    a = ap.parse_args()
    print(f"coverage_heatmap.py version {VERSION}")

    rows = scan(a.folder, a.csv)
    build_map(rows, a.cell, a.min_count, a.out, not a.no_points, a.sat_zoom, a.map_zoom)
    write_csv(rows, a.csv)
    print(f"Index saved to {a.csv}")


if __name__ == "__main__":
    main()
