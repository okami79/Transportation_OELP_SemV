"""
01_rasterize_osm.py - build ONE consistent, aligned dataset per city and year.

For every city:
  1. The LATEST image year is the reference. Its image is reprojected to the
     city's UTM zone at exactly 30 m; that grid is saved (derived/<city>/grid.json)
     and EVERY other year of the city is warped onto the same grid, so pixel (r, c)
     is the same piece of ground in 2014, 2018, 2022 and 2025.
  2. Pixels outside data/osm/<city>/boundary.geojson are marked invalid
     (city OSM extracts stop at the boundary, so outside it "no road" is not known).
  3. Each image is stretched ONCE to uint8 (2-98 percentile per band).
  4. Each year that has OSM (data/osm/<city>/<year>/) gets a label on the same grid:
        1   = target road (motorway ... tertiary), buffered ROAD_BUFFER_M
        2   = other road (residential, service, ...) -> ignored by loss and metrics
        0   = background
        255 = invalid (outside boundary / image)

Outputs: derived/<city>/grid.json, derived/<city>/<year>/{image,valid,label}.tif + meta.json,
         qc/01_<city>_<year>_labels.png

Usage:
    python scripts/01_rasterize_osm.py                    # all cities, all years
    python scripts/01_rasterize_osm.py bengaluru          # one city
    python scripts/01_rasterize_osm.py bengaluru --year 2014
"""
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows: load Python's own XML (expat) DLL BEFORE rasterio/GDAL loads its copy,
# otherwise matplotlib fails with "DLL load failed while importing pyexpat".
import xml.parsers.expat  # noqa: F401

import geopandas as gpd
import numpy as np
import osmium
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from shapely import wkb as shapely_wkb
from shapely.geometry import box
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from common import (derived_paths, find_boundary, find_label_source, grid_path, image_years,
                    label_rgb, list_cities, read_bands_float, read_json, ref_year, stretch_to_uint8,
                    utm_crs_for, write_json, write_tif)


# ----------------------------------------------------------------------------
# Image: reproject to the city's 30 m UTM grid
# ----------------------------------------------------------------------------

def make_grid(ref_image: Path) -> dict:
    with rasterio.open(ref_image) as src:
        crs = utm_crs_for(src)
        transform, w, h = calculate_default_transform(src.crs, crs, src.width, src.height, *src.bounds,
                                                      resolution=C.TARGET_RES_M)
    return dict(crs=crs.to_string(), transform=list(transform)[:6], width=w, height=h)


def warp_image(src_path: Path, grid: dict):
    """float32 (3,H,W) on the grid + valid mask."""
    crs, transform = grid["crs"], Affine(*grid["transform"])
    H, W = grid["height"], grid["width"]
    out = np.full((3, H, W), np.nan, np.float32)
    with rasterio.open(src_path) as src:
        arr, valid = read_bands_float(src)
        arr[:, ~valid] = np.nan
        for b in range(3):
            reproject(arr[b], out[b], src_transform=src.transform, src_crs=src.crs, src_nodata=np.nan,
                      dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
    valid = np.all(np.isfinite(out), axis=0)
    out[:, ~valid] = 0
    return out, valid


def boundary_mask(city: str, grid: dict) -> np.ndarray | None:
    p = find_boundary(city)
    if p is None or not C.USE_BOUNDARY:
        return None
    gdf = gpd.read_file(p)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    geoms = [g for g in gdf.to_crs(grid["crs"]).geometry if g is not None and not g.is_empty]
    if not geoms:
        return None
    return rasterize(((g, 1) for g in geoms), out_shape=(grid["height"], grid["width"]),
                     transform=Affine(*grid["transform"]), fill=0, dtype="uint8").astype(bool)


# ----------------------------------------------------------------------------
# Roads
# ----------------------------------------------------------------------------

class RoadHandler(osmium.SimpleHandler):
    def __init__(self, bbox_wgs84):
        super().__init__()
        self.bbox = bbox_wgs84
        self.wkb = osmium.geom.WKBFactory()
        self.geoms, self.kinds = [], []

    def way(self, w):
        hw = w.tags.get("highway")
        if hw not in C.TARGET_HIGHWAYS and hw not in C.IGNORE_HIGHWAYS:
            return
        if w.tags.get("area") == "yes":
            return
        try:
            g = shapely_wkb.loads(self.wkb.create_linestring(w), hex=True)
        except Exception:
            return          # missing node locations at the extract edge, degenerate ways
        if g.is_empty or not g.intersects(self.bbox):
            return
        self.geoms.append(g)
        self.kinds.append(hw)


def roads_from_pbf(pbf: Path, bbox_wgs84) -> gpd.GeoDataFrame:
    t0 = time.time()
    print(f"    reading {pbf.name} ({pbf.stat().st_size / 1e6:.0f} MB; large files take minutes) ...")
    h = RoadHandler(bbox_wgs84)
    h.apply_file(str(pbf), locations=True)
    print(f"    {len(h.geoms)} road ways inside the image ({time.time() - t0:.0f} s)")
    return gpd.GeoDataFrame({"cls": [1 if k in C.TARGET_HIGHWAYS else 2 for k in h.kinds], "highway": h.kinds},
                            geometry=h.geoms, crs="EPSG:4326")


def roads_from_geojson(src: dict) -> gpd.GeoDataFrame:
    """major_roads.geojson -> target; city_roads.geojson -> classified by its 'highway' column if present,
    otherwise everything in it that is not in major_roads is treated as ignored."""
    parts = []
    allp, major = src.get("all_path"), src.get("path")

    def read(path):
        g = gpd.read_file(path)
        g = g.set_crs("EPSG:4326") if g.crs is None else g.to_crs("EPSG:4326")
        return g[g.geometry.notna()]

    if allp is not None:
        g = read(allp)
        if "highway" in g.columns:
            g = g[g["highway"].isin(C.TARGET_HIGHWAYS | C.IGNORE_HIGHWAYS)].copy()
            g["cls"] = np.where(g["highway"].isin(C.TARGET_HIGHWAYS), 1, 2)
            parts.append(g[["cls", "geometry"]])
            major = None                     # already classified
        else:
            g["cls"] = 2
            parts.append(g[["cls", "geometry"]])
    if major is not None:
        g = read(major)
        g["cls"] = 1
        parts.append(g[["cls", "geometry"]])
    out = gpd.GeoDataFrame(pd_concat(parts), crs="EPSG:4326")
    print(f"    {int((out.cls == 1).sum())} target + {int((out.cls == 2).sum())} other road features from GeoJSON")
    return out


def pd_concat(parts):
    import pandas as pd
    return pd.concat(parts, ignore_index=True)


def burn_labels(roads: gpd.GeoDataFrame, grid: dict, valid: np.ndarray) -> np.ndarray:
    shape, transform = (grid["height"], grid["width"]), Affine(*grid["transform"])
    label = np.zeros(shape, np.uint8)
    if len(roads):
        roads = roads.to_crs(grid["crs"])
        if C.LABEL_MODE == "all":
            roads = roads.assign(cls=1)
        for value in (2, 1):                         # target burned last -> wins overlaps
            buf = C.ROAD_BUFFER_M if value == 1 else C.IGNORE_BUFFER_M
            sel = roads[roads.cls == value].geometry
            sel = sel.buffer(buf) if buf > 0 else sel        # 0 -> burn the centre-line itself (~1 px)
            geoms = [g for g in sel if g is not None and not g.is_empty]
            if geoms:
                burned = rasterize(((g, value) for g in geoms), out_shape=shape, transform=transform,
                                   fill=0, dtype="uint8")
                label = np.where(burned > 0, burned, label)
    label[~valid] = 255
    return label


def labels_from_mask(path: Path, grid: dict, valid: np.ndarray) -> np.ndarray:
    out = np.zeros((grid["height"], grid["width"]), np.uint8)
    with rasterio.open(path) as m:
        reproject(m.read(1), out, src_transform=m.transform, src_crs=m.crs,
                  dst_transform=Affine(*grid["transform"]), dst_crs=grid["crs"], resampling=Resampling.nearest)
    label = (out > 0).astype(np.uint8)
    label[~valid] = 255
    return label


def make_label(city, year, grid, valid):
    src = find_label_source(city, year)
    if src is None:
        print("    no OSM / mask for this year -> image only (predicted later, not scored)")
        return None, None
    if src["kind"] == "pbf":
        w, s, e, n = transform_bounds(grid["crs"], "EPSG:4326",
                                      *array_bounds(grid["height"], grid["width"], Affine(*grid["transform"])))
        roads = roads_from_pbf(src["path"], box(w - 0.01, s - 0.01, e + 0.01, n + 0.01))
        label = burn_labels(roads, grid, valid)
    elif src["kind"] == "geojson":
        label = burn_labels(roads_from_geojson(src), grid, valid)
    else:
        print(f"    WARNING: using provided mask {src['path'].name} (no ignore class)")
        label = labels_from_mask(src["path"], grid, valid)
    desc = f"{src['kind']}:{Path(src['path'] or src['all_path']).name}" + (f" (OSM {src['osm_year']})" if src.get("osm_year") else "")
    return label, desc


# ----------------------------------------------------------------------------
# QC figure
# ----------------------------------------------------------------------------

def qc_figure(title, image, label, out_png):
    H, W = image.shape[1:]
    rgb = image.transpose(1, 2, 0)
    if label is None:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(rgb); ax.set_title(f"{title} (no labels)"); ax.axis("off")
        fig.tight_layout(); fig.savefig(out_png, dpi=100); plt.close(fig)
        return
    best, rc = -1, (0, 0)
    for r in range(0, max(H - 256, 0) + 1, 64):
        for c in range(0, max(W - 256, 0) + 1, 64):
            s = int((label[r:r + 256, c:c + 256] == 1).sum())
            if s > best:
                best, rc = s, (r, c)
    r, c = rc
    rows = [(image, label, "full"), (image[:, r:r + 256, c:c + 256], label[r:r + 256, c:c + 256],
                                     f"zoom rows {r}-{r + 256}, cols {c}-{c + 256}")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    for i, (img, lab, tag) in enumerate(rows):
        x = img.transpose(1, 2, 0)
        ov = x.astype(np.float32) / 255
        ov[lab == 1] = (1, 0.25, 0)
        ov[lab == 2] = ov[lab == 2] * 0.5 + np.array([0, 0.5, 1]) * 0.5
        ax[i, 0].imshow(x); ax[i, 0].set_title(f"{title} image ({tag})")
        ax[i, 1].imshow(label_rgb(lab)); ax[i, 1].set_title("label: white=road, grey=ignored, navy=outside")
        ax[i, 2].imshow(ov); ax[i, 2].set_title("orange=road, blue=ignored")
        for a in ax[i]:
            a.axis("off")
    fig.tight_layout(); fig.savefig(out_png, dpi=100); plt.close(fig)


# ----------------------------------------------------------------------------

def prepare_city(city: str, only_year: int | None):
    years = image_years(city)
    ry = ref_year(city)
    gp = grid_path(city)
    if gp.exists() and read_json(gp)["ref_year"] == ry:
        grid = read_json(gp)
    else:
        grid = dict(make_grid(years[ry]), ref_year=ry, city=city)
        write_json(gp, grid)
    inside = boundary_mask(city, grid)
    print(f"[{city}] grid from {years[ry].name}: {grid['crs']} {grid['width']} x {grid['height']} px at 30 m"
          f" | boundary {'used' if inside is not None else 'NOT used'}")
    for year, path in years.items():
        if only_year and year != only_year:
            continue
        print(f"  [{year}] {path.name}{'  (reference)' if year == ry else ''}")
        img_f, valid = warp_image(path, grid)
        if inside is not None:
            valid &= inside
        image, lims = stretch_to_uint8(img_f, valid)
        label, desc = make_label(city, year, grid, valid)
        P = derived_paths(city, year)
        crs, transform = grid["crs"], Affine(*grid["transform"])
        write_tif(P["image"], image, crs, transform)
        write_tif(P["valid"], valid.astype(np.uint8), crs, transform)
        if label is not None:
            write_tif(P["label"], label, crs, transform, nodata=255)
        elif P["label"].exists():
            P["label"].unlink()
        nv = max(int(valid.sum()), 1)
        meta = dict(city=city, year=year, is_reference=year == ry, source_image=str(path), label_source=desc,
                    label_mode=C.LABEL_MODE, buffer_m=C.ROAD_BUFFER_M, stretch_limits=lims,
                    valid_pct=100 * valid.mean())
        if label is not None:
            meta.update(road_pct=100 * float((label == 1).sum()) / nv,
                        ignored_pct=100 * float((label == 2).sum()) / nv)
            print(f"    valid {meta['valid_pct']:.1f}% | road {meta['road_pct']:.2f}% | ignored {meta['ignored_pct']:.2f}% of valid")
        else:
            print(f"    valid {meta['valid_pct']:.1f}%")
        write_json(P["meta"], meta)
        C.QC_DIR.mkdir(parents=True, exist_ok=True)
        qc_figure(f"{city} {year}", image, label, C.QC_DIR / f"01_{city}_{year}_labels.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("city", nargs="?", default=None)
    ap.add_argument("--year", type=int, default=None)
    args = ap.parse_args()
    cities = [args.city] if args.city else list_cities()
    if not cities:
        raise SystemExit("No cities with dated images in data/imagery")
    for city in cities:
        prepare_city(city, args.year)
    print("\nDone. Open qc/01_*_labels.png and check that orange sits on the visible roads.")


if __name__ == "__main__":
    main()
