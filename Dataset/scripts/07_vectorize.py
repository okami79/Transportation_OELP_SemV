"""
07_vectorize.py - turn a heatmap into road centre-lines (GeoJSON) and road length.

Steps:
  1. threshold the heatmap (threshold chosen on val in 04)
  2. morphological closing (bridges 1-pixel gaps)
  3. skeletonize -> 1-pixel-wide centre-lines
  4. trace the skeleton as a graph: junctions/ends are nodes, the pixel chains
     between them become LineStrings (so each line follows the road in order)
  5. drop segments shorter than MIN_SEGMENT_PX, simplify, convert to lon/lat

The same tracing is applied to each year's OSM label (when it exists), so
"predicted km" and "OSM km" are measured the same way and can be compared.

Outputs: predictions/<city>/<year>/roads.geojson, predictions/road_length_summary.csv

Usage:  python scripts/07_vectorize.py            (all cities, all years)
        python scripts/07_vectorize.py bengaluru
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows: load Python's own XML (expat) DLL BEFORE rasterio/GDAL loads its copy,
# otherwise matplotlib fails with "DLL load failed while importing pyexpat".
import xml.parsers.expat  # noqa: F401

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import xy
from scipy.ndimage import binary_closing, convolve
from scipy.ndimage import label as cc_label
from shapely.geometry import LineString
from skimage.morphology import skeletonize

import config as C
from common import derived_paths, list_prepared_cities, prepared_years, read_json

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def trace_skeleton(skel: np.ndarray) -> list[list[tuple[int, int]]]:
    """Return pixel paths between junction/end pixels (and closed loops)."""
    H, W = skel.shape
    deg = convolve(skel.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    deg = np.where(skel, deg, 0)

    def nbrs(r, c):
        for dr, dc in OFFSETS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and skel[rr, cc]:
                yield rr, cc

    is_node = skel & (deg != 2)
    seen = set()
    paths = []

    def walk(start, first):
        path, prev, cur = [start, first], start, first
        seen.add(frozenset((start, first)))
        while not is_node[cur] and cur != start:
            nxt = [n for n in nbrs(*cur) if n != prev and frozenset((cur, n)) not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(frozenset((prev, cur)))
            path.append(cur)
        return path

    for r, c in zip(*np.nonzero(is_node)):
        for n in nbrs(r, c):
            if frozenset(((r, c), n)) not in seen:
                paths.append(walk((r, c), n))
    # closed loops have no node: start anywhere on them
    for r, c in zip(*np.nonzero(skel & ~is_node)):
        for n in nbrs(r, c):
            if frozenset(((r, c), n)) not in seen:
                paths.append(walk((r, c), n))
    return paths


def mask_to_lines(mask: np.ndarray, transform, res_m: float):
    mask = binary_closing(mask, np.ones((3, 3), bool))
    lab, n = cc_label(mask, np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())
    mask = mask & (sizes[lab] >= C.MIN_SEGMENT_PX)        # drop specks smaller than a few pixels
    skel = skeletonize(mask)
    lines = []
    for p in trace_skeleton(skel):
        if len(p) < C.MIN_SEGMENT_PX:
            continue
        rows, cols = zip(*p)
        xs, ys = xy(transform, rows, cols)
        line = LineString(zip(xs, ys)).simplify(res_m * 0.5)
        if line.length > 0:
            lines.append(line)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("city", nargs="?", default=None)
    args = ap.parse_args()
    thr = float(read_json(C.MODELS_DIR / "train_summary.json")["best_threshold"])
    rows = []
    for city in ([args.city] if args.city else list_prepared_cities()):
        for year in prepared_years(city):
            tif = C.PRED_DIR / city / str(year) / "heatmap.tif"
            if not tif.exists():
                print(f"{city} {year}: no heatmap (run 05_eval.py first)")
                continue
            with rasterio.open(tif) as src:
                prob, transform, crs = src.read(1), src.transform, src.crs
            row = dict(city=city, year=year)
            lines = mask_to_lines(prob >= thr, transform, C.TARGET_RES_M)
            gdf = gpd.GeoDataFrame({"length_m": [round(l.length, 1) for l in lines]}, geometry=lines, crs=crs)
            out = C.PRED_DIR / city / str(year) / "roads.geojson"
            gdf.to_crs("EPSG:4326").to_file(out, driver="GeoJSON")
            row["pred_km"] = round(gdf.length_m.sum() / 1000, 1)
            row["pred_segments"] = len(gdf)
            lab_p = derived_paths(city, year)["label"]
            if lab_p.exists():
                with rasterio.open(lab_p) as src:
                    label = src.read(1)
                row["osm_km"] = round(sum(l.length for l in mask_to_lines(label == 1, transform, C.TARGET_RES_M)) / 1000, 1)
            rows.append(row)
            osm_txt = f" | OSM same year {row['osm_km']:.1f} km" if "osm_km" in row else ""
            print(f"{city:<14} {year}  {len(gdf):5d} segments, {row['pred_km']:8.1f} km{osm_txt} -> {out}")
    df = pd.DataFrame(rows)
    df.to_csv(C.PRED_DIR / "road_length_summary.csv", index=False)
    print(f"\nwrote {C.PRED_DIR / 'road_length_summary.csv'}")
    try:                                   # keep this run for the website (Dataset/run_history/)
        import run_history
        run_history.sync()
    except Exception as ex:
        print(f"(run history not updated: {ex!r})")


if __name__ == "__main__":
    main()
