"""
00_inspect.py - read-only check of every city and every year you have.

For each image in data/imagery/<city>/ it reports: the year read from the file
name, CRS, size, pixel size in metres, data type, value range, % valid pixels,
which OSM snapshot will label it, and whether a city boundary was found.
Nothing is modified. Output:
    qc/00_inventory.csv
    qc/00_<city>_<year>_preview.png
"""
from pathlib import Path
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows: load Python's own XML (expat) DLL BEFORE rasterio/GDAL loads its copy,
# otherwise matplotlib fails with "DLL load failed while importing pyexpat".
import xml.parsers.expat  # noqa: F401

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rasterio.warp import transform_bounds

import config as C
from common import (find_boundary, find_label_source, image_years, list_cities, read_bands_float,
                    ref_year, stretch_to_uint8, undated_images)


def pixel_size_m(src) -> tuple[float, float]:
    rx, ry = src.res
    if src.crs and src.crs.is_geographic:
        w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        lat = math.radians((s + n) / 2)
        return rx * 111320 * math.cos(lat), ry * 110574
    return rx, ry


def main():
    cities = list_cities()
    if not cities:
        raise SystemExit(f"No dated images found. Expected {C.IMAGERY_DIR}\\<city>\\landsat_rgb_<YYYY>.tif")
    if C.OSM_DIR.exists():
        no_img = [p.name for p in C.OSM_DIR.iterdir() if p.is_dir() and p.name not in cities]
        if no_img:
            print(f"NOTE: OSM folders without imagery (skipped until an image is added): {no_img}")
    print(f"Cities with imagery: {cities}\n")
    C.QC_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for city in cities:
        ry = ref_year(city)
        boundary = find_boundary(city)
        print("=" * 72)
        print(f"{city}   (reference / training year = {ry})")
        print(f"  boundary: {boundary if boundary else 'NOT FOUND (whole image footprint is used)'}")
        for p in undated_images(city):
            print(f"  IGNORED (no 4-digit year in the name): {p.name}")
        for year, path in image_years(city).items():
            src_info = find_label_source(city, year)
            with rasterio.open(path) as src:
                nbands = src.count
                arr, valid = read_bands_float(src)
                px, py = pixel_size_m(src)
                vals = arr[:, valid]
                p2, p98 = (np.percentile(vals, [2, 98]) if vals.size else (np.nan, np.nan))
                crs, w, h, dtype = str(src.crs), src.width, src.height, src.dtypes[0]
            if src_info is None:
                lab = "NONE (predict only, no score)"
            else:
                lab = f"{src_info['kind']}: {Path(src_info['path'] or src_info.get('all_path')).name}"
                if src_info.get("osm_year"):
                    lab += f" (OSM {src_info['osm_year']})"
            problems = []
            if nbands < 3:
                problems.append("fewer than 3 bands")
            if not (20 <= px <= 40):
                problems.append(f"pixel size {px:.1f} m is not ~30 m")
            if valid.mean() < 0.2:
                problems.append("less than 20% valid pixels")
            if year == ry and src_info is None:
                problems.append("reference year has no labels -> city cannot be trained or scored")
            status = "READY" if not problems else "PROBLEM: " + "; ".join(problems)
            print(f"  [{year}] {path.name}")
            print(f"      {crs} | {w} x {h} px | {nbands} bands {dtype} | pixel ~{px:.1f} x {py:.1f} m")
            print(f"      values 2-98%: {p2:.4g} .. {p98:.4g} | valid {100 * valid.mean():.1f}%")
            print(f"      labels: {lab}")
            print(f"      STATUS: {status}")
            rows.append(dict(city=city, year=year, role="reference" if year == ry else "past",
                             file=path.name, crs=crs, width=w, height=h, bands=nbands, dtype=dtype,
                             pixel_m=round(px, 2), value_p2=float(p2), value_p98=float(p98),
                             valid_pct=round(100 * valid.mean(), 1), labels=lab,
                             boundary=str(boundary) if boundary else "", status=status))

            vis, _ = stretch_to_uint8(arr, valid)
            fig, ax = plt.subplots(figsize=(7, 7))
            ax.imshow(vis.transpose(1, 2, 0)); ax.set_title(f"{city} {year} (2-98% stretch)"); ax.axis("off")
            fig.tight_layout()
            fig.savefig(C.QC_DIR / f"00_{city}_{year}_preview.png", dpi=100)
            plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(C.QC_DIR / "00_inventory.csv", index=False)
    print("\n" + "=" * 72)
    print(df[["city", "year", "role", "pixel_m", "valid_pct", "labels", "status"]].to_string(index=False))
    print(f"\nwrote {C.QC_DIR / '00_inventory.csv'} and qc/00_*_preview.png")
    missing = [c for c in C.TEST_CITIES if c not in cities]
    if missing:
        print(f"\nWARNING: TEST_CITIES in config.py has {missing}, not a folder in data/imagery (case matters).")


if __name__ == "__main__":
    main()
