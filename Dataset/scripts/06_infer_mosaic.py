"""
06_infer_mosaic.py - road growth over time for every city with more than one image year.

All years of a city sit on the identical 30 m grid (step 01), so pixel (r, c) is the
same ground in every year and the heatmaps can be compared directly. The model is
NOT retrained on old images; heatmaps come from 05 (missing ones are predicted here).

Change is measured on CENTRE-LINES with a tolerance of CHANGE_TOL_PX pixels, not by
comparing pixels one-to-one: a road predicted one pixel to the side in another year is
the same road, not "lost + new". Pixel-by-pixel numbers are kept (px_*) for comparison.

For each city:
  * road pixel = heatmap >= threshold (threshold chosen on val in 04)
  * centreline_km     : length of the thinned prediction per year
  * tol_new_km / tol_lost_km : centre-line km with no road within tolerance in the previous year / this year
  * churn_pct         : (new + lost) / (sum of both years' km). High = year-to-year noise.
  * first_year.tif    : for each current centre-line pixel, the earliest year from which it is
                        detected (within tolerance) in EVERY later year. 0 = not road now.
  * road_age_summary.csv : current centre-line km by that first year, plus a "flicker" line =
                        km seen in the first year but missed in some year between (noise).
  * change_<past>_<ref>.tif : 1 road both years, 2 new, 3 lost, 255 outside (tolerance applied)
  * qc/06_<city>_timeline.png

Usage:  python scripts/06_infer_mosaic.py            (all cities)
        python scripts/06_infer_mosaic.py bengaluru
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows: load Python's own XML (expat) DLL BEFORE rasterio/GDAL loads its copy,
# otherwise matplotlib fails with "DLL load failed while importing pyexpat".
import xml.parsers.expat  # noqa: F401

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import binary_closing, binary_dilation, convolve
from skimage.morphology import skeletonize

import config as C
from common import (derived_paths, get_device, list_prepared_cities, load_trained_model, predict_raster,
                    prepared_years, read_tif, write_tif)

PIXEL_KM2 = (C.TARGET_RES_M / 1000) ** 2
K_ORTH = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.uint8)
K_DIAG = np.array([[1, 0, 1], [0, 0, 0], [1, 0, 1]], np.uint8)


def length_km(skel: np.ndarray) -> float:
    """Length of a 1-px skeleton: each pixel adds half of every link to an 8-neighbour
    (30 m straight, 42.4 m diagonal). Small over-count at junctions."""
    s = skel.astype(np.uint8)
    orth = convolve(s, K_ORTH, mode="constant")
    diag = convolve(s, K_DIAG, mode="constant")
    m = s.astype(bool)
    return float((orth[m].sum() * C.TARGET_RES_M + diag[m].sum() * C.TARGET_RES_M * np.sqrt(2)) / 2 / 1000)


def heatmap(city, year, model, device):
    out = C.PRED_DIR / city / str(year) / "heatmap.tif"
    P = derived_paths(city, year)
    valid = read_tif(P["valid"])[0][0].astype(bool)
    if out.exists():
        return read_tif(out)[0][0], valid
    image, crs, transform = read_tif(P["image"])
    print(f"   predicting {city} {year} ...")
    prob = predict_raster(model, image, valid, device)
    write_tif(out, np.where(valid, prob, -1).astype(np.float32), crs, transform, nodata=-1)
    return prob, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("city", nargs="?", default=None)
    args = ap.parse_args()
    device = get_device()
    model, thr = load_trained_model(device)
    cities = [args.city] if args.city else list_prepared_cities()
    stats, age_rows = [], []
    for city in cities:
        years = prepared_years(city)
        if len(years) < 2:
            print(f"[{city}] only {years} -> no time series (add older images to data/imagery/{city}/)")
            continue
        print(f"[{city}] years {years}")
        _, crs, transform = read_tif(derived_paths(city, years[-1])["valid"])
        probs, valids = {}, {}
        for y in years:
            probs[y], valids[y] = heatmap(city, y, model, device)
        allvalid = np.logical_and.reduce([valids[y] for y in years])
        road = {y: (probs[y] >= thr) & allvalid for y in years}
        # centre-lines (same cleaning as 07) and a TOL-pixel neighbourhood per year
        skel = {y: skeletonize(binary_closing(road[y], np.ones((3, 3), bool))) for y in years}
        near = {y: binary_dilation(road[y], np.ones((3, 3), bool), iterations=C.CHANGE_TOL_PX) for y in years}
        tol_m = C.CHANGE_TOL_PX * C.TARGET_RES_M
        ref = years[-1]

        # first year from which a CURRENT centre-line pixel is detected (within tolerance) in every later year
        first = np.zeros(allvalid.shape, np.uint16)
        persist = skel[ref].copy()
        first[persist] = ref
        for y in reversed(years[:-1]):
            persist &= near[y]
            first[persist] = y
        out_dir = C.PRED_DIR / city / "change"
        write_tif(out_dir / "first_year.tif", first, crs, transform, nodata=0)
        # noise indicator: current road pixels seen in the FIRST year but missing in some year between
        flicker = skel[ref] & near[years[0]] & (first > years[0])

        prev = None
        for y in years:
            row = dict(city=city, year=y, road_km2=round(float(road[y].sum() * PIXEL_KM2), 2),
                       centreline_km=round(length_km(skel[y]), 1))
            if prev is not None:
                row["px_new_km2"] = round(float((road[y] & ~road[prev]).sum() * PIXEL_KM2), 2)
                row["px_lost_km2"] = round(float((road[prev] & ~road[y]).sum() * PIXEL_KM2), 2)
                new_km = length_km(skel[y] & ~near[prev])
                lost_km = length_km(skel[prev] & ~near[y])
                row["tol_new_km"] = round(new_km, 1)
                row["tol_lost_km"] = round(lost_km, 1)
                row["churn_pct"] = round(100 * (new_km + lost_km) / max(row["centreline_km"] + stats[-1]["centreline_km"], 1e-6), 1)
            lab_p = derived_paths(city, y)["label"]
            if lab_p.exists():
                lab = read_tif(lab_p)[0][0]
                osm = (lab == 1) & allvalid
                row["osm_road_km2"] = round(float(osm.sum() * PIXEL_KM2), 2)
                row["osm_found_pct"] = round(100 * float((osm & road[y]).sum()) / max(int(osm.sum()), 1), 1)
            if y != ref:
                change = np.zeros(allvalid.shape, np.uint8)
                change[road[y] & road[ref]] = 1
                change[road[ref] & ~near[y]] = 2          # new: nothing within tolerance in year y
                change[road[y] & ~near[ref]] = 3          # lost
                change[~allvalid] = 255
                write_tif(out_dir / f"change_{y}_{ref}.tif", change, crs, transform, nodata=255)
            stats.append(row)
            prev = y
            print("   " + "  ".join(f"{k}={v}" for k, v in row.items() if k != "city"))

        print(f"   current centre-line ({ref}) by first year detected, tolerance {tol_m:.0f} m, persistent in every later year:")
        for i, y in enumerate(years):
            km = length_km(skel[ref] & (first == y))
            label = f"by {y}" if i == 0 else f"{years[i - 1] + 1}-{y}"
            age_rows.append(dict(city=city, first_detected=label, km=round(km, 1)))
            print(f"      {label:<10} {km:8.1f} km")
        fl = length_km(flicker)
        age_rows.append(dict(city=city, first_detected="flicker (noise)", km=round(fl, 1)))
        print(f"      flicker    {fl:8.1f} km   (seen in {years[0]}, missed in a later year: noise, counted as later)")

        # figure: one column per year + the first-year map
        n = len(years)
        fig, ax = plt.subplots(2, n + 1, figsize=(5 * (n + 1), 10))
        for i, y in enumerate(years):
            img = read_tif(derived_paths(city, y)["image"])[0].transpose(1, 2, 0)
            ax[0, i].imshow(img); ax[0, i].set_title(f"{city} {y} image")
            ax[1, i].imshow(np.where(allvalid, probs[y], np.nan), cmap="magma", vmin=0, vmax=1)
            ax[1, i].set_title(f"{y} heatmap  ({stats[-n + i]['centreline_km']} km centre-line)")
        cols = plt.get_cmap("viridis", n)
        fy = np.where(first > 0, first, np.nan).astype(float)
        idx = np.full(first.shape, np.nan)
        for i, y in enumerate(years):          # thickened for display only; newest drawn on top
            idx[binary_dilation(fy == y, iterations=1)] = i
        ax[0, n].imshow(read_tif(derived_paths(city, ref)["image"])[0].transpose(1, 2, 0), alpha=0.35)
        im = ax[0, n].imshow(idx, cmap=ListedColormap([cols(i) for i in range(n)]), vmin=-0.5, vmax=n - 0.5,
                             interpolation="nearest")
        cb = plt.colorbar(im, ax=ax[0, n], fraction=0.046, ticks=range(n))
        cb.ax.set_yticklabels([str(y) if i == 0 else f"{years[i - 1] + 1}-{y}" for i, y in enumerate(years)])
        ax[0, n].set_title("first year detected (current centre-lines)")
        ch = np.full(allvalid.shape + (3,), 1.0)
        ch[allvalid] = 0.08
        both = skel[ref] & near[years[0]]
        ch[binary_dilation(both)] = (0.6, 0.6, 0.6)
        ch[binary_dilation(skel[years[0]] & ~near[ref])] = (1, 0.15, 0.1)
        ch[binary_dilation(skel[ref] & ~near[years[0]])] = (0.1, 0.9, 0.2)
        ax[1, n].imshow(ch)
        ax[1, n].set_title(f"{years[0]} -> {ref} centre-lines, {tol_m:.0f} m tolerance: grey both, green new, red lost")
        for a in ax.flat:
            a.axis("off")
        fig.tight_layout()
        C.QC_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.QC_DIR / f"06_{city}_timeline.png", dpi=110)
        plt.close(fig)
        print(f"   figure -> {C.QC_DIR / f'06_{city}_timeline.png'}")

    if stats:
        pd.DataFrame(stats).to_csv(C.PRED_DIR / "growth_summary.csv", index=False)
        pd.DataFrame(age_rows).to_csv(C.PRED_DIR / "road_age_summary.csv", index=False)
        print(f"\nwrote {C.PRED_DIR / 'growth_summary.csv'} and road_age_summary.csv")
    try:                                   # keep this run for the website (Dataset/run_history/)
        import run_history
        run_history.sync()
    except Exception as ex:
        print(f"(run history not updated: {ex!r})")


if __name__ == "__main__":
    main()
