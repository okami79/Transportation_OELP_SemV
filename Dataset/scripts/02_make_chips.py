"""
02_make_chips.py - cut every prepared city's REFERENCE (latest) year into 128 x 128 chips.
Older years are never used for training: historical OSM is incomplete, so its
"background" would contain real roads.

A U-Net needs fixed-size inputs, and a whole city does not fit in GPU/CPU memory
as one training example. We slide a 128 px window (3.84 km) with a 64 px step,
cutting the image and the label with the SAME window, so each chip is a pair.

Chips that are mostly outside the image footprint are dropped. Chips with no
road are KEPT, so the model also learns what "no road" looks like.

Outputs:
    tiles/<city>.npz            images (N,128,128,3) uint8, labels (N,128,128) uint8
    splits/chips_index.csv      one row per chip: city, idx, row, col, fractions
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows: load Python's own XML (expat) DLL BEFORE rasterio/GDAL loads its copy,
# otherwise matplotlib fails with "DLL load failed while importing pyexpat".
import xml.parsers.expat  # noqa: F401

import numpy as np
import pandas as pd

import config as C
from common import derived_paths, list_prepared_cities, prepared_ref_year, read_tif


def starts(n: int, chip: int, stride: int) -> list[int]:
    if n < chip:
        return []
    s = list(range(0, n - chip + 1, stride))
    if s[-1] != n - chip:
        s.append(n - chip)          # last window touches the far edge
    return s


def main():
    cities = list_prepared_cities()
    if not cities:
        raise SystemExit("No prepared cities. Run 01_rasterize_osm.py first.")
    C.TILES_DIR.mkdir(parents=True, exist_ok=True)
    C.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for city in cities:
        year = prepared_ref_year(city)          # chips come from the reference (latest) year only
        P = derived_paths(city, year)
        image, _, _ = read_tif(P["image"])          # (3,H,W)
        label = read_tif(P["label"])[0][0]          # (H,W)
        H, W = label.shape
        imgs, labs = [], []
        for r in starts(H, C.CHIP_SIZE, C.CHIP_STRIDE):
            for c in starts(W, C.CHIP_SIZE, C.CHIP_STRIDE):
                lab = label[r:r + C.CHIP_SIZE, c:c + C.CHIP_SIZE]
                valid = lab != 255
                vf = float(valid.mean())
                if vf < C.MIN_VALID_FRAC:
                    continue
                nv = max(int(valid.sum()), 1)
                rows.append(dict(chip_id=f"{city}_{year}_{r:05d}_{c:05d}", city=city, year=year, idx=len(imgs), row=r, col=c,
                                 valid_frac=round(vf, 4),
                                 road_frac=round(float((lab == 1).sum()) / nv, 5),
                                 ignored_frac=round(float((lab == 2).sum()) / nv, 5)))
                imgs.append(image[:, r:r + C.CHIP_SIZE, c:c + C.CHIP_SIZE].transpose(1, 2, 0))
                labs.append(lab)
        if not imgs:
            print(f"{city}: 0 chips (image smaller than {C.CHIP_SIZE} px or mostly empty)")
            continue
        np.savez_compressed(C.TILES_DIR / f"{city}.npz", images=np.stack(imgs), labels=np.stack(labs))
        n_road = sum(1 for x in rows if x["city"] == city and x["road_frac"] > 0)
        print(f"{city} {year}: {len(imgs)} chips ({n_road} contain road) from {W} x {H} px")

    df = pd.DataFrame(rows)
    df.to_csv(C.SPLITS_DIR / "chips_index.csv", index=False)
    print(f"\nwrote {C.SPLITS_DIR / 'chips_index.csv'}  total {len(df)} chips")


if __name__ == "__main__":
    main()
