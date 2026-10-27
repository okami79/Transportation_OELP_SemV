"""
03_split_spatial.py - assign every chip to train / val / test by GEOGRAPHY.

Why not a random split: neighbouring chips overlap and share the same streets.
A random split puts half a highway in train and half in test -> inflated scores.

Two kinds of test:
  test_city  : every chip of the cities in TEST_CITIES. Never seen in training.
               All their years (e.g. bengaluru 2014/2018/2022/2025) are scored in 05.
  test_block : 256 px (7.7 km) squares inside the training cities, held out.
               Answers "does it work on unseen areas of a familiar city".

Each non-test city is cut into 256 px blocks. Blocks are sorted by road density
and dealt out in groups (~1 val, ~1 test_block, rest train per group), so every
split gets dense and sparse areas. A chip that straddles blocks of different
splits is dropped (no pixel is shared between train and evaluation).

Outputs: splits/manifest.csv, splits/blocks.csv, qc/03_split_map.png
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config as C
from common import derived_paths, prepared_ref_year, read_tif

COLOURS = {"train": (0.2, 0.6, 1.0), "val": (1.0, 0.8, 0.1), "test_block": (1.0, 0.2, 0.3),
           "test_city": (0.7, 0.3, 1.0), "unused": (0.4, 0.4, 0.4)}


def assign_blocks(city: str, label: np.ndarray, rng) -> pd.DataFrame:
    H, W = label.shape
    B = C.BLOCK_PX
    recs = []
    for br in range(math.ceil(H / B)):
        for bc in range(math.ceil(W / B)):
            lab = label[br * B:(br + 1) * B, bc * B:(bc + 1) * B]
            valid = lab != 255
            nv = max(int(valid.sum()), 1)
            recs.append(dict(city=city, block_r=br, block_c=bc, valid_frac=float(valid.mean()),
                             road_frac=float((lab == 1).sum()) / nv))
    df = pd.DataFrame(recs)
    df["split"] = "unused"
    usable = df[df.valid_frac >= 0.1]
    if city in C.TEST_CITIES:
        df.loc[usable.index, "split"] = "test_city"
        return df
    if len(usable) < 4:
        print(f"  WARNING {city}: only {len(usable)} usable blocks -> all train")
        df.loc[usable.index, "split"] = "train"
        return df
    order = usable.sort_values("road_frac").index.to_list()
    group = max(3, round(1 / max(C.VAL_FRAC, C.TEST_BLOCK_FRAC, 1e-6)))
    for i in range(0, len(order), group):
        g = order[i:i + group]
        rng.shuffle(g)
        names = ["train"] * len(g)
        if len(g) >= 3:
            if C.VAL_FRAC > 0:
                names[0] = "val"
            if C.TEST_BLOCK_FRAC > 0:
                names[1] = "test_block"
        df.loc[g, "split"] = names
    return df


def main():
    idx = pd.read_csv(C.SPLITS_DIR / "chips_index.csv")
    print(f"TEST_CITIES = {C.TEST_CITIES}")
    rng = np.random.default_rng(C.SEED)
    cities = sorted(idx.city.unique())
    missing = [c for c in C.TEST_CITIES if c not in cities]
    if missing:
        print(f"WARNING: TEST_CITIES {missing} not among prepared cities {cities}. Check config.py spelling.")

    all_blocks, labels = [], {}
    for city in cities:
        labels[city] = read_tif(derived_paths(city, prepared_ref_year(city))["label"])[0][0]
        all_blocks.append(assign_blocks(city, labels[city], rng))
    blocks = pd.concat(all_blocks, ignore_index=True)
    lookup = {(r.city, r.block_r, r.block_c): r.split for r in blocks.itertuples()}

    B, S = C.BLOCK_PX, C.CHIP_SIZE
    def chip_split(r):
        rr = range(r.row // B, (r.row + S - 1) // B + 1)
        cc = range(r.col // B, (r.col + S - 1) // B + 1)
        names = {lookup.get((r.city, a, b), "unused") for a in rr for b in cc}
        return names.pop() if len(names) == 1 else "dropped_border"

    idx["split"] = idx.apply(chip_split, axis=1)
    man = idx[~idx.split.isin(["dropped_border", "unused"])].reset_index(drop=True)
    man.to_csv(C.SPLITS_DIR / "manifest.csv", index=False)
    blocks.to_csv(C.SPLITS_DIR / "blocks.csv", index=False)

    table = man.groupby(["city", "split"]).size().unstack(fill_value=0)
    print(table.to_string())
    print(f"\ndropped {int((idx.split == 'dropped_border').sum())} chips that straddle two splits")
    print(f"wrote {C.SPLITS_DIR / 'manifest.csv'} and blocks.csv")
    counts = man.split.value_counts()
    for need in ("train", "val"):
        if counts.get(need, 0) == 0:
            print(f"ERROR: no '{need}' chips. Add cities or reduce TEST_CITIES.")
    if counts.get("test_city", 0) == 0:
        print("NOTE: no test_city chips (TEST_CITIES empty or misspelled). Only test_block will be scored.")

    # figure: split map per city
    n = len(cities)
    cols = min(n, 3)
    fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(6 * cols, 6 * math.ceil(n / cols)), squeeze=False)
    for ax, city in zip(axes.flat, cities):
        img = read_tif(derived_paths(city, prepared_ref_year(city))["image"])[0].transpose(1, 2, 0).astype(np.float32) / 255
        lab = labels[city]
        tint = np.zeros_like(img)
        for b in blocks[blocks.city == city].itertuples():
            tint[b.block_r * B:(b.block_r + 1) * B, b.block_c * B:(b.block_c + 1) * B] = COLOURS[b.split]
        vis = 0.6 * img + 0.4 * tint
        vis[lab == 255] = 1
        ax.imshow(vis); ax.set_title(f"{city} {prepared_ref_year(city)}"); ax.axis("off")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.legend(handles=[Patch(color=v, label=k) for k, v in COLOURS.items()], loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(C.QC_DIR / "03_split_map.png", dpi=100)
    plt.close(fig)
    print(f"split map: {C.QC_DIR / '03_split_map.png'}")


if __name__ == "__main__":
    main()
