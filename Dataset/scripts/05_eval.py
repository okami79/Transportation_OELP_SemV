"""
05_eval.py - score the trained model on areas it never trained on.

For every prepared city the model is slid over the WHOLE city (overlapping
windows, blended), giving one heatmap GeoTIFF. Pixels are then scored by the
split of the block they fall in:
    test_city  - held-out cities (main result)
    test_block - held-out squares inside training cities
    val        - used to pick the checkpoint and threshold (not an unbiased score)
    train      - in-sample, shown only to measure the train/test gap

Metrics (road class only, threshold from training):
    strict  : precision, recall, F1, IoU on pixels labelled 0 or 1
    chance  : road share of the scored pixels = the precision of predicting "road" everywhere
    relaxed : precision/recall/F1 with a 1-pixel (30 m) tolerance to TARGET roads - standard for
              road extraction, because labels drawn from OSM can be off by a pixel.
Usage: python scripts/05_eval.py            (predict + score)
       python scripts/05_eval.py --reuse    (only re-score heatmaps already written)

Every prepared YEAR of every city is predicted. Years that have their own OSM
(e.g. bengaluru 2014/2018/2022) are scored against THAT year's OSM. Old OSM in
Indian cities is incomplete, so for past years recall is the meaningful number
(did the model find the roads OSM already had?); low precision there can mean the
model found real roads that OSM did not have yet.

Outputs: predictions/<city>/<year>/heatmap.tif, predictions/metrics.csv,
         predictions/metrics_summary.json, qc/05_<city>_<year>_full.png / _zoom.png,
         qc/05_recall_by_year.png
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

import config as C
from common import (derived_paths, prepared_ref_year, prepared_years, get_device, label_rgb, load_trained_model, predict_raster,
                    read_tif, relaxed_counts, relaxed_scores, scores_from_counts, strict_counts,
                    write_json, write_tif)

SPLITS = ["test_city", "test_block", "val", "train"]


def error_map(image, pred, label):
    """green = correct road, red = false alarm, blue = missed road (on the image)."""
    rgb = image.transpose(1, 2, 0).astype(np.float32) / 255 * 0.6
    tp = pred & (label == 1)
    fp = pred & (label == 0)
    fn = ~pred & (label == 1)
    rgb[tp] = (0.1, 0.9, 0.2); rgb[fp] = (1.0, 0.15, 0.1); rgb[fn] = (0.2, 0.5, 1.0)
    return rgb


def city_figures(city, image, label, prob, pred, region, thr):
    fig, ax = plt.subplots(1, 4, figsize=(24, 6.5))
    ax[0].imshow(image.transpose(1, 2, 0)); ax[0].set_title(f"{city} image")
    ax[1].imshow(label_rgb(label)); ax[1].set_title("OSM label (white road, grey ignored)")
    im = ax[2].imshow(prob, cmap="magma", vmin=0, vmax=1); ax[2].set_title("predicted heatmap")
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    ax[3].imshow(error_map(image, pred, label)); ax[3].set_title(f"thr {thr:.2f}: green TP, red FP, blue FN")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(C.QC_DIR / f"05_{city}_full.png", dpi=100)
    plt.close(fig)

    # 4 zooms (128 px) inside the evaluated region with the most road
    H, W = label.shape
    S = C.CHIP_SIZE
    cands = []
    for r in range(0, H - S + 1, S):
        for c in range(0, W - S + 1, S):
            if region[r:r + S, c:c + S].mean() > 0.9:
                cands.append(((label[r:r + S, c:c + S] == 1).sum(), r, c))
    cands = sorted(cands, reverse=True)[:4]
    if not cands:
        return
    fig, ax = plt.subplots(len(cands), 4, figsize=(16, 4 * len(cands)), squeeze=False)
    for i, (_, r, c) in enumerate(cands):
        sl = (slice(r, r + S), slice(c, c + S))
        ax[i, 0].imshow(image[:, sl[0], sl[1]].transpose(1, 2, 0)); ax[i, 0].set_title(f"image r{r} c{c}")
        ax[i, 1].imshow(label_rgb(label[sl])); ax[i, 1].set_title("label")
        ax[i, 2].imshow(prob[sl], cmap="magma", vmin=0, vmax=1); ax[i, 2].set_title("heatmap")
        ax[i, 3].imshow(error_map(image[:, sl[0], sl[1]], pred[sl], label[sl])); ax[i, 3].set_title("TP/FP/FN")
        for a in ax[i]:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(C.QC_DIR / f"05_{city}_zoom.png", dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="re-score existing heatmaps instead of predicting again")
    args = ap.parse_args()
    device = get_device()
    model, thr = load_trained_model(device)
    blocks = pd.read_csv(C.SPLITS_DIR / "blocks.csv")
    print(f"device {device} | threshold {thr:.2f} (chosen on val during training)\n")
    B = C.BLOCK_PX
    rows, agg = [], {}

    for city in sorted(blocks.city.unique()):
        ry = prepared_ref_year(city)
        split_map = None
        for year in prepared_years(city):
            P = derived_paths(city, year)
            image, crs, transform = read_tif(P["image"])
            valid = read_tif(P["valid"])[0][0].astype(bool)
            role = "reference" if year == ry else "past"
            out = C.PRED_DIR / city / str(year) / "heatmap.tif"
            ckpt = C.MODELS_DIR / "unet_best.pt"
            if args.reuse and out.exists() and out.stat().st_mtime > ckpt.stat().st_mtime:
                print(f"[{city} {year}] ({role}) reusing heatmap (newer than the checkpoint)")
                prob = np.clip(read_tif(out)[0][0], 0, 1)
            else:
                print(f"[{city} {year}] ({role}) predicting {valid.shape[1]} x {valid.shape[0]} px ...")
                prob = predict_raster(model, image, valid, device)
                write_tif(out, np.where(valid, prob, -1).astype(np.float32), crs, transform, nodata=-1)
                print(f"   heatmap -> {out}")
            if not P["label"].exists():
                print("   no label for this year -> not scored")
                continue
            label = read_tif(P["label"])[0][0]
            pred = prob >= thr
            if split_map is None:
                split_map = np.full(label.shape, "", dtype=object)
                for b in blocks[blocks.city == city].itertuples():
                    split_map[b.block_r * B:(b.block_r + 1) * B, b.block_c * B:(b.block_c + 1) * B] = b.split
            for split in SPLITS:
                region = split_map == split
                if not region.any():
                    continue
                tp, fp, fn = strict_counts(pred, label, region)
                tp_p, n_p, tp_r, n_r = relaxed_counts(pred, label, region)
                if tp + fn == 0:
                    continue                      # no road in this region - nothing to score
                n_scored = int((((label == 0) | (label == 1)) & region).sum())
                key = (role, split)
                a = agg.setdefault(key, dict(tp=0, fp=0, fn=0, tp_p=0, n_p=0, tp_r=0, n_r=0, n_scored=0))
                for k, v in zip(a, (tp, fp, fn, tp_p, n_p, tp_r, n_r, n_scored)):
                    a[k] += v
                rows.append(dict(city=city, year=year, role=role, split=split, road_pixels=tp + fn,
                                 road_share=(tp + fn) / max(n_scored, 1),
                                 **scores_from_counts(tp, fp, fn), **relaxed_scores(tp_p, n_p, tp_r, n_r)))
                r = rows[-1]
                print(f"   {split:<10} IoU {r['iou']:.3f}  F1 {r['f1']:.3f}  P {r['precision']:.3f} "
                      f"(chance {r['road_share']:.3f})  R {r['recall']:.3f}  | relaxed P {r['relaxed_precision']:.3f} "
                      f"R {r['relaxed_recall']:.3f} F1 {r['relaxed_f1']:.3f}")
            if (split_map == "test_city").any() or (split_map == "test_block").any():
                region = (split_map == "test_city") | (split_map == "test_block")
                city_figures(f"{city}_{year}", image, label, prob, pred, region, thr)

    df = pd.DataFrame(rows)
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PRED_DIR / "metrics.csv", index=False)
    summary = {"threshold": thr, "test_cities": C.TEST_CITIES}
    print("\n=== reference year, pooled over cities ===")
    for (role, split), a in sorted(agg.items()):
        if role != "reference" or a["tp"] + a["fn"] == 0:
            continue
        s = {**scores_from_counts(a["tp"], a["fp"], a["fn"]), **relaxed_scores(a["tp_p"], a["n_p"], a["tp_r"], a["n_r"]),
             "road_share": (a["tp"] + a["fn"]) / max(a["n_scored"], 1)}
        summary[split] = {k: round(v, 4) for k, v in s.items()}
        print(f"{split:<10} IoU {s['iou']:.3f}  F1 {s['f1']:.3f}  P {s['precision']:.3f} (chance {s['road_share']:.3f})  R {s['recall']:.3f}  "
              f"| relaxed P {s['relaxed_precision']:.3f} R {s['relaxed_recall']:.3f} F1 {s['relaxed_f1']:.3f}")
    past = df[df.role == "past"] if len(df) else df
    if len(past):
        print("\n=== past years, scored against THAT year's OSM (incomplete -> precision is pessimistic) ===")
        print(past[["city", "year", "split", "iou", "f1", "precision", "road_share", "recall",
                    "relaxed_precision", "relaxed_recall"]].round(3).to_string(index=False))
        summary["past"] = past.round(4).to_dict(orient="records")
    write_json(C.PRED_DIR / "metrics_summary.json", summary)

    # metric vs year for every city with more than one scored year
    multi = df.groupby(["city", "split"]).year.nunique() if len(df) else []
    keys = [k for k, n in (multi.items() if len(df) else []) if n > 1]
    if keys:
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
        for city, split in keys:
            d = df[(df.city == city) & (df.split == split)].sort_values("year")
            ax[0].plot(d.year, d.recall, "o-", label=f"{city} ({split})")
            ax[1].plot(d.year, d.relaxed_recall, "o-", label=f"{city} ({split})")
        ax[0].set_title("recall vs that year's OSM"); ax[1].set_title("relaxed recall (30 m tolerance)")
        for a in ax:
            a.set_xlabel("image year"); a.set_ylim(0, 1); a.grid(alpha=0.3); a.legend()
        fig.tight_layout(); fig.savefig(C.QC_DIR / "05_recall_by_year.png", dpi=110); plt.close(fig)
        print(f"\nfigure: {C.QC_DIR / '05_recall_by_year.png'}")
    print(f"wrote {C.PRED_DIR / 'metrics.csv'}, metrics_summary.json and qc/05_*.png")
    try:                                   # keep this run for the website (Dataset/run_history/)
        import run_history
        run_history.sync()
    except Exception as ex:
        print(f"(run history not updated: {ex!r})")


if __name__ == "__main__":
    main()
