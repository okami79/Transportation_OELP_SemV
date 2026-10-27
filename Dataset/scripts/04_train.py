"""
04_train.py - train a U-Net that outputs a road-probability heatmap.

Model : U-Net, ResNet-34 encoder pretrained on ImageNet (segmentation_models_pytorch).
Input : 128x128 RGB chip (uint8 from step 01, normalised with ImageNet mean/std).
Output: 128x128 logits -> sigmoid -> probability that each pixel is a road.

Loss  : BCE (with pos_weight) + Dice, computed ONLY on pixels whose label is 0 or 1.
        Label 2 (residential/service roads) and 255 (no data) contribute nothing.
        Roads are a few % of pixels; plain BCE alone learns "everything is background".
        pos_weight = sqrt(#background / #road) in the training chips.
Selection: after every epoch, val IoU is computed at the best threshold in 0.05..0.95.
        The checkpoint with the highest val IoU is kept, together with its threshold.

Outputs: models/unet_best.pt, models/train_summary.json, models/train_log.csv,
         qc/04_training_curves.png

Usage:  python scripts/04_train.py            (python scripts/04_train.py --epochs 5  for a quick test)
"""
from pathlib import Path
import argparse
import os
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows: load Python's own XML (expat) DLL BEFORE rasterio/GDAL loads its copy,
# otherwise matplotlib fails with "DLL load failed while importing pyexpat".
import xml.parsers.expat  # noqa: F401

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from common import build_model, get_device, set_seed, to_tensor_batch, write_json

THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def load_split(man: pd.DataFrame, split: str):
    part = man[man.split == split]
    imgs, labs = [], []
    for city, g in part.groupby("city"):
        data = np.load(C.TILES_DIR / f"{city}.npz")
        imgs.append(data["images"][g.idx.values])
        labs.append(data["labels"][g.idx.values])
    if not imgs:
        return np.zeros((0, C.CHIP_SIZE, C.CHIP_SIZE, 3), np.uint8), np.zeros((0, C.CHIP_SIZE, C.CHIP_SIZE), np.uint8), part
    return np.concatenate(imgs), np.concatenate(labs), part


class ChipDataset(Dataset):
    def __init__(self, images, labels, augment: bool):
        self.images, self.labels, self.augment = images, labels, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img, lab = self.images[i], self.labels[i]
        if self.augment:
            k = np.random.randint(4)
            img, lab = np.rot90(img, k), np.rot90(lab, k)
            if np.random.rand() < 0.5:
                img, lab = img[:, ::-1], lab[:, ::-1]
            if np.random.rand() < 0.5:   # mild radiometric jitter: same sensor, different date
                gain = np.random.uniform(0.9, 1.1)
                bias = np.random.uniform(-10, 10)
                img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        x = to_tensor_batch(np.ascontiguousarray(img)[None])[0]
        lab = np.ascontiguousarray(lab)
        y = torch.from_numpy((lab == 1).astype(np.float32))[None]
        w = torch.from_numpy(((lab == 0) | (lab == 1)).astype(np.float32))[None]
        return x, y, w


def loss_fn(logits, y, w, pos_weight):
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight, reduction="none")
    bce = (bce * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(logits) * w
    yt = y * w
    dice = 1 - (2 * (p * yt).sum() + 1) / (p.sum() + yt.sum() + 1)
    return 0.5 * bce + 0.5 * dice


def evaluate(model, loader, device, pos_weight):
    """Returns val loss and IoU/F1 for every threshold (from probability histograms)."""
    model.eval()
    bins = np.linspace(0, 1, 101)
    h_pos, h_neg = np.zeros(100), np.zeros(100)
    losses = []
    with torch.no_grad():
        for x, y, w in loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            logits = model(x)
            losses.append(float(loss_fn(logits, y, w, pos_weight)))
            p = torch.sigmoid(logits).float().cpu().numpy().ravel()
            yy, ww = y.cpu().numpy().ravel(), w.cpu().numpy().ravel() > 0
            h_pos += np.histogram(p[ww & (yy == 1)], bins)[0]
            h_neg += np.histogram(p[ww & (yy == 0)], bins)[0]
    out = []
    for t in THRESHOLDS:
        k = int(round(t * 100))
        tp, fn = h_pos[k:].sum(), h_pos[:k].sum()
        fp = h_neg[k:].sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out.append(dict(thr=float(t), iou=tp / (tp + fp + fn) if tp + fp + fn else 0.0,
                        f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0, precision=prec, recall=rec))
    return float(np.mean(losses)) if losses else float("nan"), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = ap.parse_args()
    set_seed()
    device = get_device()
    man = pd.read_csv(C.SPLITS_DIR / "manifest.csv")
    Xtr, Ytr, tr = load_split(man, "train")
    Xva, Yva, va = load_split(man, "val")
    if len(Xtr) == 0 or len(Xva) == 0:
        raise SystemExit("Need train and val chips. Run 02 and 03, check the split table.")
    n_pos = int((Ytr == 1).sum()); n_neg = int((Ytr == 0).sum())
    pos_weight_val = float(np.clip(np.sqrt(n_neg / max(n_pos, 1)), 1, 30))
    pos_weight = torch.tensor([pos_weight_val], device=device)
    print(f"device: {device} | train chips {len(Xtr)} | val chips {len(Xva)}")
    print(f"road pixels in train: {100 * n_pos / max(n_pos + n_neg, 1):.2f}%  -> pos_weight {pos_weight_val:.2f}")

    weights = np.where(tr.road_frac.values > 0, 1.0, 0.3)   # see road chips ~3x more often
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(weights), replacement=True)
    train_dl = DataLoader(ChipDataset(Xtr, Ytr, True), batch_size=C.BATCH_SIZE, sampler=sampler,
                          num_workers=C.NUM_WORKERS, drop_last=len(Xtr) > C.BATCH_SIZE)
    val_dl = DataLoader(ChipDataset(Xva, Yva, False), batch_size=C.BATCH_SIZE, shuffle=False,
                        num_workers=C.NUM_WORKERS)

    pretrained = os.environ.get("OELP_NO_PRETRAINED") != "1"
    model = build_model(pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    log, best, bad = [], None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tl = []
        for x, y, w in train_dl:
            x, y, w = x.to(device), y.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y, w, pos_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl.append(loss.item())
        vloss, curve = evaluate(model, val_dl, device, pos_weight)
        top = max(curve, key=lambda d: d["iou"])
        sched.step(top["iou"])
        row = dict(epoch=epoch, train_loss=float(np.mean(tl)), val_loss=vloss, val_iou=top["iou"],
                   val_f1=top["f1"], val_precision=top["precision"], val_recall=top["recall"],
                   threshold=top["thr"], lr=opt.param_groups[0]["lr"], sec=time.time() - t0)
        log.append(row)
        pd.DataFrame(log).to_csv(C.MODELS_DIR / "train_log.csv", index=False)
        flag = ""
        if best is None or top["iou"] > best["val_iou"]:
            best, bad = row, 0
            torch.save(model.state_dict(), C.MODELS_DIR / "unet_best.pt")
            flag = "  <- saved"
        else:
            bad += 1
        print(f"epoch {epoch:3d} | train loss {row['train_loss']:.4f} | val loss {vloss:.4f} | "
              f"val IoU {top['iou']:.3f} F1 {top['f1']:.3f} @thr {top['thr']:.2f} | {row['sec']:.0f}s{flag}")
        if bad >= C.PATIENCE:
            print(f"early stop: no val improvement for {C.PATIENCE} epochs")
            break

    summary = dict(best_epoch=best["epoch"], best_val_iou=best["val_iou"], best_val_f1=best["val_f1"],
                   best_val_precision=best["val_precision"], best_val_recall=best["val_recall"],
                   best_threshold=best["threshold"], pos_weight=pos_weight_val,
                   train_chips=len(Xtr), val_chips=len(Xva), train_cities=sorted(tr.city.unique().tolist()),
                   encoder=C.ENCODER, pretrained=pretrained, label_mode=C.LABEL_MODE, target_level=C.TARGET_LEVEL,
                   buffer_m=C.ROAD_BUFFER_M, chip=C.CHIP_SIZE, device=device)
    write_json(C.MODELS_DIR / "train_summary.json", summary)

    df = pd.DataFrame(log)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(df.epoch, df.train_loss, label="train"); ax[0].plot(df.epoch, df.val_loss, label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(df.epoch, df.val_iou, label="val IoU"); ax[1].plot(df.epoch, df.val_f1, label="val F1")
    ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    C.QC_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.QC_DIR / "04_training_curves.png", dpi=110)
    plt.close(fig)
    print(f"\nbest epoch {best['epoch']}: val IoU {best['val_iou']:.3f}, F1 {best['val_f1']:.3f}, "
          f"threshold {best['threshold']:.2f}")
    print(f"wrote {C.MODELS_DIR / 'unet_best.pt'} and train_summary.json")


if __name__ == "__main__":
    main()
