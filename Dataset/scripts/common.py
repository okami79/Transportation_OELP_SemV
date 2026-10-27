"""
common.py - helpers shared by all pipeline scripts.
Nothing in here runs on its own.
"""
from __future__ import annotations

import xml.parsers.expat  # noqa: F401  (load before rasterio on Windows)
import json
import random
import re
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

import config as C

# ----------------------------------------------------------------------------
# Finding input files
# ----------------------------------------------------------------------------
YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")


def _files(folder: Path, suffixes) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name.lower().endswith(suffixes))


def year_from_name(name: str) -> int | None:
    m = YEAR_RE.findall(name)
    return int(m[-1]) if m else None


def image_years(city: str) -> dict[int, Path]:
    """{year: path} for data/imagery/<city>/*<YYYY>*.tif"""
    out = {}
    for p in _files(C.IMAGERY_DIR / city, (".tif", ".tiff")):
        y = year_from_name(p.name)
        if y is not None:
            out[y] = p
    return dict(sorted(out.items()))


def undated_images(city: str) -> list[Path]:
    return [p for p in _files(C.IMAGERY_DIR / city, (".tif", ".tiff")) if year_from_name(p.name) is None]


def list_cities() -> list[str]:
    if not C.IMAGERY_DIR.exists():
        return []
    return [p.name for p in sorted(C.IMAGERY_DIR.iterdir()) if p.is_dir() and image_years(p.name)]


def ref_year(city: str) -> int:
    return max(image_years(city))


def osm_year_dirs(city: str) -> dict[int, Path]:
    d = C.OSM_DIR / city
    if not d.exists():
        return {}
    return dict(sorted((int(p.name), p) for p in d.iterdir() if p.is_dir() and re.fullmatch(r"(19|20)\d{2}", p.name)))


def match_osm_year(city: str, year: int) -> int | None:
    """Closest OSM snapshot year within OSM_YEAR_MAX_GAP (ties -> the later one)."""
    cands = [y for y in osm_year_dirs(city) if abs(y - year) <= C.OSM_YEAR_MAX_GAP]
    return min(cands, key=lambda y: (abs(y - year), -y)) if cands else None


def find_label_source(city: str, year: int) -> dict | None:
    """Where the road label for (city, image year) comes from, in order of preference:
    1. data/osm/<city>/<osm year>/*.pbf
    2. data/osm/<city>/<osm year>/major_roads.geojson (+ city_roads.geojson)
    3. latest year only: data/osm/<city>/*.pbf, then other_resources/*.pbf (regional, current)
    4. data/masks/<city>/road_mask_<yy>.tif
    """
    oy = match_osm_year(city, year)
    if oy is not None:
        folder = osm_year_dirs(city)[oy]
        pbf = _files(folder, (".pbf",))
        if pbf:
            return dict(kind="pbf", path=pbf[0], osm_year=oy)
        major, allr = folder / "major_roads.geojson", folder / "city_roads.geojson"
        if major.exists() or allr.exists():
            return dict(kind="geojson", path=major if major.exists() else None,
                        all_path=allr if allr.exists() else None, osm_year=oy)
    if year == ref_year(city):
        for folder in (C.OSM_DIR / city, C.OTHER_DIR):
            pbf = _files(folder, (".pbf",))
            if pbf:
                return dict(kind="pbf", path=pbf[0], osm_year=None)
    for d in C.MASK_DIRS:
        for p in _files(d / city, (".tif", ".tiff")):
            m = re.search(r"(\d{2,4})(?=\.tif)", p.name.lower())
            if m:
                y = int(m.group(1))
                y = y + 2000 if y < 100 else y
                if abs(y - year) <= C.OSM_YEAR_MAX_GAP:
                    return dict(kind="mask", path=p, osm_year=y)
    return None


def find_boundary(city: str) -> Path | None:
    d = C.OSM_DIR / city
    if (d / "boundary.geojson").exists():
        return d / "boundary.geojson"
    for p in _files(d, (".geojson", ".gpkg", ".shp")):
        if "boundary" in p.name.lower():
            return p
    for sub in sorted(d.glob("boundary*")):
        if sub.is_dir():
            hits = _files(sub, (".geojson", ".gpkg", ".shp"))
            if hits:
                return hits[0]
    return None


def grid_path(city: str) -> Path:
    return C.DERIVED_DIR / city / "grid.json"


def derived_paths(city: str, year: int) -> dict[str, Path]:
    d = C.DERIVED_DIR / city / str(year)
    return {
        "image": d / "image.tif",   # uint8 RGB on the city's 30 m UTM grid (same grid for every year)
        "valid": d / "valid.tif",   # 1 = real pixel inside the boundary, 0 = outside
        "label": d / "label.tif",   # 0 bg / 1 road / 2 ignored road / 255 nodata   (only if OSM exists)
        "meta": d / "meta.json",
    }


def prepared_years(city: str) -> list[int]:
    d = C.DERIVED_DIR / city
    if not d.exists():
        return []
    return sorted(int(p.name) for p in d.iterdir() if p.is_dir() and p.name.isdigit() and (p / "image.tif").exists())


def prepared_ref_year(city: str) -> int | None:
    g = grid_path(city)
    return read_json(g)["ref_year"] if g.exists() else None


def list_prepared_cities() -> list[str]:
    """Cities whose reference (training) year has image + label."""
    if not C.DERIVED_DIR.exists():
        return []
    out = []
    for p in sorted(C.DERIVED_DIR.iterdir()):
        ry = prepared_ref_year(p.name) if p.is_dir() else None
        if ry is not None and derived_paths(p.name, ry)["label"].exists():
            out.append(p.name)
    return out

# ----------------------------------------------------------------------------
# Raster helpers
# ----------------------------------------------------------------------------

def read_bands_float(src) -> tuple[np.ndarray, np.ndarray]:
    """Read the first 3 bands as float32 (3, H, W) and a validity mask (H, W)."""
    idx = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
    arr = src.read(idx).astype(np.float32)
    valid = np.all(np.isfinite(arr), axis=0)
    if src.nodata is not None and np.isfinite(src.nodata):
        valid &= ~np.all(arr == src.nodata, axis=0)
    valid &= ~np.all(arr == 0, axis=0)        # exported clips usually pad with 0
    arr[:, ~valid] = 0
    return arr, valid


def utm_crs_for(src) -> CRS:
    w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    lon, lat = (w + e) / 2, (s + n) / 2
    zone = int((lon + 180) // 6) + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def stretch_to_uint8(arr: np.ndarray, valid: np.ndarray, pct=C.STRETCH_PCT):
    """Per-band percentile stretch over VALID pixels of the WHOLE image -> uint8 (3, H, W).
    The same rule is applied to every image (each city, current and past)."""
    out = np.zeros(arr.shape, dtype=np.uint8)
    lims = []
    for b in range(arr.shape[0]):
        vals = arr[b][valid]
        if vals.size == 0:
            lims.append((0.0, 1.0))
            continue
        lo, hi = np.percentile(vals, pct)
        hi = hi if hi - lo > 1e-9 else lo + 1.0
        scaled = np.clip((arr[b] - lo) / (hi - lo), 0, 1) * 255
        out[b] = np.where(valid, np.round(scaled), 0).astype(np.uint8)
        lims.append((float(lo), float(hi)))
    return out, lims


def write_tif(path: Path, array: np.ndarray, crs, transform, nodata=None, dtype=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = array if array.ndim == 3 else array[None]
    profile = dict(driver="GTiff", height=a.shape[1], width=a.shape[2], count=a.shape[0],
                   dtype=str(dtype or a.dtype), crs=crs, transform=transform,
                   compress="lzw", nodata=nodata)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(a.astype(profile["dtype"]))


def read_tif(path: Path):
    with rasterio.open(path) as src:
        return src.read(), src.crs, src.transform


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def set_seed(seed: int = C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass

# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

def build_model(pretrained: bool = True):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=C.ENCODER,
                    encoder_weights=C.ENCODER_WEIGHTS if pretrained else None,
                    in_channels=3, classes=1, activation=None)


def get_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_trained_model(device: str):
    import torch
    ckpt = C.MODELS_DIR / "unet_best.pt"
    if not ckpt.exists():
        raise SystemExit(f"No trained model at {ckpt}. Run 04_train.py first.")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()
    summary = read_json(C.MODELS_DIR / "train_summary.json")
    return model, float(summary["best_threshold"])


def to_tensor_batch(chips_u8: np.ndarray):
    """(N, H, W, 3) uint8 -> normalized float tensor (N, 3, H, W)."""
    import torch
    x = chips_u8.astype(np.float32) / 255.0
    x = (x - np.array(C.IMAGENET_MEAN, np.float32)) / np.array(C.IMAGENET_STD, np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def _window_weight(size: int) -> np.ndarray:
    """Smooth weight that is high in the chip centre and low at the edges (removes seams)."""
    w1 = np.sin(np.linspace(0, np.pi, size + 2)[1:-1]) ** 2 + 1e-3
    return np.outer(w1, w1).astype(np.float32)


def predict_raster(model, image_u8_chw: np.ndarray, valid: np.ndarray, device: str,
                   chip: int = C.CHIP_SIZE, batch: int = 16) -> np.ndarray:
    """Slide the model over a whole city. Returns probability map (H, W) in [0,1], 0 outside valid."""
    import torch
    _, H, W = image_u8_chw.shape
    stride = chip // 2
    pad_h = (-(H - chip) % stride) if H > chip else chip - H
    pad_w = (-(W - chip) % stride) if W > chip else chip - W
    img = np.pad(image_u8_chw.transpose(1, 2, 0), ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
    Hp, Wp = img.shape[:2]
    acc = np.zeros((Hp, Wp), np.float32)
    wsum = np.zeros((Hp, Wp), np.float32)
    wgt = _window_weight(chip)
    coords = [(r, c) for r in range(0, Hp - chip + 1, stride) for c in range(0, Wp - chip + 1, stride)]
    with torch.no_grad():
        for i in range(0, len(coords), batch):
            part = coords[i:i + batch]
            x = to_tensor_batch(np.stack([img[r:r + chip, c:c + chip] for r, c in part])).to(device)
            prob = torch.sigmoid(model(x))[:, 0].float().cpu().numpy()
            for (r, c), p in zip(part, prob):
                acc[r:r + chip, c:c + chip] += p * wgt
                wsum[r:r + chip, c:c + chip] += wgt
    out = (acc / np.maximum(wsum, 1e-6))[:H, :W]
    out[~valid] = 0
    return out.astype(np.float32)

# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def strict_counts(pred: np.ndarray, label: np.ndarray, region: np.ndarray | None = None):
    """TP/FP/FN on pixels where label is 0 or 1 (ignored roads and nodata excluded)."""
    use = (label == 0) | (label == 1)
    if region is not None:
        use &= region
    p, g = pred[use].astype(bool), label[use] == 1
    return int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())


def relaxed_counts(pred: np.ndarray, label: np.ndarray, region: np.ndarray | None = None,
                   rho: int = C.RELAX_PX):
    """Relaxed precision/recall (Mnih & Hinton 2010) with a rho-pixel tolerance.
    precision: of the predicted pixels on scored ground (label 0 or 1), the share within rho px
               of a TARGET road. (Ignored minor roads do NOT count: in dense cores almost every
               pixel is next to some street, which would make precision meaningless.)
    recall   : of the target-road pixels, the share with a prediction within rho px."""
    from scipy.ndimage import binary_dilation
    st = np.ones((2 * rho + 1, 2 * rho + 1), bool)
    scored = (label == 0) | (label == 1)
    if region is not None:
        scored &= region
    pred = pred.astype(bool)
    target = label == 1
    near_target = binary_dilation(target, st)
    near_pred = binary_dilation(pred, st)
    p = pred & scored
    t = target & scored
    tp_p = int((p & near_target).sum()); n_p = int(p.sum())
    tp_r = int((t & near_pred).sum()); n_r = int(t.sum())
    return tp_p, n_p, tp_r, n_r


def scores_from_counts(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return dict(precision=prec, recall=rec, f1=f1, iou=iou)


def relaxed_scores(tp_p, n_p, tp_r, n_r):
    prec = tp_p / n_p if n_p else 0.0
    rec = tp_r / n_r if n_r else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(relaxed_precision=prec, relaxed_recall=rec, relaxed_f1=f1)

# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def label_rgb(label: np.ndarray) -> np.ndarray:
    """Colour a label raster: black bg, white target road, grey ignored road, dark blue nodata."""
    out = np.zeros(label.shape + (3,), np.float32)
    out[label == 1] = (1, 1, 1)
    out[label == 2] = (0.45, 0.45, 0.45)
    out[label == 255] = (0.1, 0.12, 0.25)
    return out


def overlay(image_u8_chw: np.ndarray, mask: np.ndarray, colour=(1.0, 0.25, 0.0)) -> np.ndarray:
    rgb = image_u8_chw.transpose(1, 2, 0).astype(np.float32) / 255
    out = rgb.copy()
    out[mask] = np.array(colour)
    return out
