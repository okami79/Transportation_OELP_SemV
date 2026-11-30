"""
run_history.py - keeps every finished run so the website can show all of them.

A "run" = one trained model (04) + its evaluation (05), plus the growth maps (06) and
road lines (07) made from it. When a run is finished it is copied into

    Dataset/run_history/run_001/, run_002/, ...
    Dataset/run_history/_img/     (figures, stored once even if several runs share them)

Nothing in run_history/ is ever overwritten by a new run:
  - retrain (04) and evaluate (05)            -> a NEW run is added
  - evaluate again with other test cities     -> a NEW run is added
  - run 06 / 07 afterwards for the same model -> the SAME run is completed
The first time this runs, the results already on disk become Run 1.

You never need to call this yourself: 05, 06, 07, 08 and 09 call sync().
To rename, annotate or delete a saved run use 10_runs.py.
"""
from __future__ import annotations

from pathlib import Path
import csv
import datetime as dt
import hashlib
import json
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C

HIST_DIR = C.DATASET_ROOT / "run_history"
IMG_DIR = HIST_DIR / "_img"
SLACK = 2.0        # seconds; file times closer than this count as "same time"

# archive name -> file on disk
F_INV = "qc/00_inventory.csv"
F_TRAIN = "models/train_summary.json"
F_LOG = "models/train_log.csv"
F_METRICS = "predictions/metrics.csv"
F_SUMMARY = "predictions/metrics_summary.json"
F_GROWTH = "predictions/growth_summary.csv"
F_AGE = "predictions/road_age_summary.csv"
F_LENGTH = "predictions/road_length_summary.csv"
LIVE_PATH = {
    F_INV: C.QC_DIR / "00_inventory.csv",
    F_TRAIN: C.MODELS_DIR / "train_summary.json",
    F_LOG: C.MODELS_DIR / "train_log.csv",
    F_METRICS: C.PRED_DIR / "metrics.csv",
    F_SUMMARY: C.PRED_DIR / "metrics_summary.json",
    F_GROWTH: C.PRED_DIR / "growth_summary.csv",
    F_AGE: C.PRED_DIR / "road_age_summary.csv",
    F_LENGTH: C.PRED_DIR / "road_length_summary.csv",
}


def _mt(p: Path):
    return p.stat().st_mtime if p.exists() else None


def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(p)


# ----------------------------------------------------------------------------
# What is on disk now
# ----------------------------------------------------------------------------

def current_state() -> dict:
    """Which output files on disk belong together right now.

    Files left over from an older model are left out: metrics older than the training,
    or growth/line outputs older than the metrics. Returns
      files    {archive name: Path}
      images   {png name: Path}
      complete True when a trained model AND its evaluation are on disk (= a run to keep)
      training True while 04 is running (its log is newer than its summary)
    """
    T, M, LOG = LIVE_PATH[F_TRAIN], LIVE_PATH[F_SUMMARY], LIVE_PATH[F_LOG]
    t, m, lg = _mt(T), _mt(M), _mt(LOG)
    training = t is None and lg is not None or (t is not None and lg is not None and lg > t + 60)
    have_train = t is not None and not training
    evaluated = have_train and m is not None and m >= t - SLACK

    files = {}
    for name in (F_INV, F_LOG):
        if LIVE_PATH[name].exists():
            files[name] = LIVE_PATH[name]
    if have_train:
        files[F_TRAIN] = T
    if evaluated:
        files[F_SUMMARY] = M
        if _mt(LIVE_PATH[F_METRICS]) and _mt(LIVE_PATH[F_METRICS]) >= t - SLACK:
            files[F_METRICS] = LIVE_PATH[F_METRICS]
        for name in (F_GROWTH, F_AGE, F_LENGTH):
            p = LIVE_PATH[name]
            if p.exists() and p.stat().st_mtime >= m - SLACK:
                files[name] = p

    images = {}
    if C.QC_DIR.exists():
        for p in sorted(C.QC_DIR.glob("*.png")):
            pre, pt = p.name[:2], p.stat().st_mtime
            if pre == "04" and not have_train:
                continue
            if pre == "05" and not (evaluated and pt >= t - SLACK):
                continue
            if pre == "06" and not (evaluated and pt >= m - SLACK):
                continue
            images[p.name] = p
    return dict(files=files, images=images, complete=evaluated, training=training)


def derived_meta() -> dict:
    out = {}
    if C.DERIVED_DIR.exists():
        for p in sorted(C.DERIVED_DIR.glob("*/*/meta.json")):
            j = _read_json(p)
            if j is not None:
                out[f"{p.parent.parent.name}/{p.parent.name}"] = j
    return out


def split_counts() -> dict:
    p = C.SPLITS_DIR / "manifest.csv"
    out = {}
    if p.exists():
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                c = out.setdefault(r.get("city", ""), {})
                c[r.get("split", "")] = c.get(r.get("split", ""), 0) + 1
    return out


def _canon(obj, nd=3):
    """Round floats so tiny run-to-run noise in re-scoring does not create a new run."""
    if isinstance(obj, float):
        return round(obj, nd)
    if isinstance(obj, dict):
        return {k: _canon(v, nd) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [_canon(v, nd) for v in obj]
    return obj


def _digest(obj) -> str:
    return hashlib.sha1(json.dumps(_canon(obj), sort_keys=True).encode()).hexdigest()[:12]


def keys_for(files: dict) -> tuple[str | None, str | None]:
    """(run key, model key) of a set of files."""
    tr = _read_json(files[F_TRAIN]) if F_TRAIN in files else None
    su = _read_json(files[F_SUMMARY]) if F_SUMMARY in files else None
    if tr is None or su is None:
        return None, (_digest(tr) if tr is not None else None)
    return _digest(tr) + "-" + _digest(su), _digest(tr)


# ----------------------------------------------------------------------------
# Saved runs
# ----------------------------------------------------------------------------

def list_runs() -> list[dict]:
    runs = []
    if HIST_DIR.exists():
        for d in sorted(HIST_DIR.glob("run_*")):
            j = _read_json(d / "run.json")
            if j and d.is_dir():
                j["dir"] = d
                runs.append(j)
    return sorted(runs, key=lambda r: r["number"])


def _file_hash(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# A run is copied in full when it is created (right after 05). Later, only the outputs of
# 06 and 07 are added to it, so re-running 00-05 for the next run never changes an old run.
LATER_FILES = {F_GROWTH, F_AGE, F_LENGTH}
LATER_FIGS = ("06",)


def _store(run_dir: Path, state: dict, created: bool) -> bool:
    """Copy the current files into run_dir. Adds and refreshes model outputs, never deletes.
    Returns True if anything changed."""
    changed = False
    for name, src in state["files"].items():
        dst = run_dir / name
        if not created and name not in LATER_FILES:
            continue
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime + SLACK or src.stat().st_size != dst.stat().st_size:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            changed = True

    imgs_p = run_dir / "images.json"
    imgs = _read_json(imgs_p) or {}
    img_changed = False
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for name, src in state["images"].items():
        st = src.stat()
        old = imgs.get(name)
        if not created and name[:2] not in LATER_FIGS:
            continue
        if old and abs(old["mtime"] - st.st_mtime) <= SLACK and old["size"] == st.st_size:
            continue
        h = _file_hash(src)
        stored = IMG_DIR / f"{h}.png"
        if not stored.exists():
            shutil.copy2(src, stored)
        imgs[name] = dict(hash=h, mtime=st.st_mtime, size=st.st_size)
        img_changed = True
    if img_changed or not imgs_p.exists():
        _write_json(imgs_p, imgs)
        changed = True

    for fname, data in (("derived_meta.json", derived_meta()), ("split_counts.json", split_counts())):
        p = run_dir / fname
        if created:
            _write_json(p, data)
            changed = True
    return changed


def sync(verbose: bool = True, force: bool = False) -> dict | None:
    """Save the finished results on disk as a run (new or existing). Returns that run, or None."""
    if force:          # take every output file as it is, without the age checks
        files = {n: p for n, p in LIVE_PATH.items() if p.exists()}
        images = {p.name: p for p in sorted(C.QC_DIR.glob("*.png"))} if C.QC_DIR.exists() else {}
        state = dict(files=files, images=images, complete=F_TRAIN in files and F_SUMMARY in files)
    else:
        state = current_state()
    if not state["complete"]:
        return None
    key, model_key = keys_for(state["files"])
    if key is None:
        return None
    runs = list_runs()
    run = next((r for r in runs if r.get("key") == key), None)
    if run is None and not force and key in (_read_json(HIST_DIR / "deleted_keys.json") or []):
        return None          # you deleted these results with 10_runs.py; save --force brings them back
    now = dt.datetime.now().isoformat(timespec="seconds")
    created = run is None
    if created:
        n = max((r["number"] for r in runs), default=0) + 1
        d = HIST_DIR / f"run_{n:03d}"
        d.mkdir(parents=True, exist_ok=True)
        run = dict(number=n, label=f"Run {n}", note="", key=key, model_key=model_key,
                   created=now, updated=now, dir=d)
    d = run["dir"]
    changed = _store(d, state, created)
    if changed or created:
        run["updated"] = now
        _write_json(d / "run.json", {k: v for k, v in run.items() if k != "dir"})
        if verbose:
            print(f"[run history] {'saved new' if created else 'updated'} {run['label']} -> {d}")
    return run


def run_files(run: dict) -> dict:
    """Same shape as current_state(), but for a saved run."""
    d = run["dir"]
    files = {name: d / name for name in LIVE_PATH if (d / name).exists()}
    imgs = _read_json(d / "images.json") or {}
    images = {name: IMG_DIR / f"{v['hash']}.png" for name, v in sorted(imgs.items()) if (IMG_DIR / f"{v['hash']}.png").exists()}
    return dict(files=files, images=images,
                meta=_read_json(d / "derived_meta.json") or {},
                counts=_read_json(d / "split_counts.json") or {})


if __name__ == "__main__":
    r = sync()
    print("nothing finished to save yet" if r is None else f"{r['label']} is up to date")
