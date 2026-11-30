"""
08_build_site.py - turn the pipeline's outputs into a results website, one page per saved run.

It only READS what the other scripts wrote:
    qc/00_inventory.csv, derived/<city>/<year>/meta.json        (00, 01)
    splits/manifest.csv                                         (03)
    models/train_summary.json, models/train_log.csv             (04)
    predictions/metrics.csv, predictions/metrics_summary.json   (05)
    predictions/growth_summary.csv, road_age_summary.csv        (06)
    predictions/road_length_summary.csv                         (07)
    qc/*.png                                                    (all figures)
    run_history/run_NNN/   saved runs (made by run_history.py, which this script calls first)
    runs/<name>/           older hand-saved runs, listed in the "All runs" table
Anything missing is shown as "not run yet", so it works after any step.

Every finished run (a trained model + its evaluation) is kept in run_history/ and gets its own
page; a switcher at the top of the site moves between them. New runs are added, old ones are
never overwritten. Use 10_runs.py to name, annotate or delete runs.

The findings are computed from the numbers with fixed rules (printed next to each verdict).

Output:
    site/index.html          newest run (or the work in progress, if there is newer unsaved work)
    site/run-1.html, run-2.html, ...   one page per saved run
    site/now.html            work in progress (only while there is unsaved work)
    site/report_standalone.html  with --standalone: one file with images inside, to email or upload

Usage:
    python scripts/08_build_site.py
    python scripts/08_build_site.py --standalone            (newest run)
    python scripts/08_build_site.py --standalone --run 1    (a chosen run)
"""
from __future__ import annotations

from pathlib import Path
import argparse
import base64
import csv
import datetime as dt
import html
import json
import math
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
import run_history as H

# ----------------------------------------------------------------------------
# Text you may want to edit
# ----------------------------------------------------------------------------
PROJECT = {
    "title": "Historic road network evolution from satellite images",
    "id": "P147",
    "team": "Prachurjya Pratim Goswami (102401023) and Satyam Rao (102401029)",
    "mentor": "Dr. B. K. Bhavathrathan",
}
NEXT_STEPS = [
    "Re-export every year as a dry-season (Nov–Mar) median composite with the same Landsat product, and record the dates.",
    "Calibrate the threshold per year and measure the noise level with two 2025 scenes taken weeks apart.",
    "Add more training data: 2–3 dates per city, larger extents, and new cities until the learning curve flattens.",
    "Add 2014 imagery and 2014 OSM for 2–3 more held-out cities, so the back-in-time result does not rest on one city.",
    "Try 15 m pan-sharpened Landsat 8/9, and hand-trace a small 2014 ground truth for an honest past precision.",
]

SITE_DIR = C.DATASET_ROOT / "site"
RUNS_DIR = C.DATASET_ROOT / "runs"
DERIVED = C.DERIVED_DIR

# verdict rules (shown on the page next to each verdict)
RULE_SPACE = ("Supported if the unseen city's relaxed F1 is no more than 0.05 below the held-out blocks "
              "of the training cities and precision is at least 1.5× chance.")
RULE_TIME = "Supported if recall in every past year is within 0.10 of the latest-year recall of the same city."
RULE_GROWTH = ("Supported if detected road length rises every period and year-to-year churn is 5% or less; "
               "partly supported if it rises but churn is higher.")

# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------

def num(v):
    try:
        f = float(v)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return v


def read_csv(path) -> list[dict]:
    if not path or not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def read_json(path):
    if not path or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def mtime(path) -> str | None:
    if not path or not path.exists():
        return None
    return dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%d %b %Y, %H:%M")


def pretty(city) -> str:
    """bengaluru -> Bengaluru, naviMumbai -> Navi Mumbai, kamrupMetro -> Kamrup Metro"""
    import re
    return " ".join(w.capitalize() for w in re.sub(r"([a-z])([A-Z])", r"\1 \2", str(city)).split())


def yr(v) -> str:
    return str(int(v)) if isinstance(v, (int, float)) else str(v)


def load_all(view: dict) -> dict:
    """view: files / images / meta / counts of one saved run or of the work on disk (see run_history)."""
    F = view["files"]
    D = {}
    D["inventory"] = read_csv(F.get(H.F_INV))
    D["meta"] = {}
    for k, j in (view.get("meta") or {}).items():
        c, _, y = k.rpartition("/")
        if y.isdigit():
            D["meta"][(c, int(y))] = j
    D["counts"] = view.get("counts") or {}
    D["train"] = read_json(F.get(H.F_TRAIN))
    D["log"] = read_csv(F.get(H.F_LOG))
    D["metrics"] = read_csv(F.get(H.F_METRICS))
    D["summary"] = read_json(F.get(H.F_SUMMARY))
    D["growth"] = read_csv(F.get(H.F_GROWTH))
    D["age"] = read_csv(F.get(H.F_AGE))
    D["length"] = read_csv(F.get(H.F_LENGTH))
    D["images"] = view.get("images") or {}
    D["stamps"] = {
        "Inspection (00)": mtime(F.get(H.F_INV)),
        "Training (04)": mtime(F.get(H.F_TRAIN)),
        "Evaluation (05)": mtime(F.get(H.F_SUMMARY)),
        "Growth maps (06)": mtime(F.get(H.F_GROWTH)),
        "Road lines (07)": mtime(F.get(H.F_LENGTH)),
    }
    return D


def load_legacy() -> list[dict]:
    """Hand-saved runs in Dataset/runs/<name>/ (before run_history existed)."""
    out = []
    if RUNS_DIR.exists():
        for r in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
            out.append(dict(
                name=r.name,
                train=read_json(r / "models" / "train_summary.json"),
                summary=read_json(r / "predictions" / "metrics_summary.json"),
                note=(r / "note.txt").read_text(encoding="utf-8").strip() if (r / "note.txt").exists() else "",
            ))
    return out

# ----------------------------------------------------------------------------
# Findings (computed, with the rule shown on the page)
# ----------------------------------------------------------------------------

def pct(v, d=0):
    return "–" if v is None else f"{100 * v:.{d}f}%"


def f3(v):
    return "–" if v is None else f"{v:.3f}"


def test_cities(D) -> list[str]:
    s = D["summary"] or {}
    return list(s.get("test_cities") or C.TEST_CITIES)


def find_space(D) -> dict:
    s = D["summary"] or {}
    tc, tb, tr = s.get("test_city"), s.get("test_block"), s.get("train")
    if not tc:
        return dict(status="open", answer="Not tested yet. Run 05_eval.py with at least one city in TEST_CITIES.")
    cities = ", ".join(pretty(c) for c in test_cities(D))
    ratio = tc["precision"] / tc["road_share"] if tc.get("road_share") else None
    parts = [f"On {cities}, which the model never saw in training, it finds {pct(tc['recall'])} of the "
             f"OSM major-road pixels, and {pct(tc['relaxed_recall'])} within 30 m."]
    if ratio:
        parts.append(f"Where it marks a road it is right {pct(tc['precision'])} of the time, against "
                     f"{pct(tc['road_share'])} for marking every pixel ({ratio:.1f}× better).")
    status = "partly"
    if tb:
        gap = tc["relaxed_f1"] - tb["relaxed_f1"]
        if gap >= 0:
            parts.append(f"That is at least as good as on held-out areas of the training cities (relaxed F1 "
                         f"{f3(tc['relaxed_f1'])} vs {f3(tb['relaxed_f1'])}), so the model is not just "
                         f"memorising its training cities.")
        elif gap >= -0.05:
            parts.append(f"That is close to held-out areas of the training cities, {abs(gap):.3f} lower (relaxed F1 "
                         f"{f3(tc['relaxed_f1'])} vs {f3(tb['relaxed_f1'])}), so most of what the model learned "
                         f"carries over to a new city.")
        else:
            parts.append(f"That is below held-out areas of the training cities (relaxed F1 "
                         f"{f3(tc['relaxed_f1'])} vs {f3(tb['relaxed_f1'])}).")
        if ratio and ratio >= 1.5 and gap >= -0.05:
            status = "yes"
        elif not ratio or ratio < 1.2:
            status = "no"
    return dict(status=status, answer=" ".join(parts), ratio=ratio, tc=tc, tb=tb, tr=tr)


def ref_recall(D, city):
    rows = [r for r in D["metrics"] if r["city"] == city and r["role"] == "reference"]
    if not rows:
        return None, None
    pick = next((r for r in rows if r["split"] == "test_city"), rows[0])
    return pick, int(pick["year"])


def find_time(D) -> dict:
    past = [r for r in D["metrics"] if r["role"] == "past"]
    if not past:
        return dict(status="open", answer="Not tested yet. Add an older image (and its OSM) for a city and run 01 and 05.")
    by_city = {}
    for r in past:
        by_city.setdefault(r["city"], []).append(r)
    texts, ok_all, worst_drop, series = [], True, 0.0, {}
    for city, rows in by_city.items():
        ref, ry = ref_recall(D, city)
        rows = sorted(rows, key=lambda r: r["year"])
        if ref is None:
            continue
        drops = [ref["recall"] - r["recall"] for r in rows]
        worst_drop = max(worst_drop, max(drops))
        ok_all &= max(drops) <= 0.10
        first = rows[0]
        texts.append(f"In {pretty(city)} {yr(first['year'])} the model finds {pct(first['recall'])} of the major "
                     f"roads that OSM had then ({pct(first['relaxed_recall'])} within 30 m), against "
                     f"{pct(ref['recall'])} in {ry}.")
        series[city] = rows + [ref]
        if city not in test_cities(D):
            texts.append(f"{pretty(city)} {ry} was used in training, so these past-year scores are optimistic.")
    status = "yes" if ok_all else ("partly" if worst_drop <= 0.20 else "no")
    if len(series) == 1:
        texts.append("This rests on one city so far.")
    texts.append("Old OSM misses roads that exist in the image, so past precision is pessimistic; recall is the fair measure.")
    return dict(status=status, answer=" ".join(texts), series=series)


def find_growth(D) -> dict:
    L = D["length"]
    cities = sorted({r["city"] for r in L})
    multi = [c for c in cities if len([r for r in L if r["city"] == c]) > 1]
    if not multi:
        return dict(status="open", answer="Not tested yet. Needs a city with images from several years, then 06 and 07.")
    city = next((c for c in multi if c in test_cities(D)), multi[0])
    rows = sorted([r for r in L if r["city"] == city], key=lambda r: r["year"])
    km = [r["pred_km"] for r in rows]
    rising = all(b > a for a, b in zip(km, km[1:]))
    change = (km[-1] - km[0]) / km[0] if km[0] else None
    g = [r for r in D["growth"] if r["city"] == city and r.get("churn_pct") not in (None, "")]
    churn = sum(r["churn_pct"] for r in g) / len(g) if g else None
    age = [r for r in D["age"] if r["city"] == city]
    flicker = next((r["km"] for r in age if str(r["first_detected"]).startswith("flicker")), None)
    parts = [f"Detected road length in {pretty(city)} goes from {km[0]:.0f} km in {yr(rows[0]['year'])} to "
             f"{km[-1]:.0f} km in {yr(rows[-1]['year'])} ({'+' if change >= 0 else ''}{100 * change:.0f}%)"
             + (", rising in every period." if rising else ", but not in every period.")]
    if churn is not None:
        parts.append(f"Between consecutive images {churn:.1f}% of the network appears or disappears on average"
                     + (f", and {flicker:.0f} km flickers in and out" if flicker else "")
                     + ", so the size of the growth and which segments are new are not yet reliable." if churn > 5
                     else f"Between consecutive images only {churn:.1f}% of the network changes on average.")
    rec = [r for r in D["metrics"] if r["city"] == city and r["split"] in ("test_city", "test_block", "train", "val")]
    by_year = {}
    for r in rec:
        by_year.setdefault(int(r["year"]), r["recall"])
    ys = sorted(by_year)
    if len(ys) > 1 and by_year[ys[-1]] - by_year[ys[0]] > 0.05:
        parts.append(f"Recall also rises from {pct(by_year[ys[0]])} to {pct(by_year[ys[-1]])} with image year, "
                     f"so part of the rise may come from the model seeing newer images better.")
    status = "yes" if rising and churn is not None and churn <= 5 else ("partly" if rising else "no")
    return dict(status=status, answer=" ".join(parts), city=city, rows=rows, churn=churn, flicker=flicker)

# ----------------------------------------------------------------------------
# SVG charts (no JavaScript library needed)
# ----------------------------------------------------------------------------

def e(s) -> str:
    return html.escape(str(s), quote=True)


def nice_ticks(lo, hi, n=4):
    span = hi - lo or 1
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.floor(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def line_chart(xs, series, y_lo=None, y_hi=None, fmt="{:.2f}", y_title="", h=260, marker_x=None, marker_label="",
               W=640, R=150):
    """series: list of dict(name, values, cls, dashed=False). xs: category labels."""
    L, T, B = 52, 30 if y_title else 18, 34
    vals = [v for s in series for v in s["values"] if v is not None]
    if not vals:
        return '<p class="empty">No data yet.</p>'
    lo = min(vals) if y_lo is None else y_lo
    hi = max(vals) if y_hi is None else y_hi
    if hi == lo:
        hi = lo + 1
    ticks = nice_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    pw, ph = W - L - R, h - T - B
    n = len(xs)
    X = (lambda i: L + pw / 2) if n == 1 else (lambda i: L + i * pw / (n - 1))
    Y = lambda v: T + ph - (v - lo) / (hi - lo) * ph
    o = [f'<svg viewBox="0 0 {W} {h}" class="chart" role="img" aria-label="{e(y_title)}">']
    for t in ticks:
        o.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
                 f'<text class="tick" x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{e(fmt.format(t))}</text>')
    step = max(1, math.ceil(n / 12))
    for i, x in enumerate(xs):
        if i == n - 1 or (i % step == 0 and n - 1 - i >= step * 0.6):
            o.append(f'<text class="tick" x="{X(i):.1f}" y="{T + ph + 22}" text-anchor="middle">{e(x)}</text>')
    if marker_x is not None and marker_x in xs:
        mx = X(xs.index(marker_x))
        o.append(f'<line class="marker" x1="{mx:.1f}" x2="{mx:.1f}" y1="{T}" y2="{T + ph}"/>'
                 f'<text class="tick strong" x="{mx + 6:.1f}" y="{T - 6}">{e(marker_label)}</text>')
    label_ys = []
    for s in series:
        pts = [(X(i), Y(v), xs[i], v) for i, v in enumerate(s["values"]) if v is not None]
        if not pts:
            continue
        d = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y, _, _) in enumerate(pts))
        dash = ' stroke-dasharray="6 5"' if s.get("dashed") else ""
        o.append(f'<path class="line {s["cls"]}" d="{d}"{dash}/>')
        if len(pts) <= 16:
            for x, y, xl, v in pts:
                o.append(f'<circle class="dot {s["cls"]}" cx="{x:.1f}" cy="{y:.1f}" r="4.5" '
                         f'data-tip="{e(s["name"])} · {e(xl)}: {e(fmt.format(v))}"/>')
        else:
            for x, y, xl, v in pts:
                o.append(f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="7" '
                         f'data-tip="{e(s["name"])} · {e(xl)}: {e(fmt.format(v))}"/>')
        lx, ly = pts[-1][0], pts[-1][1]
        for prev in label_ys:
            if abs(ly - prev) < 16:
                ly = prev + 16 if ly >= prev else prev - 16
        label_ys.append(ly)
        o.append(f'<text class="dlabel" x="{lx + 10:.1f}" y="{ly + 4:.1f}">{e(s["name"])}</text>')
    if y_title:
        o.append(f'<text class="axis-title" x="{L - 44}" y="12">{e(y_title)}</text>')
    o.append("</svg>")
    legend = ""
    if len(series) > 1:
        legend = '<div class="legend">' + "".join(
            f'<span><i class="sw {s["cls"]}{" dashed" if s.get("dashed") else ""}"></i>{e(s["name"])}</span>'
            for s in series) + "</div>"
    return legend + "".join(o)


def bar_chart(rows, fmt="{:.2f}", ref=None, ref_label="", hi=None):
    """rows: list of dict(label, value, tip, cls). Horizontal bars, sorted as given."""
    rows = [r for r in rows if r["value"] is not None]
    if not rows:
        return '<p class="empty">No data yet.</p>'
    W, L, R, rh = 640, 168, 70, 28
    h = len(rows) * rh + 34
    hi = hi or max(max(r["value"] for r in rows), ref or 0) * 1.08 or 1
    pw = W - L - R
    X = lambda v: L + v / hi * pw
    o = [f'<svg viewBox="0 0 {W} {h}" class="chart" role="img">']
    for t in nice_ticks(0, hi):
        if t <= hi:
            o.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="4" y2="{h - 26}"/>'
                     f'<text class="tick" x="{X(t):.1f}" y="{h - 8}" text-anchor="middle">{e(fmt.format(t))}</text>')
    for i, r in enumerate(rows):
        y = 6 + i * rh
        w = max(X(r["value"]) - L, 2)
        o.append(f'<text class="tick ylab" x="{L - 10}" y="{y + 15}" text-anchor="end">{e(r["label"])}</text>'
                 f'<path class="bar {r.get("cls", "s1")}" d="M{L},{y + 4} h{w - 4:.1f} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 h-{w - 4:.1f} z" '
                 f'data-tip="{e(r.get("tip", r["label"]))}"/>'
                 f'<text class="vlabel" x="{L + w + 6:.1f}" y="{y + 15}">{e(fmt.format(r["value"]))}</text>')
    if ref is not None:
        o.append(f'<line class="marker" x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="0" y2="{h - 26}"/>'
                 f'<text class="tick strong" x="{X(ref) + 5:.1f}" y="{h - 30}">{e(ref_label)}</text>')
    o.append("</svg>")
    return "".join(o)

# ----------------------------------------------------------------------------
# HTML pieces
# ----------------------------------------------------------------------------

STATUS = {
    "yes": ("Supported", "✓", "good"),
    "partly": ("Partly supported", "◐", "warn"),
    "no": ("Not supported", "✕", "bad"),
    "open": ("Not tested yet", "…", "open"),
}


def chip(status):
    label, icon, cls = STATUS[status]
    return f'<span class="verdict {cls}"><span aria-hidden="true">{icon}</span>{label}</span>'


def table(headers, rows, num_cols=(), caption=""):
    if not rows:
        return '<p class="empty">No data yet.</p>'
    h = "".join(f'<th{" class=n" if i in num_cols else ""}>{e(x)}</th>' for i, x in enumerate(headers))
    b = "".join("<tr>" + "".join(f'<td{" class=n" if i in num_cols else ""}>{c}</td>' for i, c in enumerate(r)) + "</tr>"
                for r in rows)
    cap = f"<caption>{e(caption)}</caption>" if caption else ""
    return f'<div class="tablewrap"><table>{cap}<thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


class Images:
    """Copies qc PNGs into site/img (or inlines them) and returns <img> tags."""

    def __init__(self, standalone: bool):
        self.standalone = standalone
        self.dir = SITE_DIR / "img"
        if not standalone:
            self.dir.mkdir(parents=True, exist_ok=True)

    def src(self, path: Path) -> str | None:
        if not path.exists():
            return None
        if self.standalone:
            return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        dst = self.dir / path.name
        if not dst.exists() or dst.stat().st_mtime < path.stat().st_mtime:
            shutil.copy2(path, dst)
        return f"img/{path.name}?v={int(path.stat().st_mtime)}"

    def figure(self, images: dict, name: str, caption: str, wide=False, lazy=False) -> str:
        path = images.get(name)
        s = self.src(path) if path else None
        if not s:
            return f'<p class="empty">{e(name)} not created yet.</p>'
        lazy_attr = ' loading="lazy"' if lazy else ""
        return (f'<figure class="{"wide" if wide else ""}"><button class="zoom" type="button" aria-label="Enlarge: {e(caption)}">'
                f'<img src="{s}" alt="{e(caption)}"{lazy_attr}></button><figcaption>{e(caption)}</figcaption></figure>')


# ----------------------------------------------------------------------------
# Diagrams (inline SVG / HTML, coloured by the same CSS variables as the charts)
# ----------------------------------------------------------------------------

def diagram_records() -> str:
    """What exists for the past: images since 1984, OSM since 2004."""
    x0, x1, y0, y1 = 190, 700, 1980, 2026
    X = lambda y: x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    o = ['<svg viewBox="0 0 720 200" class="chart dg" role="img" aria-label="Timeline: Landsat 30 m images from 1984, '
         'free from 2008; OpenStreetMap from 2004; years used in this project 2014, 2018, 2022, 2025">']
    for t in (1985, 1995, 2005, 2015, 2025):
        o.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="14" y2="166"/>'
                 f'<text class="tick" x="{X(t):.1f}" y="186" text-anchor="middle">{t}</text>')
    # Landsat
    o.append(f'<text class="dlabel" x="0" y="44">Landsat images, 30 m</text>'
             f'<rect class="fill-s1" x="{X(1984):.1f}" y="30" width="{X(2026) - X(1984):.1f}" height="18" rx="4"/>'
             f'<text class="tick" x="{X(1984):.1f}" y="22">1984</text>'
             f'<line class="marker" x1="{X(2008):.1f}" x2="{X(2008):.1f}" y1="26" y2="52"/>'
             f'<text class="tick strong" x="{X(2008) + 6:.1f}" y="22">archive free from 2008</text>')
    # OSM
    o.append(f'<defs><linearGradient id="osmfade" x1="0" x2="1"><stop offset="0" stop-color="var(--s2)" stop-opacity=".15"/>'
             f'<stop offset="1" stop-color="var(--s2)" stop-opacity="1"/></linearGradient></defs>'
             f'<text class="dlabel" x="0" y="96">OpenStreetMap</text>'
             f'<rect x="{X(2004):.1f}" y="82" width="{X(2026) - X(2004):.1f}" height="18" rx="4" fill="url(#osmfade)"/>'
             f'<text class="tick" x="{X(2004):.1f}" y="74">2004</text>'
             f'<text class="tick" x="{X(2004) - 8:.1f}" y="96" text-anchor="end">detail grows as volunteers map</text>')
    # our years
    o.append('<text class="dlabel" x="0" y="146">Years used here</text>')
    for t in (2014, 2018, 2022, 2025):
        o.append(f'<circle class="dot s1" cx="{X(t):.1f}" cy="141" r="6"/>'
                 f'<text class="tick" x="{X(t):.1f}" y="{126 if t != 2025 else 162}" text-anchor="middle">{t}</text>')
    o.append('</svg>')
    return "".join(o)


def diagram_osm_model() -> str:
    """Nodes, a way with tags, a closed way."""
    way = [(40, 200), (120, 160), (210, 150), (300, 96), (360, 60)]
    o = ['<svg viewBox="0 0 680 250" class="chart dg" role="img" aria-label="A road is a way: an ordered list of nodes '
         'with tags. A building is a closed way.">']
    d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(way))
    o.append(f'<path class="road" d="{d}"/>')
    for i, (x, y) in enumerate(way):
        o.append(f'<circle class="node" cx="{x}" cy="{y}" r="6"/>'
                 f'<text class="tick" x="{x + (10 if i != 4 else -10)}" y="{y + 20}" text-anchor="{"start" if i != 4 else "end"}">n{i + 1}</text>')
    o.append('<path class="callout" d="M120,160 L120,224"/><text class="tick strong" x="126" y="238">node: id, latitude, longitude</text>')
    o.append('<rect class="tagbox" x="390" y="22" width="250" height="96" rx="6"/>'
             '<text class="dlabel" x="404" y="46">way 1001 = [n1, n2, n3, n4, n5]</text>'
             '<text class="mono" x="404" y="70">highway = primary</text>'
             '<text class="mono" x="404" y="90">lanes = 4</text>'
             '<text class="mono" x="404" y="110">oneway = no</text>'
             '<path class="callout" d="M360,60 L390,60"/>')
    sq = [(450, 160), (560, 160), (560, 226), (450, 226)]
    d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(sq)) + " Z"
    o.append(f'<path class="area" d="{d}"/>')
    for x, y in sq:
        o.append(f'<circle class="node" cx="{x}" cy="{y}" r="5"/>')
    o.append('<text class="tick" x="505" y="198" text-anchor="middle">building = yes</text>'
             '<text class="tick strong" x="580" y="196">closed way</text><text class="tick strong" x="580" y="212">= an area</text>')
    o.append('</svg>')
    return "".join(o)


def diagram_history() -> str:
    """One road's versions, and what two dated snapshots see."""
    x0, x1, y0, y1 = 120, 690, 2010, 2025
    X = lambda y: x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    o = ['<svg viewBox="0 0 700 214" class="chart dg" role="img" aria-label="Example: a road mapped as a track in 2011, '
         're-tagged secondary in 2016 and extended in 2020. A 2014 snapshot sees a track, a 2018 snapshot sees a secondary road.">']
    for t in range(2010, 2026, 5):
        o.append(f'<text class="tick" x="{X(t):.1f}" y="206" text-anchor="middle">{t}</text>')
    o.append(f'<line class="grid" x1="{x0}" x2="{x1}" y1="188" y2="188"/>')
    bars = [(2011, 2016, "v1  highway = track", "s0", 46), (2016, 2020, "v2  highway = secondary", "s1", 92),
            (2020, 2025, "v3  secondary, extended", "s1", 138)]
    o.append('<text class="dlabel" x="0" y="20">One road in OSM (example)</text>')
    for a, b, lab, cls, y in bars:
        o.append(f'<rect class="fill-{cls}" x="{X(a):.1f}" y="{y}" width="{X(b) - X(a) - 2:.1f}" height="20" rx="4"/>'
                 f'<text class="tick strong" x="{X(a):.1f}" y="{y - 6}">{e(lab)}</text>')
    for t, txt in ((2014, "2014 snapshot: a track (minor, ignored)"), (2018, "2018 snapshot: a secondary road (target)")):
        o.append(f'<line class="marker" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="30" y2="188"/>'
                 f'<circle class="dot s2" cx="{X(t):.1f}" cy="188" r="5"/>')
    o.append(f'<text class="tick" x="{X(2014) - 6:.1f}" y="176" text-anchor="end">2014 sees a track</text>'
             f'<text class="tick" x="{X(2018) + 6:.1f}" y="176">2018 sees a secondary road</text>')
    o.append('</svg>')
    return "".join(o)


def diagram_network() -> str:
    """Ways that share a node form a junction; a flyover does not. Split at junctions -> graph."""
    o = ['<svg viewBox="0 0 720 270" class="chart dg" role="img" aria-label="Left: three mapped ways; two share a node '
         '(a junction), a flyover crosses without a shared node. Right: the network graph with vertices at junctions and '
         'ends and edges between them.">']
    o.append('<text class="dlabel" x="0" y="16">What is mapped</text><text class="dlabel" x="400" y="16">The network built from it</text>')
    # left: way A (horizontal), way B (vertical, shares node J), way C flyover (no shared node)
    o.append('<path class="road" d="M20,140 L95,140 L170,140 L320,140"/>'
             '<path class="road" d="M95,36 L95,90 L95,140 L95,250"/>'
             '<path class="road bridge-casing" d="M200,36 L290,250"/><path class="road" d="M200,36 L290,250"/>')
    for x, y in ((20, 140), (170, 140), (320, 140), (95, 36), (95, 90), (95, 250), (200, 36), (290, 250)):
        o.append(f'<circle class="node" cx="{x}" cy="{y}" r="5"/>')
    o.append('<circle class="node junction" cx="95" cy="140" r="8"/>'
             '<text class="tick strong" x="104" y="166">shared node = junction</text>'
             '<text class="tick" x="24" y="160">way A</text><text class="tick" x="102" y="244">way B</text>'
             '<text class="tick" x="270" y="226" text-anchor="end">way C</text>'
             '<text class="tick strong" x="226" y="52">flyover: crosses way A,</text>'
             '<text class="tick strong" x="232" y="68">no shared node</text>')
    o.append('<path class="arrow" d="M338,140 L384,140"/><path class="arrowhead" d="M384,140 l-9,-5 v10 z"/>')
    # right: graph
    V = {"a": (420, 140), "J": (495, 140), "b": (700, 140), "n": (495, 36), "s": (495, 250), "c1": (600, 36), "c2": (690, 250)}
    E = [("a", "J"), ("J", "b"), ("n", "J"), ("J", "s")]
    for u, v in E:
        (x1_, y1_), (x2_, y2_) = V[u], V[v]
        o.append(f'<line class="edge" x1="{x1_}" y1="{y1_}" x2="{x2_}" y2="{y2_}"/>')
    o.append(f'<line class="edge bridge-casing" x1="600" y1="36" x2="690" y2="250"/><line class="edge" x1="600" y1="36" x2="690" y2="250"/>')
    for k, (x, y) in V.items():
        o.append(f'<circle class="vertex{" junction" if k == "J" else ""}" cx="{x}" cy="{y}" r="{8 if k == "J" else 6}"/>')
    o.append('<text class="tick strong" x="505" y="130">vertex</text>'
             '<text class="tick" x="505" y="162">edge = a link:</text>'
             '<text class="tick" x="505" y="178">length, one-way or not</text>'
             '<text class="tick" x="505" y="240">dead ends are vertices too</text>')
    o.append('</svg>')
    return "".join(o)


def diagram_pixels(buffer_m: float) -> str:
    """A target road burned 2 x buffer wide on 30 m pixels, and a minor street burned on its centre-line only."""
    cell, nx, ny = 30, 12, 6
    ax, ay, bx, by = 0, 160, 360, 30        # target road centre-line (metres = SVG units)
    mx = 8 * cell + 15                      # minor street: vertical line through column 8

    def dist(px, py):
        vx, vy = bx - ax, by - ay
        t = max(0, min(1, ((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy)))
        return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

    o = [f'<svg viewBox="-4 -4 {nx * cell + 250} {ny * cell + 30}" class="chart dg" role="img" aria-label="Label grid: '
         f'pixels within {buffer_m:g} m of a major road are road, pixels on a minor street are ignored, the rest background.">']
    for i in range(nx):
        for j in range(ny):
            cx, cy = i * cell + cell / 2, j * cell + cell / 2
            cls = "px-bg"
            if dist(cx, cy) <= buffer_m:
                cls = "px-road"
            elif i == 8:
                cls = "px-ign"
            o.append(f'<rect class="{cls}" x="{i * cell}" y="{j * cell}" width="{cell}" height="{cell}"/>')
    o.append(f'<line class="cl" x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}"/><line class="cl thin" x1="{mx}" y1="0" x2="{mx}" y2="{ny * cell}"/>')
    lx = nx * cell + 20
    o.append(f'<rect class="px-road" x="{lx}" y="10" width="18" height="18"/><text class="tick" x="{lx + 26}" y="24">1 road ({2 * buffer_m:g} m band)</text>'
             f'<rect class="px-ign" x="{lx}" y="44" width="18" height="18"/><text class="tick" x="{lx + 26}" y="58">2 ignored (minor street)</text>'
             f'<rect class="px-bg" x="{lx}" y="78" width="18" height="18"/><text class="tick" x="{lx + 26}" y="92">0 background</text>'
             f'<text class="tick" x="{lx}" y="126">255 = outside the city</text>'
             f'<text class="tick" x="{lx}" y="142">boundary (not shown)</text>'
             f'<text class="tick" x="0" y="{ny * cell + 20}">one square = one 30 m pixel; lines = OSM centre-lines</text>')
    o.append('</svg>')
    return "".join(o)


def flow(steps) -> str:
    """Ordered boxes with arrows; steps = [(title, text)]."""
    return '<ol class="flow">' + "".join(f"<li><strong>{e(a)}</strong><span>{e(b)}</span></li>" for a, b in steps) + "</ol>"


def hierarchy(target_level: str) -> str:
    arterial = ["motorway", "trunk", "primary", "secondary"]
    tert = ["tertiary"]
    minor = ["unclassified", "residential", "living_street", "service", "road", "track"]
    target = arterial + (tert if target_level == "tertiary" else [])
    ignored = ([] if target_level == "tertiary" else tert) + minor
    chips = lambda xs, cls: "".join(f'<li class="{cls}"><code>highway={e(x)}</code></li>' for x in xs)
    return ('<div class="ladder"><div><h4>Target: learned and scored as road</h4><ul class="hw">' + chips(target, "t") +
            '</ul><p class="note">with their <code>_link</code> ramps, e.g. <code>motorway_link</code></p></div>'
            '<div><h4>Ignored: neither road nor background</h4><ul class="hw">' + chips(ignored, "i") +
            '</ul><p class="note">mostly narrower than one 30 m pixel</p></div></div>')


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------

def describe(T: dict, S: dict) -> str:
    """One line on what a run was: training cities, road classes, unseen city."""
    if not T:
        return ""
    bits = [f"{len(T.get('train_cities', []))} training cities",
            f"roads motorway to {T.get('target_level', 'tertiary')}"]
    if S and S.get("test_cities"):
        bits.append("unseen city " + ", ".join(pretty(c) for c in S["test_cities"]))
    if T.get("best_epoch") is not None:
        bits.append(f"epoch {T['best_epoch']} kept")
    return ", ".join(bits)


def when(iso: str) -> str:
    try:
        return dt.datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return str(iso)


def build_page(view: dict, ctx: dict, IMG) -> str:
    D = load_all(view)
    standalone = ctx["standalone"]
    space, time_, growth = find_space(D), find_time(D), find_growth(D)
    tcs = test_cities(D)
    T = D["train"] or {}
    S = D["summary"] or {}
    imgs = D["images"]
    now = dt.datetime.now().strftime("%d %b %Y, %H:%M")
    run = view.get("run")

    # ---------- which run this page shows ----------
    if run:
        hist = ctx["history"]
        idx = next(i for i, h in enumerate(hist) if h["run"]["number"] == run["number"])
        lines = [f'<strong>{e(run["label"])}</strong>, saved {e(when(run["created"]))}'
                 + (f' (completed {e(when(run["updated"]))})' if run["updated"][:16] != run["created"][:16] else "") + "."]
        desc = describe(T, S)
        if desc:
            lines.append(e(desc[0].upper() + desc[1:]) + ".")
        same = next((h for h in hist[:idx] if h["run"].get("model_key") == run.get("model_key")), None)
        if same:
            lines.append(f'Same trained model as {e(same["run"]["label"])}, evaluated again.')
        if run.get("note"):
            lines.append(e(run["note"]))
        prev = hist[idx - 1] if idx > 0 else None
        if prev and (prev["summary"] or {}).get("test_city") and S.get("test_city"):
            a, b = prev["summary"]["test_city"], S["test_city"]
            diff = f'{b["relaxed_f1"] - a["relaxed_f1"]:+.3f}'
            cmp_ = (f'Compared with {e(prev["run"]["label"])}: unseen-city relaxed F1 {f3(a["relaxed_f1"])} → '
                    f'{f3(b["relaxed_f1"])} ({diff}), recall {f3(a["recall"])} → {f3(b["recall"])}.')
            if sorted(prev["summary"].get("test_cities", [])) != sorted(S.get("test_cities", [])):
                cmp_ += " The unseen city is different, so this is not a like-for-like comparison."
            lines.append(cmp_)
        banner = '<div class="banner">' + " ".join(lines) + "</div>"
    else:
        nxt = (max((h["run"]["number"] for h in ctx["history"]), default=0) + 1)
        if view.get("training"):
            msg = (f"Training is running: {len(D['log'])} epochs logged so far. The curves below update as it goes. "
                   f"When 05_eval.py has scored the new model, these results are saved as Run {nxt}.")
        elif view.get("complete"):
            msg = "These results are on disk but not saved as a run (the run was deleted). Use 10_runs.py save --force to keep them."
        elif T and not S:
            msg = f"A new model is trained but not evaluated yet. After 05_eval.py these results are saved as Run {nxt}."
        else:
            msg = f"Work in progress: what is on disk now. It is saved as Run {nxt} once a model is trained and evaluated."
        banner = f'<div class="banner live-b"><strong>Not saved yet.</strong> {e(msg)}</div>'

    # ---------- verdicts ----------
    questions = [
        ("space", "Does it work on a city it has never seen?", space, RULE_SPACE),
        ("time", "Does it still find roads in images from 10 years ago?", time_, RULE_TIME),
        ("growth", "Can it show how the road network grew?", growth, RULE_GROWTH),
    ]
    q_html = "".join(
        f'<article class="q q-{q[2]["status"]}"><h3>{e(q[1])}</h3>{chip(q[2]["status"])}'
        f'<p>{e(q[2]["answer"])}</p><p class="rule">{e(q[3])}</p>'
        f'<a class="more" href="#{"space" if q[0] == "space" else "time"}">See the evidence</a></article>'
        for q in questions)
    stamps = "".join(f"<li><span>{e(k)}</span><span>{e(v or 'not run yet')}</span></li>" for k, v in D["stamps"].items())

    # ---------- data ----------
    counts = D["counts"]
    data_rows = []
    for r in D["inventory"]:
        city, year = r["city"], int(r["year"])
        m = D["meta"].get((city, year), {})
        c = counts.get(city, {})
        role = ("unseen test city" if city in tcs else
                ", ".join(f"{c.get(k, 0)} {k.replace('_', ' ')}" for k in ("train", "val", "test_block") if c.get(k))
                or "training city")
        if r.get("role") == "past":
            role = "past year (predicted only)"
        lab = str(r.get("labels") or "")
        data_rows.append([e(pretty(city)), yr(year), f'{r["pixel_m"]:.1f}' if isinstance(r.get("pixel_m"), float) else "–",
                          f'{r["valid_pct"]:.0f}%' if isinstance(r.get("valid_pct"), float) else "–",
                          f'{m["road_pct"]:.1f}%' if "road_pct" in m else "–",
                          f'{m["ignored_pct"]:.1f}%' if "ignored_pct" in m else "–",
                          e(lab.split(":", 1)[-1].strip()), e(role)])
    n_cities = len({r["city"] for r in D["inventory"]})
    buffer_m = float(T.get("buffer_m") or C.ROAD_BUFFER_M)
    target_level = T.get("target_level") or C.TARGET_LEVEL

    # ---------- training ----------
    log = D["log"]
    if log:
        ep = [yr(r["epoch"]) for r in log]
        best = yr(T.get("best_epoch")) if T.get("best_epoch") is not None else None
        loss_chart = line_chart(ep, [dict(name="Validation", values=[r["val_loss"] for r in log], cls="s1"),
                                     dict(name="Training", values=[r["train_loss"] for r in log], cls="s0", dashed=True)],
                                fmt="{:.2f}", y_title="Loss", marker_x=best, marker_label="kept", W=440, R=86)
        iou_chart = line_chart(ep, [dict(name="Validation", values=[r["val_iou"] for r in log], cls="s1")],
                               fmt="{:.2f}", y_title="Validation IoU", marker_x=best, marker_label="kept", W=440, R=86)
    else:
        loss_chart = iou_chart = '<p class="empty">Run 04_train.py to see training curves.</p>'
    train_facts = ""
    if T:
        train_facts = (f'<dl class="facts"><div><dt>Training chips</dt><dd>{T.get("train_chips")}</dd></div>'
                       f'<div><dt>Validation chips</dt><dd>{T.get("val_chips")}</dd></div>'
                       f'<div><dt>Training cities</dt><dd>{len(T.get("train_cities", []))}</dd></div>'
                       f'<div><dt>Model</dt><dd>U-Net, {e(T.get("encoder"))}</dd></div>'
                       f'<div><dt>Epoch kept</dt><dd>{T.get("best_epoch")}</dd></div>'
                       f'<div><dt>Threshold</dt><dd>{T.get("best_threshold")}</dd></div></dl>')

    # ---------- unseen city ----------
    split_rows = []
    for key, name in (("test_city", "Unseen city"), ("test_block", "Held-out blocks"), ("val", "Validation blocks"), ("train", "Training blocks")):
        v = S.get(key)
        if v:
            split_rows.append([e(name), f3(v["iou"]), f3(v["precision"]), f3(v.get("road_share")),
                               f3(v["recall"]), f3(v["relaxed_recall"]), f3(v["relaxed_f1"])])
    city_bars = []
    for r in D["metrics"]:
        if r["role"] == "reference" and r["split"] in ("test_city", "test_block"):
            unseen = r["split"] == "test_city"
            city_bars.append(dict(label=f'{pretty(r["city"])}{" (unseen)" if unseen else ""}', value=r["relaxed_f1"],
                                  cls="s1" if unseen else "s0",
                                  tip=f'{pretty(r["city"])} {yr(r["year"])}: relaxed F1 {r["relaxed_f1"]:.3f}, '
                                      f'recall {r["recall"]:.3f}, IoU {r["iou"]:.3f}'))
    city_bars.sort(key=lambda r: -r["value"])
    pooled_tb = (S.get("test_block") or {}).get("relaxed_f1")
    city_chart = bar_chart(city_bars, fmt="{:.2f}", ref=pooled_tb, ref_label="all held-out blocks", hi=1.0)
    weak = [b for b in city_bars if b["cls"] == "s0"]
    weak_txt = ""
    if len(weak) >= 2:
        weak_txt = (f"Best held-out city: {weak[0]['label']} ({weak[0]['value']:.2f}); weakest: {weak[-1]['label']} "
                    f"({weak[-1]['value']:.2f}). Weak cities usually have sparse OSM, so real roads are labelled as background there.")
    ref_years = {}
    for c in tcs:
        ys = [int(r["year"]) for r in D["metrics"] if r["city"] == c and r["role"] == "reference"]
        if ys:
            ref_years[c] = max(ys)
    space_figs = "".join(IMG.figure(imgs, f"05_{c}_{y}_zoom.png",
                                    f"{pretty(c)} {y}: image, OSM label, predicted heatmap, and green found / red false alarm / blue missed",
                                    wide=True) for c, y in ref_years.items())

    # ---------- back in time ----------
    time_html = '<p class="empty">Add older images and run 05, 06 and 07 to fill this section.</p>'
    if time_.get("series"):
        blocks = []
        for city, rows in time_["series"].items():
            xs = [yr(r["year"]) for r in rows]
            blocks.append(f'<h3 class="sub">{e(pretty(city))}: share of that year\'s OSM roads found</h3>' + line_chart(
                xs, [dict(name="Within 30 m", values=[r["relaxed_recall"] for r in rows], cls="s1"),
                     dict(name="Exact pixel", values=[r["recall"] for r in rows], cls="s1", dashed=True)],
                y_lo=0, y_hi=1, fmt="{:.0%}"))
        time_html = "".join(blocks)
    km_html = ""
    if growth.get("rows"):
        rows = growth["rows"]
        xs = [yr(r["year"]) for r in rows]
        km_html = (f'<h3 class="sub">{e(pretty(growth["city"]))}: road centre-line length</h3>' + line_chart(
            xs, [dict(name="Detected by model", values=[r["pred_km"] for r in rows], cls="s1"),
                 dict(name="Mapped in OSM", values=[r.get("osm_km") for r in rows], cls="s2")],
            y_lo=0, fmt="{:,.0f}", y_title="km") +
            '<p class="note">OSM length falls between some snapshots because roads were re-tagged, so old OSM alone is not a consistent record of growth.</p>')
        g = [r for r in D["growth"] if r["city"] == growth["city"]]
        if g:
            km_html += table(["Year", "Centre-line km (06)", "New km", "Lost km", "Churn", "OSM roads found"],
                             [[yr(r["year"]), f'{r["centreline_km"]:,.0f}',
                               f'{r["tol_new_km"]:,.0f}' if r.get("tol_new_km") not in (None, "") else "–",
                               f'{r["tol_lost_km"]:,.0f}' if r.get("tol_lost_km") not in (None, "") else "–",
                               f'{r["churn_pct"]:.1f}%' if r.get("churn_pct") not in (None, "") else "–",
                               f'{r["osm_found_pct"]:.1f}%' if r.get("osm_found_pct") not in (None, "") else "–"] for r in g],
                             num_cols=(1, 2, 3, 4, 5),
                             caption="Change is counted on centre-lines with a 30 m tolerance. Lost km should be near zero for a real city; what is there is noise.")
        age = [r for r in D["age"] if r["city"] == growth["city"]]
        if age:
            bars = [dict(label=str(r["first_detected"]).replace(" (noise)", ""), value=r["km"],
                         cls="s0" if str(r["first_detected"]).startswith("flicker") else "s1",
                         tip=f'{r["first_detected"]}: {r["km"]:,.0f} km') for r in age]
            km_html += (f'<h3 class="sub">Today\'s roads by the first year they were detected</h3>'
                        + bar_chart(bars, fmt="{:,.0f}") +
                        '<p class="note">Grey "flicker" is road seen in the first year, missed in a later one, and seen again: noise. While it is as large as the new-road bars, the age of individual roads is not reliable.</p>')
    timeline_figs = "".join(IMG.figure(imgs, n, f"{pretty(n.split('_')[1])}: images and heatmaps per year, first year detected, and new/lost roads", wide=True)
                            for n in sorted(imgs) if n.startswith("06_") and n.endswith("_timeline.png"))

    # ---------- all runs ----------
    def run_cells(train, summ):
        summ = summ or {}
        tc, tb = summ.get("test_city") or {}, summ.get("test_block") or {}
        ratio = (tc["precision"] / tc["road_share"]) if tc.get("road_share") else None
        tcn = ", ".join(pretty(c) for c in summ.get("test_cities", [])) or "–"
        return [str(len(train.get("train_cities", []))) if train else "–",
                e(train.get("target_level", "tertiary")) if train else "–", e(tcn),
                f3(tc.get("recall")), f3(tc.get("relaxed_f1")), f"{ratio:.1f}×" if ratio else "–",
                f3(tb.get("relaxed_f1"))]
    run_rows = []
    for h in ctx["history"]:
        r = h["run"]
        here = run and r["number"] == run["number"]
        link = (f'<strong>{e(r["label"])}</strong>' if standalone or here else
                f'<a href="{h["page"]}"><strong>{e(r["label"])}</strong></a>')
        nm = link + (' <span class="tag">this page</span>' if here else "")
        nm += f'<br><span class="muted">{e(when(r["created"]))}</span>'
        if r.get("note"):
            nm += f'<br><span class="muted">{e(r["note"])}</span>'
        run_rows.append([nm] + run_cells(h["train"], h["summary"]))
    for r in ctx["legacy"]:
        nm = f'<strong>{e(r["name"])}</strong> <span class="muted">(runs/ folder)</span>'
        if r["note"]:
            nm += f'<br><span class="muted">{e(r["note"])}</span>'
        run_rows.append([nm] + run_cells(r["train"], r["summary"]))
    runs_html = table(["Run", "Cities trained", "Roads up to", "Unseen city", "Recall",
                       "Relaxed F1", "Precision ÷ chance", "Held-out blocks F1"],
                      run_rows, num_cols=(1, 4, 5, 6, 7))
    prog = [h for h in ctx["history"] if (h["summary"] or {}).get("test_city")]
    if len(prog) >= 2:
        runs_html = ('<h3 class="sub">Relaxed F1 run by run</h3><div class="panel">' + line_chart(
            [h["run"]["label"] if len(h["run"]["label"]) <= 12 else f'Run {h["run"]["number"]}' for h in prog],
            [dict(name="Unseen city", values=[h["summary"]["test_city"]["relaxed_f1"] for h in prog], cls="s1"),
             dict(name="Held-out blocks", values=[(h["summary"].get("test_block") or {}).get("relaxed_f1") for h in prog], cls="s2")],
            y_lo=0, y_hi=1, fmt="{:.2f}") + "</div>" + runs_html)

    # ---------- limits ----------
    lim = []
    if growth.get("churn") and growth["churn"] > 5:
        lim.append(f"Year-to-year noise: {growth['churn']:.1f}% average churn between consecutive images"
                   + (f" and {growth['flicker']:.0f} km of flicker." if growth.get("flicker") else "."))
    if space.get("tr") and space.get("tb"):
        gap = space["tr"]["relaxed_f1"] - space["tb"]["relaxed_f1"]
        if gap > 0.08:
            lim.append(f"Over-fitting: relaxed F1 is {space['tr']['relaxed_f1']:.2f} on training blocks vs "
                       f"{space['tb']['relaxed_f1']:.2f} on held-out blocks; more training data should narrow this.")
    lim.append("At 30 m a major road is 1–2 pixels wide, so the model partly learns built-up area; residential streets are not recoverable.")
    lim.append("Each score comes from one training run; differences of a few hundredths between runs may be noise.")
    lim_html = "<ul>" + "".join(f"<li>{e(x)}</li>" for x in lim) + "</ul>"
    next_html = "<ol>" + "".join(f"<li>{e(x)}</li>" for x in NEXT_STEPS) + "</ol>"

    # ---------- gallery ----------
    groups = [("00", "Inspection previews"), ("01", "Label checks"), ("03", "Spatial split"), ("04", "Training"),
              ("05", "Evaluation"), ("06", "Growth maps")]
    gal = []
    if not standalone:
        for pre, name in groups:
            names = [n for n in sorted(imgs) if n.startswith(pre + "_")]
            if names:
                figs = "".join(IMG.figure(imgs, n, n[:-4], lazy=True) for n in names)
                gal.append(f'<details><summary>{e(name)} <span class="muted">({len(names)})</span></summary><div class="grid">{figs}</div></details>')
    gallery = "".join(gal) or '<p class="empty">Figures appear here as the scripts create them.</p>'

    # ---------- method ----------
    steps = [
        ("Align", "Reproject every image to its city's UTM zone at exactly 30 m; put all years of a city on one grid."),
        ("Label", "Burn OSM roads onto the same grid: motorway to tertiary are roads, minor streets are ignored."),
        ("Cut", "Slice the latest image of each city into 128 × 128 chips (3.84 km)."),
        ("Split", "Hold out whole test cities; divide the rest into 7.7 km blocks for training, validation and testing."),
        ("Train", "Fit a U-Net on the latest images only; keep the epoch and threshold that score best on validation."),
        ("Score", "Predict every city and year; score each against the OSM of that same period."),
        ("Compare", "Compare years on one grid: road length, new and lost roads, first year each road appears."),
    ]
    steps_html = "<ol class='steps'>" + "".join(f"<li><strong>{e(a)}</strong><span>{e(b)}</span></li>" for a, b in steps) + "</ol>"

    glossary = [
        ("Recall", "Share of the OSM major-road pixels that the model also marks as road."),
        ("Precision", "Share of the pixels the model marks as road that OSM also has as road."),
        ("Chance", "Precision you would get by marking every pixel as road; precision is only meaningful compared with it."),
        ("Relaxed (within 30 m)", "Counts a match if the other is within one pixel. Standard for roads, because OSM lines can be a pixel off."),
        ("IoU", "Overlap ÷ union of predicted and OSM road pixels. Strict: a road drawn one pixel aside scores zero."),
        ("Unseen city", "A city whose images were never used in training. The closest proxy for a different-year image."),
        ("Churn", "Share of centre-line km that appears or disappears between two consecutive images. Real cities change slowly, so high churn means noise."),
        ("Run", "One trained model and its evaluation. Each run is saved with its own page; the switcher at the top moves between them."),
    ]
    gloss_html = "<dl class='gloss'>" + "".join(f"<div><dt>{e(a)}</dt><dd>{e(b)}</dd></div>" for a, b in glossary) + "</dl>"

    # ---------- data preparation (the dataset tool) ----------
    manual = [
        ("Download", "the country-wide OSM extract from Geofabrik for the year needed."),
        ("Boundary", "find and export the city boundary in QGIS."),
        ("Clip", "cut the extract to the city with osmium."),
        ("Extract", "pull out the road lines and reproject them to the city's UTM zone."),
        ("Filter", "keep the major road classes in QGIS."),
        ("Image", "download the Landsat scene for the city and year from Google Earth Engine."),
        ("Rasterise", "burn the roads onto a 30 m grid that matches the image."),
    ]
    manual_html = "<ol class='steps compact'>" + "".join(f"<li><strong>{e(a)}</strong><span>{e(b)}</span></li>" for a, b in manual) + "</ol>"
    auto_flow = flow([
        ("Place + year", "typed into a small local web page"),
        ("Boundary", "Nominatim and Overpass return the city outline"),
        ("Roads", "osmium and ogr2ogr cut that year's OSM to the outline and keep the chosen road classes"),
        ("Image", "Earth Engine exports the Landsat image for the same area"),
        ("Mask", "gdal_rasterize burns the roads onto the image's grid"),
    ])
    stack = table(["Stage", "Tools"], [
        ["Boundary fetching", "Nominatim API, Overpass API, Python (requests, shapely, geopandas)"],
        ["OSM road extraction and filtering", "osmium, ogr2ogr (GDAL), Python (geopandas, pyogrio)"],
        ["Satellite imagery", "Google Earth Engine (earthengine-api), geemap (geedim), geopandas"],
        ["Road mask rasterisation", "gdal_rasterize (GDAL), Python (rasterio, pyogrio)"],
        ["Orchestration and web interface", "Python standard library (argparse, http.server, threading, subprocess)"],
    ])

    # ---------- OSM ----------
    to_label = flow([
        ("OSM of that year", "every way tagged highway=*"),
        ("Sort", f"motorway to {target_level} = target; minor streets = ignored"),
        ("Widen", f"target lines buffered {buffer_m:g} m each side ({2 * buffer_m:g} m band)"),
        ("Burn", "onto the image's 30 m grid: 1 road, 2 ignored, 0 background, 255 outside the boundary"),
    ])
    thr_txt = f"{T['best_threshold']}" if T.get("best_threshold") is not None else "chosen on validation"
    to_lines = flow([
        ("Heatmap", "model output, 0 to 1 per pixel"),
        ("Threshold", f"road where the value is at least {thr_txt}"),
        ("Clean", "close one-pixel gaps, drop specks of a few pixels"),
        ("Thin", "reduce each road to a one-pixel centre-line"),
        ("Trace", "turn centre-lines into lines (GeoJSON) and add up km"),
    ])

    nav = [("background", "Why this project"), ("top", "The question"), ("method", "How we test it"),
           ("prep", "Data preparation"), ("data", "Data"), ("training", "Training"), ("space", "Unseen city"),
           ("time", "Back in time"), ("runs", "All runs"), ("limits", "Limits and next steps"),
           ("osm", "How OSM works"), ("glossary", "Reading the numbers"), ("figures", "All figures")]
    nav_html = "".join(f'<li><a href="#{i}"><span class="stop" aria-hidden="true"></span>{e(t)}</a></li>' for i, t in nav)

    # ---------- run switcher ----------
    tabs = []
    for t in ctx["tabs"]:
        on = t["page"] == ctx["this"]
        cls = ' class="on" aria-current="page"' if on else ""
        sub = f'<small>{e(t["sub"])}</small>' if t.get("sub") else ""
        if standalone:
            if on:
                tabs.append(f'<span class="on">{e(t["label"])}{sub}</span>')
        else:
            tabs.append(f'<a href="{t["page"]}"{cls}{" data-live" if t.get("live") else ""}>{e(t["label"])}{sub}</a>')
    runbar = f'<nav class="runbar" aria-label="Saved runs"><span class="rb-label">Results of</span><div class="rb-tabs">{"".join(tabs)}</div></nav>'
    page_title = f'{run["label"]}: road network results' if run else "In progress: road network results"

    return PAGE.format(
        page_title=e(page_title), runbar=runbar, banner=banner,
        title=e(PROJECT["title"]), pid=e(PROJECT["id"]), team=e(PROJECT["team"]), mentor=e(PROJECT["mentor"]),
        records=diagram_records(),
        n_cities=n_cities or "–", tcs=e(", ".join(pretty(c) for c in tcs)), now=now, stamps=stamps,
        questions=q_html, steps=steps_html,
        manual=manual_html, auto_flow=auto_flow, stack=stack,
        data_table=table(["City", "Year", "Pixel (m)", "Inside boundary", "Road", "Ignored", "Label source", "Used as"],
                         data_rows, num_cols=(1, 2, 3, 4, 5)),
        band=f"{2 * buffer_m:g}",
        target=e(target_level),
        train_facts=train_facts, loss_chart=loss_chart, iou_chart=iou_chart,
        space_answer=e(space["answer"]), space_chip=chip(space["status"]),
        split_table=table(["Where", "IoU", "Precision", "Chance", "Recall", "Recall within 30 m", "Relaxed F1"],
                          split_rows, num_cols=(1, 2, 3, 4, 5, 6)),
        city_chart=city_chart, weak=e(weak_txt), space_figs=space_figs or '<p class="empty">Run 05_eval.py to see predictions.</p>',
        time_chip=chip(time_["status"]), time_answer=e(time_["answer"]), time_charts=time_html,
        growth_chip=chip(growth["status"]), growth_answer=e(growth["answer"]), km=km_html,
        timeline=timeline_figs, runs=runs_html, limits=lim_html, next=next_html, glossary=gloss_html,
        osm_model=diagram_osm_model(), osm_history=diagram_history(), hierarchy=hierarchy(target_level),
        network=diagram_network(), pixels=diagram_pixels(buffer_m), to_label=to_label, to_lines=to_lines,
        gallery=gallery, nav=nav_html, version=ctx["version"],
        live="false" if standalone else "true",
    )


def _ts(iso: str) -> float:
    try:
        return dt.datetime.fromisoformat(iso).timestamp()
    except (TypeError, ValueError):
        return 0.0


def build(standalone: bool = False, pick: str | None = None) -> Path:
    """Save finished results as a run (run_history.sync), then write one page per run.
    standalone: write only report_standalone.html for `pick` (a run number, 'now', or None = newest)."""
    H.sync()
    runs = H.list_runs()
    st = H.current_state()
    keys = {r["key"] for r in runs}
    live_key = H.keys_for(st["files"])[0] if st["complete"] else None
    newest_live = max([p.stat().st_mtime for p in list(st["files"].values()) + list(st["images"].values())], default=0)
    last_saved = max((_ts(r["updated"]) for r in runs), default=0)
    show_live = (not runs) or (st["complete"] and live_key not in keys) or \
                (not st["complete"] and newest_live > last_saved + H.SLACK)

    views = []
    history = []
    for r in runs:
        v = H.run_files(r)
        v.update(run=r, page=f"run-{r['number']}.html")
        views.append(v)
        history.append(dict(run=r, page=v["page"], train=read_json(v["files"].get(H.F_TRAIN)),
                            summary=read_json(v["files"].get(H.F_SUMMARY))))
    if show_live:
        views.append(dict(files=st["files"], images=st["images"], meta=H.derived_meta(), counts=H.split_counts(),
                          run=None, page="now.html", training=st["training"], complete=st["complete"]))
    tabs = [dict(page=v["page"], label=v["run"]["label"] if v["run"] else "In progress",
                 sub=when(v["run"]["created"]).split(",")[0] if v["run"] else "not saved", live=not v["run"]) for v in views]
    ctx = dict(history=history, legacy=load_legacy(), tabs=tabs, standalone=standalone,
               version=str(int(dt.datetime.now().timestamp() * 1000)))
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    IMG = Images(standalone)

    if standalone:
        if pick in (None, ""):
            v = views[-1]
        elif pick == "now":
            v = next((x for x in views if x["run"] is None), None) or sys.exit("there is no unsaved work to export")
        else:
            v = next((x for x in views if x["run"] and str(x["run"]["number"]) == str(pick)), None) \
                or sys.exit(f"no saved run {pick}; saved runs: {[r['number'] for r in runs]}")
        ctx["this"] = v["page"]
        out = SITE_DIR / "report_standalone.html"
        out.write_text(build_page(v, ctx, IMG), encoding="utf-8")
        return out

    written = set()
    for v in views:
        ctx["this"] = v["page"]
        (SITE_DIR / v["page"]).write_text(build_page(v, ctx, IMG), encoding="utf-8")
        written.add(v["page"])
    newest = views[-1]                       # work in progress if there is any, else the newest run
    ctx["this"] = newest["page"]
    (SITE_DIR / "index.html").write_text(build_page(newest, ctx, IMG), encoding="utf-8")
    for old in list(SITE_DIR.glob("run-*.html")) + [SITE_DIR / "now.html"]:
        if old.exists() and old.name not in written:
            old.unlink()                     # page of a deleted run, or no unsaved work any more
    (SITE_DIR / "version.json").write_text(json.dumps({"version": ctx["version"]}), encoding="utf-8")
    return SITE_DIR / "index.html"


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Public+Sans:ital,wght@0,400;0,600;1,400&display=swap" rel="stylesheet">
<style>
:root {{
  --page:#EEF1F4; --surface:#FFFFFF; --ink:#18232F; --muted:#56616E; --rule:#D3D9DF;
  --asphalt:#3B4652; --lane:#F4F6F8;
  --s1:#7A2EA8; --s2:#D9621A; --s0:#8C96A1;
  --good:#2F7D4F; --warn:#9A6200; --bad:#B3261E; --open:#6B7480;
  --good-bg:#E4F2EA; --warn-bg:#FBF0DC; --bad-bg:#FBE6E4; --open-bg:#EBEEF1;
  --head:"Barlow Condensed", "Arial Narrow", sans-serif;
  --body:"Public Sans", "Segoe UI", system-ui, sans-serif;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --page:#14191F; --surface:#1C232B; --ink:#E7ECF0; --muted:#A3AEB9; --rule:#33404C;
    --asphalt:#4A5763; --lane:#D9DFE5;
    --s1:#A66BD6; --s2:#E07B3A; --s0:#7D8995;
    --good:#6CC08F; --warn:#E0A84A; --bad:#F08A80; --open:#A3AEB9;
    --good-bg:#1E3328; --warn-bg:#3A2E17; --bad-bg:#3D2220; --open-bg:#262F38;
  }}
}}
* {{ box-sizing:border-box; }}
html {{ scroll-behavior:smooth; }}
@media (prefers-reduced-motion: reduce) {{ html {{ scroll-behavior:auto; }} }}
code {{ font:.88em ui-monospace, Consolas, monospace; }}
body {{ margin:0; background:var(--page); color:var(--ink); font:16px/1.6 var(--body); }}
a {{ color:inherit; }}
:focus-visible {{ outline:3px solid var(--s1); outline-offset:2px; }}
.shell {{ display:grid; grid-template-columns:220px minmax(0,1fr); max-width:1240px; margin:0 auto; }}

/* the road: section navigation drawn as a road with a dashed centre line */
.rail {{ position:sticky; top:60px; height:calc(100vh - 60px); padding:40px 0 40px 28px; }}
.rail ul {{ list-style:none; margin:0; padding:0 0 0 34px; position:relative; height:100%; display:flex; flex-direction:column; justify-content:space-between; }}
.rail ul::before {{ content:""; position:absolute; left:0; top:6px; bottom:6px; width:14px; border-radius:7px; background:var(--asphalt); }}
.rail ul::after {{ content:""; position:absolute; left:6px; top:14px; bottom:14px; width:2px;
  background:repeating-linear-gradient(to bottom, var(--lane) 0 10px, transparent 10px 20px); }}
.rail a {{ display:flex; align-items:center; text-decoration:none; color:var(--muted); font:600 17px/1.1 var(--head); letter-spacing:.01em; padding:4px 0; }}
.rail a:hover, .rail a.on {{ color:var(--ink); }}
.stop {{ position:absolute; left:1px; width:12px; height:12px; border-radius:50%; background:var(--surface); border:2px solid var(--asphalt); }}
.rail a.on .stop {{ background:var(--s1); border-color:var(--surface); transform:scale(1.35); }}
.topnav {{ display:none; }}
.topnav .stop {{ display:none; }}

main {{ padding:40px 40px 96px; min-width:0; }}
section {{ padding:56px 0 8px; border-top:1px solid var(--rule); scroll-margin-top:64px; }}
section:first-of-type {{ border-top:0; padding-top:8px; }}
h1, h2, h3 {{ font-family:var(--head); font-weight:600; line-height:1.05; letter-spacing:.005em; margin:0; }}
h1 {{ font-size:clamp(40px, 6vw, 68px); max-width:16ch; font-weight:700; }}
h2 {{ font-size:36px; margin-bottom:14px; }}
h3 {{ font-size:24px; }}
h3.sub {{ font-size:21px; margin:28px 0 6px; }}
p {{ margin:0 0 12px; max-width:70ch; }}
.lead {{ font-size:19px; max-width:62ch; margin:18px 0 6px; color:var(--ink); }}
.muted, .note, .rule, figcaption, caption {{ color:var(--muted); }}
.note {{ font-size:14px; }}
.meta {{ font-size:14px; color:var(--muted); margin:16px 0 0; }}
.meta strong {{ color:var(--ink); font-weight:600; }}

.questions {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:18px; margin:36px 0 8px; }}
.q {{ background:var(--surface); border-top:6px solid var(--open); border-radius:4px 4px 10px 10px; padding:20px 20px 18px; display:flex; flex-direction:column; gap:10px; }}
.q-yes {{ border-top-color:var(--good); }} .q-partly {{ border-top-color:var(--warn); }} .q-no {{ border-top-color:var(--bad); }}
.q h3 {{ font-size:25px; }}
.q p {{ font-size:15px; margin:0; }}
.q .rule {{ font-size:13px; border-top:1px dashed var(--rule); padding-top:10px; margin-top:auto; }}
.more {{ font-size:14px; font-weight:600; }}
.verdict {{ display:inline-flex; align-items:center; gap:7px; align-self:flex-start; font-size:14px; font-weight:600; padding:3px 11px 3px 9px; border-radius:999px; }}
.verdict.good {{ color:var(--good); background:var(--good-bg); }} .verdict.warn {{ color:var(--warn); background:var(--warn-bg); }}
.verdict.bad {{ color:var(--bad); background:var(--bad-bg); }} .verdict.open {{ color:var(--open); background:var(--open-bg); }}
.answer {{ display:flex; flex-direction:column; gap:10px; margin:0 0 18px; }}
.answer p {{ font-size:17px; }}

.stamps {{ list-style:none; padding:0; margin:22px 0 0; display:flex; flex-wrap:wrap; gap:6px 22px; font-size:13px; color:var(--muted); }}
.stamps li span:first-child {{ color:var(--ink); font-weight:600; margin-right:6px; }}

.steps {{ list-style:none; counter-reset:s; padding:0; margin:22px 0 0; max-width:none; }}
.steps li {{ counter-increment:s; position:relative; display:grid; grid-template-columns:30px 120px minmax(0,1fr); column-gap:16px; align-items:baseline; margin:0; padding:0 0 18px; }}
.steps li::before {{ content:counter(s); display:grid; place-items:center; width:30px; height:30px; border-radius:50%; background:var(--asphalt); color:var(--lane); font:600 16px var(--head); align-self:start; position:relative; z-index:1; }}
.steps li::after {{ content:""; position:absolute; left:14px; top:30px; bottom:0; width:2px; background:repeating-linear-gradient(to bottom, var(--asphalt) 0 6px, transparent 6px 11px); }}
.steps li:last-child::after {{ display:none; }}
.steps strong {{ font:600 22px/30px var(--head); }}
.steps span {{ font-size:15px; color:var(--muted); line-height:1.5; padding-top:4px; max-width:64ch; }}

.panel {{ background:var(--surface); border-radius:10px; padding:20px 22px; margin:14px 0; }}
.two {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:18px; }}
.facts {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:14px 20px; margin:0 0 6px; }}
.facts div {{ border-left:3px solid var(--asphalt); padding-left:10px; }}
.facts dt {{ font-size:13px; color:var(--muted); }} .facts dd {{ margin:0; font:600 24px/1.1 var(--head); }}

.tablewrap {{ overflow-x:auto; background:var(--surface); border-radius:10px; margin:14px 0; }}
table {{ border-collapse:collapse; width:100%; font-size:14px; font-variant-numeric:tabular-nums; }}
caption {{ caption-side:bottom; text-align:left; padding:10px 14px; font-size:13px; }}
th, td {{ padding:9px 14px; text-align:left; border-bottom:1px solid var(--rule); vertical-align:top; }}
th {{ font-weight:600; color:var(--muted); white-space:nowrap; }}
td.n, th.n {{ text-align:right; }}
tbody tr:last-child td {{ border-bottom:0; }}
.tag {{ font-size:12px; font-weight:600; color:var(--s1); border:1px solid currentColor; border-radius:999px; padding:0 7px; }}

.chart {{ width:100%; height:auto; display:block; overflow:visible; }}
.chart .grid {{ stroke:var(--rule); stroke-width:1; }}
.chart .tick {{ fill:var(--muted); font:12px var(--body); }}
.chart .tick.strong {{ fill:var(--ink); font-weight:600; }}
.chart .ylab {{ fill:var(--ink); font-size:13px; }}
.chart .axis-title {{ fill:var(--muted); font:12px var(--body); }}
.chart .line {{ fill:none; stroke-width:2.2; stroke-linejoin:round; stroke-linecap:round; }}
.chart .line.s1 {{ stroke:var(--s1); }} .chart .line.s2 {{ stroke:var(--s2); }} .chart .line.s0 {{ stroke:var(--s0); }}
.chart .dot {{ stroke:var(--surface); stroke-width:2; }}
.chart .dot.s1, .chart .bar.s1 {{ fill:var(--s1); }} .chart .dot.s2 {{ fill:var(--s2); }} .chart .dot.s0, .chart .bar.s0 {{ fill:var(--s0); }}
.chart .hit {{ fill:transparent; }}
.chart .dlabel {{ fill:var(--ink); font:600 13px var(--body); }}
.chart .vlabel {{ fill:var(--ink); font:12px var(--body); }}
.chart .marker {{ stroke:var(--ink); stroke-width:1.2; stroke-dasharray:3 4; }}
.chart [data-tip] {{ cursor:default; }}
.chart [data-tip]:hover {{ opacity:.8; }}
.legend {{ display:flex; gap:18px; font-size:13px; color:var(--ink); margin:4px 0 6px; flex-wrap:wrap; }}
.legend span {{ display:inline-flex; align-items:center; gap:7px; }}
.sw {{ width:18px; height:3px; border-radius:2px; display:inline-block; }}
.sw.s1 {{ background:var(--s1); }} .sw.s2 {{ background:var(--s2); }} .sw.s0 {{ background:var(--s0); }}
.sw.dashed {{ background:repeating-linear-gradient(to right, currentColor 0 5px, transparent 5px 9px); color:var(--s0); }}
.sw.s1.dashed {{ color:var(--s1); }}
#tip {{ position:fixed; pointer-events:none; background:var(--ink); color:var(--page); font-size:13px; padding:6px 10px; border-radius:6px; opacity:0; transform:translateY(4px); transition:opacity .12s, transform .12s; z-index:20; max-width:280px; }}
#tip.show {{ opacity:1; transform:none; }}

figure {{ margin:14px 0; }}
figure.wide {{ margin:18px 0; }}
figure button.zoom {{ display:block; width:100%; padding:0; border:0; background:var(--surface); border-radius:8px; cursor:zoom-in; overflow:hidden; }}
figure img {{ width:100%; height:auto; display:block; }}
figcaption {{ font-size:13px; margin-top:6px; max-width:80ch; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(220px, 1fr)); gap:14px; }}
.grid figure {{ margin:0; }}
details {{ background:var(--surface); border-radius:10px; padding:4px 18px; margin:10px 0; }}
summary {{ cursor:pointer; font:600 20px var(--head); padding:10px 0; }}
details[open] {{ padding-bottom:18px; }}
dialog {{ border:0; padding:0; background:transparent; max-width:96vw; max-height:94vh; }}
dialog::backdrop {{ background:rgba(10,14,18,.82); }}
dialog img {{ max-width:96vw; max-height:88vh; display:block; border-radius:6px; background:#fff; }}
dialog button {{ margin:10px auto 0; display:block; font:600 15px var(--body); padding:8px 18px; border-radius:999px; border:0; background:var(--surface); color:var(--ink); cursor:pointer; }}
.gloss {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:14px 28px; margin:0; }}
.gloss dt {{ font:600 20px var(--head); }} .gloss dd {{ margin:2px 0 0; font-size:15px; color:var(--muted); max-width:52ch; }}
ul, ol {{ max-width:72ch; padding-left:22px; }} li {{ margin:6px 0; }}
.empty {{ color:var(--muted); font-style:italic; }}
.stamps li.live {{ display:none; align-items:center; gap:7px; }}
.live i {{ width:8px; height:8px; border-radius:50%; background:var(--good); display:inline-block; }}
.stamps li.live.on {{ display:inline-flex; }}

/* run switcher: a dark band like a road, one tab per saved run */
.runbar {{ position:sticky; top:0; z-index:10; height:60px; display:flex; align-items:center; gap:14px; padding:0 28px; background:var(--asphalt); color:var(--lane); }}
.rb-label {{ font:600 16px var(--head); white-space:nowrap; opacity:.85; }}
.rb-tabs {{ display:flex; gap:6px; overflow-x:auto; scrollbar-width:thin; min-width:0; }}
.rb-tabs a, .rb-tabs span {{ display:flex; flex-direction:column; justify-content:center; text-decoration:none; color:var(--lane); padding:3px 12px; border-radius:6px; font:600 18px/1.05 var(--head); white-space:nowrap; border:1px solid transparent; }}
.rb-tabs small {{ font:400 11px/1.3 var(--body); opacity:.8; }}
.rb-tabs a:hover {{ border-color:var(--lane); }}
.rb-tabs a[data-live] {{ border:1px dashed var(--lane); }}
.rb-tabs .on {{ background:var(--lane); color:var(--asphalt); }}
.rb-tabs .on small {{ opacity:1; }}
.banner {{ background:var(--surface); border-left:4px solid var(--s1); padding:12px 16px; border-radius:6px; margin:18px 0 4px; font-size:15px; max-width:84ch; }}
.banner.live-b {{ border-left-color:var(--warn); }}
h2.big {{ font-size:clamp(30px, 4.4vw, 46px); max-width:22ch; font-weight:700; }}
h4 {{ font:600 19px/1.1 var(--head); margin:0 0 8px; }}

.bgrid {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:8px 32px; margin:26px 0 6px; }}
.apps {{ margin-top:8px; }}

/* diagrams */
.dg .road {{ fill:none; stroke:var(--asphalt); stroke-width:9; stroke-linecap:round; stroke-linejoin:round; }}
.dg .road.bridge-casing {{ stroke:var(--surface); stroke-width:19; stroke-linecap:butt; }}
.dg .node {{ fill:var(--surface); stroke:var(--ink); stroke-width:2; }}
.dg .vertex {{ fill:var(--ink); stroke:var(--surface); stroke-width:2; }}
.dg .node.junction, .dg .vertex.junction {{ fill:var(--s2); stroke:var(--surface); stroke-width:2.5; }}
.dg .edge {{ stroke:var(--s1); stroke-width:3; stroke-linecap:round; }}
.dg .edge.bridge-casing {{ stroke:var(--surface); stroke-width:11; stroke-linecap:butt; }}
.dg .callout {{ fill:none; stroke:var(--muted); stroke-width:1.2; stroke-dasharray:2 3; }}
.dg .tagbox {{ fill:var(--page); stroke:var(--rule); }}
.dg .mono {{ fill:var(--ink); font:13px ui-monospace, Consolas, monospace; }}
.dg .area {{ fill:var(--open-bg); stroke:var(--ink); stroke-width:2; }}
.dg .arrow {{ stroke:var(--muted); stroke-width:2; }}
.dg .arrowhead {{ fill:var(--muted); }}
.dg .fill-s1 {{ fill:var(--s1); }} .dg .fill-s0 {{ fill:var(--s0); }}
.dg .px-bg {{ fill:var(--page); stroke:var(--rule); }}
.dg .px-road {{ fill:var(--s1); fill-opacity:.5; stroke:var(--rule); }}
.dg .px-ign {{ fill:var(--s0); fill-opacity:.45; stroke:var(--rule); }}
.dg .cl {{ stroke:var(--ink); stroke-width:2; }}
.dg .cl.thin {{ stroke-width:1.5; stroke-dasharray:4 3; }}
.panel.narrow {{ max-width:760px; }}

.flow {{ list-style:none; padding:0; margin:14px 0 18px; display:flex; gap:28px; max-width:none; }}
.flow li {{ position:relative; flex:1 1 0; min-width:0; background:var(--surface); border-top:4px solid var(--s1); border-radius:4px 4px 8px 8px; padding:10px 12px; margin:0; }}
.flow li + li::before {{ content:"→"; position:absolute; left:-22px; top:50%; transform:translateY(-50%); color:var(--muted); font-size:18px; line-height:1; }}
.flow strong {{ display:block; font:600 19px/1.1 var(--head); margin-bottom:4px; }}
.flow span {{ display:block; font-size:14px; line-height:1.45; color:var(--muted); }}
.steps.compact li {{ grid-template-columns:30px 92px minmax(0,1fr); padding-bottom:10px; }}
.steps.compact strong {{ font-size:20px; }}
.ladder {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:18px; margin:12px 0; }}
.ladder > div {{ background:var(--surface); border-radius:10px; padding:16px 18px 6px; }}
.hw {{ list-style:none; padding:0; margin:0; display:flex; flex-wrap:wrap; gap:8px; max-width:none; }}
.hw li {{ margin:0; padding:4px 10px; border-radius:4px; background:var(--page); border-left:4px solid var(--s0); }}
.hw li.t {{ border-left-color:var(--s1); }}
.gloss.one {{ grid-template-columns:minmax(0,1fr); align-content:start; }}

@media (max-width: 980px) {{
  .shell {{ grid-template-columns:minmax(0,1fr); }}
  .rail {{ display:none; }}
  .topnav {{ display:block; position:sticky; top:60px; z-index:5; background:var(--page); border-bottom:1px solid var(--rule); overflow-x:auto; }}
  .topnav ul {{ list-style:none; display:flex; gap:18px; margin:0; padding:10px 16px; white-space:nowrap; }}
  .topnav a {{ text-decoration:none; font:600 16px var(--head); color:var(--muted); }}
  main {{ padding:24px 16px 80px; }}
  section {{ scroll-margin-top:110px; }}
  .runbar {{ padding:0 16px; gap:10px; }}
  .rb-label {{ display:none; }}
  .bgrid, .ladder {{ grid-template-columns:minmax(0,1fr); }}
  .flow {{ flex-direction:column; gap:24px; }}
  .flow li + li::before {{ content:"↓"; left:18px; top:-21px; transform:none; }}
  .steps.compact li {{ grid-template-columns:30px minmax(0,1fr); }}
  .questions, .two, .gloss {{ grid-template-columns:minmax(0,1fr); }}
  .facts {{ grid-template-columns:repeat(2, minmax(0,1fr)); }}
  .steps li {{ grid-template-columns:30px minmax(0,1fr); }}
  .steps span {{ grid-column:2; }}
}}
</style>
</head>
<body>
{runbar}
<nav class="topnav" aria-label="Sections"><ul>{nav}</ul></nav>
<div class="shell">
<nav class="rail" aria-label="Sections"><ul>{nav}</ul></nav>
<main>

<section id="background">
  <h1>Rebuilding how a city's road network grew, from satellite images</h1>
  <p class="lead">Most Indian cities have no dated record of how their road network grew. Satellite images of the past exist; maps of the past mostly do not. We train a model to read major roads off 30 m Landsat images, so the network of an earlier year can be traced from that year's image.</p>
  <p class="meta"><strong>{title}</strong>, project {pid}<br>{team}. Mentor: {mentor}.</p>
  <div class="bgrid">
    <div><h3 class="sub">The problem</h3><p>Planners and researchers often need the road network of a past year: to see where a city grew and when, to study what a new highway or ring road changed, or to run a transport model for an earlier year. For most Indian cities there is no such record in a usable, dated form. Old maps are paper sheets or scans, official GIS layers are rarely public, and OpenStreetMap only shows what volunteers had mapped by a given date, not what had been built by then.</p></div>
    <div><h3 class="sub">What does exist</h3><p>The Landsat satellites have photographed the whole Earth at 30 m since 1984, each satellite passing over the same place every 16 days, and the archive has been free since 2008. So the past is recorded in images. What is missing is a map drawn from them, and tracing roads by hand is slow and has to be repeated for every city and every year.</p></div>
  </div>
  <div class="panel">{records}</div>
  <h3 class="sub">Why this project is needed</h3>
  <p>A model that has learned what a major road looks like at 30 m can be trained once, on recent images where today's OpenStreetMap is fairly complete, and then applied to any older image. All years of a city are put on one pixel grid, so the road maps of different years can be compared directly: which roads were there by 2014, which appeared by 2018, and so on. That turns a free image archive into a dated record of road growth that does not depend on when someone got around to mapping a road.</p>
  <h3 class="sub">Where it can be used</h3>
  <dl class="gloss apps">
    <div><dt>Urban growth</dt><dd>When and in which direction a city expanded, read from when its roads appear.</dd></div>
    <div><dt>Transport planning</dt><dd>A past network for before-and-after studies of a new highway, ring road or metro line, and for running travel-demand models on earlier years.</dd></div>
    <div><dt>Accessibility</dt><dd>How access to jobs, schools and hospitals changed as the network grew.</dd></div>
    <div><dt>Land use and sprawl</dt><dd>New roads often come before new buildings, so road growth shows where a city is starting to spread.</dd></div>
    <div><dt>Infrastructure checks</dt><dd>Seeing from images in which period a planned road was actually built.</dd></div>
    <div><dt>Filling map gaps</dt><dd>Major roads visible in an image but missing in OpenStreetMap show mappers where to look.</dd></div>
  </dl>
</section>

<section id="top">
  <h2 class="big">Can a model trained on today's satellite images find the roads of ten years ago?</h2>
  {banner}
  <div class="questions">{questions}</div>
  <ul class="stamps"><li><span>Page built</span><span>{now}</span></li>{stamps}<li class="live" id="live"><i></i>Updates automatically while 09_serve_site.py runs</li></ul>
</section>

<section id="method">
  <h2>How we test it</h2>
  <p>Only the latest image of each city is used for training, because old OpenStreetMap is missing many roads that really existed. Every other year is only predicted and scored.</p>
  {steps}
</section>

<section id="prep">
  <h2>Data preparation</h2>
  <p>Every city needs three things for the same area and year: a Landsat image, the OSM roads of that year, and a road mask that lines up with the image pixel for pixel. Preparing these by hand was slow and did not scale to many cities and years, so we automated it.</p>
  <div class="two">
    <div><h3 class="sub">Before: by hand, for every city and year</h3>{manual}
      <p class="note">Slow, hard to repeat for many cities and years, and the country-wide extracts cost storage and processing time for what is a small study area.</p></div>
    <div><h3 class="sub">Now: a place name and a year</h3>
      <p>The place name and year are typed into a small local web page. The tool finds the city boundary, extracts that year's roads, downloads the matching Landsat image and writes the road mask on the image's grid. There is no QGIS step.</p>
      <h3 class="sub">What it solves</h3>
      <ul>
        <li>A new city or a new year no longer needs a GIS session.</li>
        <li>Every dataset is made by the same steps, so cities and years are prepared the same way.</li>
        <li>It works for any feature tagged in OSM, such as buildings, railways or waterways, not only roads.</li>
        <li>Its limit is the OSM archive itself: how complete it is for a place, and how far back it goes.</li>
      </ul></div>
  </div>
  {auto_flow}
  {stack}
  <p class="note">The tool runs as its own local application. It is demonstrated live on a separate laptop during the review.</p>
</section>

<section id="data">
  <h2>Data</h2>
  <p>{n_cities} cities. Unseen test city: {tcs}. "Road" is motorway to {target} roads drawn {band} m wide; "ignored" is minor streets, which are too narrow to see at 30 m and are left out of training and scoring.</p>
  {data_table}
</section>

<section id="training">
  <h2>Training</h2>
  {train_facts}
  <div class="two"><div class="panel">{loss_chart}</div><div class="panel">{iou_chart}</div></div>
  <p class="note">The model is kept at the epoch with the best validation IoU. When validation loss rises while training loss keeps falling, the model has started to memorise its training chips.</p>
</section>

<section id="space">
  <h2>On a city it has never seen</h2>
  <div class="answer">{space_chip}<p>{space_answer}</p></div>
  {split_table}
  <h3 class="sub">Relaxed F1 by city, on areas not used for training</h3>
  <div class="panel">{city_chart}</div>
  <p class="note">{weak}</p>
  {space_figs}
</section>

<section id="time">
  <h2>Back in time</h2>
  <div class="answer">{time_chip}<p>{time_answer}</p></div>
  <div class="panel">{time_charts}</div>
  <div class="answer">{growth_chip}<p>{growth_answer}</p></div>
  <div class="panel">{km}</div>
  {timeline}
</section>

<section id="runs">
  <h2>All runs</h2>
  <p>Every finished run is saved with its own page; the switcher at the top opens it. A new run is added whenever a model is trained and evaluated again, and older runs are never overwritten. Scores are only directly comparable between runs with the same road classes and the same unseen city.</p>
  {runs}
</section>

<section id="limits">
  <h2>Limits and next steps</h2>
  <div class="two"><div><h3 class="sub">What limits the result now</h3>{limits}</div><div><h3 class="sub">Next steps</h3>{next}</div></div>
</section>

<section id="osm">
  <h2>How OpenStreetMap works</h2>
  <p>OpenStreetMap (OSM) is a free map of the world drawn by volunteers. In this project it is both the answer key for training and the yardstick for past years, so the way it stores roads matters for every number above.</p>
  <h3 class="sub">Three building blocks</h3>
  <div class="panel narrow">{osm_model}</div>
    <dl class="gloss">
      <div><dt>Node</dt><dd>A point with an id, a latitude and a longitude.</dd></div>
      <div><dt>Way</dt><dd>An ordered list of nodes. A road is an open way; a building outline is a closed way, which makes it an area.</dd></div>
      <div><dt>Tag</dt><dd>A <code>key = value</code> pair that says what the object is, such as <code>highway=primary</code>, <code>lanes=4</code> or <code>oneway=yes</code>.</dd></div>
      <div><dt>Relation</dt><dd>A group of nodes and ways, each with a role, such as a bus route or a city boundary.</dd></div>
    </dl>
  <h3 class="sub">Every edit is kept</h3>
  <div class="panel">{osm_history}</div>
  <p>Edits are uploaded in changesets and every object keeps a version number, so OSM holds its full history. Cutting that history at a date gives the map as it stood on that day. Dated extracts, such as the archived files on Geofabrik, are snapshots of this kind, and they are the source of the past-year labels here. A snapshot shows what had been mapped by its date: a road built in 2012 but mapped in 2019 is missing from the 2014 snapshot, and a road re-tagged from track to secondary moves from our ignored class to our target class. That is why past-year precision is pessimistic and why OSM road length can fall between snapshots.</p>
  <h3 class="sub">Road classes</h3>
  <p>The <code>highway</code> tag ranks roads from motorways down to service lanes and tracks. At 30 m only the upper part of that ladder is reliably visible, so this run splits the classes like this:</p>
  {hierarchy}
  <h3 class="sub">From lines to a network</h3>
  <div class="panel">{network}</div>
  <p>Ways do not form a network by themselves. A routable network is built by splitting ways at the nodes they share: shared nodes become junctions (the vertices of a graph), and the pieces between them become links (the edges), each with a length and, if the way is tagged <code>oneway=yes</code>, a direction. Two roads that cross without a shared node, like a flyover over a street, are not connected. Routing engines and tools such as OSMnx build their graphs this way.</p>
  <h3 class="sub">From OSM to training labels</h3>
  {to_label}
  <div class="panel narrow">{pixels}</div>
  <h3 class="sub">From the model's output back to road lines</h3>
  {to_lines}
  <p class="note">The road lengths, new and lost km and first-detected years in "Back in time" are measured on these centre-lines.</p>
</section>

<section id="glossary">
  <h2>Reading the numbers</h2>
  {glossary}
</section>

<section id="figures">
  <h2>All figures</h2>
  <p>Every figure the scripts have written to <code>Dataset/qc/</code>. Click any image to enlarge it.</p>
  {gallery}
</section>
</main>
</div>
<div id="tip" role="tooltip"></div>
<dialog id="lightbox"><img alt=""><button type="button">Close</button></dialog>
<script>
(() => {{
  const tip = document.getElementById('tip');
  document.addEventListener('pointerover', ev => {{
    const t = ev.target.closest('[data-tip]'); if (!t) return;
    tip.textContent = t.dataset.tip; tip.classList.add('show');
  }});
  document.addEventListener('pointermove', ev => {{
    if (!tip.classList.contains('show')) return;
    const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + 'px'; tip.style.top = (ev.clientY + 16) + 'px';
  }});
  document.addEventListener('pointerout', ev => {{ if (ev.target.closest('[data-tip]')) tip.classList.remove('show'); }});

  const box = document.getElementById('lightbox'), big = box.querySelector('img');
  document.querySelectorAll('button.zoom').forEach(b => b.addEventListener('click', () => {{
    const im = b.querySelector('img'); big.src = im.src; big.alt = im.alt; box.showModal();
  }}));
  box.querySelector('button').addEventListener('click', () => box.close());
  box.addEventListener('click', ev => {{ if (ev.target === box) box.close(); }});

  const links = [...document.querySelectorAll('.rail a')];
  const io = new IntersectionObserver(es => es.forEach(en => {{
    if (en.isIntersecting) links.forEach(a => a.classList.toggle('on', a.getAttribute('href') === '#' + en.target.id));
  }}), {{ rootMargin: '-40% 0px -55% 0px' }});
  document.querySelectorAll('main section').forEach(s => io.observe(s));

  document.querySelectorAll('.rb-tabs a').forEach(a => a.addEventListener('click', ev => {{
    const on = document.querySelector('.rail a.on');            // keep the section you are reading
    if (on) {{ ev.preventDefault(); location.href = a.getAttribute('href') + on.getAttribute('href'); }}
  }}));
  const cur = document.querySelector('.rb-tabs .on');
  if (cur) cur.parentElement.scrollLeft = cur.offsetLeft - 40;

  const LIVE = {live}, VERSION = '{version}';
  const y = sessionStorage.getItem('scrollY');
  if (y !== null) {{ scrollTo(0, +y); sessionStorage.removeItem('scrollY'); }}
  if (LIVE && location.protocol.startsWith('http')) {{
    document.getElementById('live').classList.add('on');
    setInterval(async () => {{
      try {{
        const r = await fetch('version.json?t=' + Date.now(), {{ cache: 'no-store' }});
        const j = await r.json();
        if (j.version !== VERSION) {{ sessionStorage.setItem('scrollY', scrollY); location.reload(); }}
      }} catch (e) {{}}
    }}, 3000);
  }}
}})();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--standalone", action="store_true", help="one HTML file with the main images inside")
    ap.add_argument("--run", default=None, help="with --standalone: run number to export, or 'now' (default: newest)")
    args = ap.parse_args()
    out = build(standalone=args.standalone, pick=args.run)
    print(f"wrote {out}")
    if not args.standalone:
        print("open it in a browser, or run  python scripts/09_serve_site.py  for auto-updates")


if __name__ == "__main__":
    main()
