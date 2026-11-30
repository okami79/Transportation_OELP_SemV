"""Simple local web UI for the 4-step city preparation pipeline:
  1. Boundary      (download_boundary.py)
  2. Roads         (download_historic_roads.py)
  3. Landsat RGB   (landsat_image.py)
  4. Road Mask     (rasterize_roads.py)

Run:
    python scripts/pipeline_ui.py
"""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import urllib.parse
import webbrowser

import geopandas as gpd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import download_boundary as db
import download_historic_roads as dhr
import landsat_image as li
import rasterize_roads as rr

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Road Extraction Data Pipeline</title>
  <style>
    :root {
      --bg: #f5f7fa;
      --card: #ffffff;
      --border: #dce2ec;
      --text: #1b2432;
      --muted: #5a6679;
      --accent: #2563eb;
      --accent-hover: #1d4ed8;
      --ok-bg: #ecfdf3;
      --ok-fg: #166534;
      --warn-bg: #fffbeb;
      --warn-fg: #92400e;
      --err-bg: #fef2f2;
      --err-fg: #991b1b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .wrap { max-width: 960px; margin: 24px auto 48px; padding: 0 16px; }
    header { margin-bottom: 18px; }
    h1 { margin: 0 0 4px; font-size: 22px; }
    .sub { color: var(--muted); font-size: 14px; margin: 0; }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px 18px;
      margin-bottom: 14px;
    }
    .step-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }
    .step-title { font-size: 16px; font-weight: 600; margin: 0; }
    .badge {
      font-size: 12px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
      background: #eef2f7;
      color: var(--muted);
    }
    .badge.ok { background: var(--ok-bg); color: var(--ok-fg); }
    .badge.warn { background: var(--warn-bg); color: var(--warn-fg); }
    .badge.err { background: var(--err-bg); color: var(--err-fg); }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 10px 14px;
      margin-bottom: 10px;
    }
    label { display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 4px; }
    input[type="text"], input[type="number"], select {
      width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: 14px;
      background: #fff;
      color: var(--text);
    }
    .row-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      margin-top: 8px;
    }
    button {
      padding: 8px 14px;
      border-radius: 7px;
      border: 1px solid transparent;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      background: var(--accent);
      color: #fff;
    }
    button:hover:not(:disabled) { background: var(--accent-hover); }
    button.secondary {
      background: #fff;
      color: var(--text);
      border-color: var(--border);
    }
    button.secondary:hover:not(:disabled) { background: #f1f5f9; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .check {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 13px;
      color: var(--muted);
      margin: 0;
      font-weight: 500;
      cursor: pointer;
    }
    .hint { font-size: 12px; color: var(--muted); margin-top: 6px; }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-top: 10px;
      font-size: 13px;
    }
    th, td {
      text-align: left;
      padding: 7px 8px;
      border-bottom: 1px solid var(--border);
    }
    th { color: var(--muted); font-weight: 600; font-size: 12px; }
    tr:hover { background: #f8fafc; }
    pre.log {
      margin: 0;
      background: #0f172a;
      color: #e2e8f0;
      padding: 12px;
      border-radius: 8px;
      font-size: 12px;
      max-height: 260px;
      overflow-y: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .status-line { font-size: 13px; color: var(--muted); margin-bottom: 6px; }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>City Data Pipeline</h1>
    <p class="sub">Step-by-step interface for boundary, OSM road extraction, Landsat RGB, and road mask rasterization.</p>
  </header>

  <section class="card">
    <div class="grid">
      <div>
        <label for="cityInput">City folder name</label>
        <input id="cityInput" type="text" list="existingCities" placeholder="e.g. ahmedabad, jaipur, pune" />
        <datalist id="existingCities"></datalist>
      </div>
      <div style="display:flex;align-items:flex-end;">
        <button class="secondary" id="refreshBtn" type="button">Check Existing Files</button>
      </div>
    </div>
    <div class="hint" id="citySummary">Enter a city name to see what is already saved under Dataset/data/.</div>
  </section>

  <!-- Step 1 -->
  <section class="card">
    <div class="step-head">
      <h2 class="step-title">Step 1 — Administrative Boundary (<code>boundary.geojson</code>)</h2>
      <span class="badge" id="bBadge">Not checked</span>
    </div>
    <div class="status-line" id="bStatus"></div>
    <div class="grid">
      <div>
        <label for="queryInput">Nominatim place query</label>
        <input id="queryInput" type="text" placeholder="e.g. Jaipur, Rajasthan, India" />
      </div>
      <div>
        <label for="adminLevelInput">OSM admin_level(s)</label>
        <input id="adminLevelInput" type="text" value="5,6" />
      </div>
      <div>
        <label for="relIdInput">Exact relation ID (optional)</label>
        <input id="relIdInput" type="text" placeholder="e.g. 7902476" />
      </div>
    </div>
    <div class="row-actions">
      <button id="searchBoundaryBtn" type="button">Search Boundaries</button>
      <label class="check"><input type="checkbox" id="bOverwrite" /> Overwrite existing</label>
    </div>
    <div id="candidatesWrap" style="display:none;">
      <table>
        <thead>
          <tr><th>Pick</th><th>Level</th><th>OSM ID</th><th>Name</th></tr>
        </thead>
        <tbody id="candidatesBody"></tbody>
      </table>
      <div class="row-actions">
        <button id="saveBoundaryBtn" type="button">Save Selected Boundary</button>
        <button class="secondary" id="saveAllBoundaryBtn" type="button">Save All Matching</button>
      </div>
    </div>
  </section>

  <!-- Step 2 -->
  <section class="card">
    <div class="step-head">
      <h2 class="step-title">Step 2 — Historic &amp; Major Roads (<code>osmium</code> + <code>ogr2ogr</code>)</h2>
      <span class="badge" id="rBadge">Waiting</span>
    </div>
    <div class="status-line" id="rStatus"></div>
    <div class="grid">
      <div>
        <label for="pbfSelect">OSM PBF file (<code>Dataset/other_resources/</code>)</label>
        <select id="pbfSelect"></select>
      </div>
      <div>
        <label for="osmYearInput">OSM snapshot year</label>
        <input id="osmYearInput" type="number" min="2005" max="2035" />
      </div>
    </div>
    <div class="row-actions">
      <button id="runRoadsBtn" type="button">Run Step 2: Extract Roads</button>
      <label class="check"><input type="checkbox" id="rOverwrite" /> Overwrite existing</label>
    </div>
  </section>

  <!-- Step 3 -->
  <section class="card">
    <div class="step-head">
      <h2 class="step-title">Step 3 — Landsat RGB Imagery (Google Earth Engine)</h2>
      <span class="badge" id="lBadge">Waiting</span>
    </div>
    <div class="status-line" id="lStatus"></div>
    <div class="grid">
      <div>
        <label for="imageryYearInput">Landsat imagery year</label>
        <input id="imageryYearInput" type="number" min="1984" max="2035" value="2025" />
      </div>
      <div>
        <label for="cloudInput">Max cloud cover (%)</label>
        <input id="cloudInput" type="number" min="1" max="100" step="1" value="10" />
      </div>
      <div>
        <label for="projectInput">GEE project ID</label>
        <input id="projectInput" type="text" />
      </div>
    </div>
    <div class="row-actions">
      <button id="runLandsatBtn" type="button">Run Step 3: Download Landsat</button>
      <label class="check"><input type="checkbox" id="lOverwrite" /> Overwrite existing</label>
    </div>
  </section>

  <!-- Step 4 -->
  <section class="card">
    <div class="step-head">
      <h2 class="step-title">Step 4 — Rasterize Road Mask (<code>road_mask_&lt;YY&gt;.tif</code>)</h2>
      <span class="badge" id="mBadge">Waiting</span>
    </div>
    <div class="status-line" id="mStatus"></div>
    <div class="grid">
      <div>
        <label for="resInput">Pixel resolution (meters)</label>
        <input id="resInput" type="number" min="1" step="1" value="30" />
      </div>
    </div>
    <div class="row-actions">
      <button id="runMaskBtn" type="button">Run Step 4: Rasterize Mask</button>
      <label class="check"><input type="checkbox" id="mOverwrite" /> Overwrite existing</label>
    </div>
  </section>

  <!-- Logs -->
  <section class="card">
    <div class="step-head">
      <h2 class="step-title">Execution Log</h2>
      <span class="badge" id="jobBadge">Idle</span>
    </div>
    <pre class="log" id="logBox">Ready.</pre>
  </section>
</div>

<script>
const $ = (id) => document.getElementById(id);
let state = { pbfs: [], candidates: [], jobRunning: false };
let pollTimer = null;

function setBadge(id, text, cls = "") {
  const el = $(id);
  el.textContent = text;
  el.className = "badge" + (cls ? " " + cls : "");
}

function setButtonsDisabled(disabled) {
  ["searchBoundaryBtn", "saveBoundaryBtn", "saveAllBoundaryBtn", "runRoadsBtn", "runLandsatBtn", "runMaskBtn"]
    .forEach((id) => { const el = $(id); if (el) el.disabled = disabled; });
}

async function api(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function loadMeta() {
  const meta = await api("/api/meta");
  $("projectInput").value = meta.default_project;
  const dl = $("existingCities");
  dl.innerHTML = meta.cities.map((c) => `<option value="${c}"></option>`).join("");

  state.pbfs = meta.pbfs;
  const sel = $("pbfSelect");
  sel.innerHTML = meta.pbfs.map((p) =>
    `<option value="${p.name}">${p.name} (${p.size_mb} MB${p.year ? ", ~" + p.year : ""})</option>`
  ).join("");
  if (meta.pbfs.length) onPbfChange();
}

function onPbfChange() {
  const pbf = state.pbfs.find((p) => p.name === $("pbfSelect").value);
  if (pbf && pbf.year) {
    $("osmYearInput").value = pbf.year;
    $("imageryYearInput").value = Math.min(pbf.year, 2025);
  }
  refreshStatus();
}

async function refreshStatus() {
  const city = $("cityInput").value.trim();
  if (!city) {
    setBadge("bBadge", "Enter city");
    $("bStatus").textContent = "";
    $("rStatus").textContent = "";
    $("lStatus").textContent = "";
    $("mStatus").textContent = "";
    return;
  }
  if (!$("queryInput").value.trim()) {
    $("queryInput").placeholder = `${city}, India`;
  }
  const osmYear = $("osmYearInput").value || "";
  const imgYear = $("imageryYearInput").value || "";
  const st = await api(`/api/status?city=${encodeURIComponent(city)}&osm_year=${encodeURIComponent(osmYear)}&imagery_year=${encodeURIComponent(imgYear)}`);

  $("citySummary").textContent = `Existing imagery years: ${st.imagery_years.join(", ") || "none"} | Existing masks: ${st.masks.join(", ") || "none"}`;

  if (st.boundary.exists) {
    setBadge("bBadge", "Ready", "ok");
    $("bStatus").textContent = `${st.boundary.path} (${st.boundary.features} feature(s))`;
  } else {
    setBadge("bBadge", "Missing", "warn");
    $("bStatus").textContent = `Not found at ${st.boundary.path}`;
  }

  if (st.roads.valid) {
    setBadge("rBadge", "Ready", "ok");
    $("rStatus").textContent = `Found ${st.roads.pbf_name}, city_roads.geojson, major_roads.geojson`;
  } else if (st.roads.partial) {
    setBadge("rBadge", "Incomplete", "err");
    $("rStatus").textContent = "Incomplete/empty outputs found — will overwrite automatically.";
  } else {
    setBadge("rBadge", "Not extracted");
    $("rStatus").textContent = `Target: Dataset/data/osm/${city}/${osmYear}/`;
  }

  if (st.landsat.exists) {
    setBadge("lBadge", "Ready", "ok");
    $("lStatus").textContent = `Found ${st.landsat.path} (${st.landsat.size_mb} MB)`;
  } else {
    setBadge("lBadge", "Not downloaded");
    $("lStatus").textContent = `Target: ${st.landsat.path}`;
  }

  if (st.mask.exists) {
    setBadge("mBadge", "Ready", "ok");
    $("mStatus").textContent = `Found ${st.mask.path} (${st.mask.size_mb} MB)`;
  } else {
    setBadge("mBadge", "Not rasterized");
    $("mStatus").textContent = `Target: ${st.mask.path}`;
  }
}

$("cityInput").addEventListener("change", refreshStatus);
$("refreshBtn").addEventListener("click", refreshStatus);
$("pbfSelect").addEventListener("change", onPbfChange);
$("osmYearInput").addEventListener("change", refreshStatus);
$("imageryYearInput").addEventListener("change", refreshStatus);

$("searchBoundaryBtn").addEventListener("click", async () => {
  const city = $("cityInput").value.trim();
  if (!city) return alert("Enter a city folder name first.");
  try {
    setBadge("bBadge", "Searching...", "warn");
    $("candidatesWrap").style.display = "none";
    const data = await api("/api/boundary/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        city,
        query: $("queryInput").value.trim() || `${city}, India`,
        admin_level: $("adminLevelInput").value.trim() || "5,6",
        relation_id: $("relIdInput").value.trim() || null,
      }),
    });
    state.candidates = data.candidates;
    const body = $("candidatesBody");
    body.innerHTML = data.candidates.map((c, i) => `
      <tr>
        <td><input type="checkbox" class="cand-chk" value="${i}" ${i === 0 ? "checked" : ""}></td>
        <td>${c.admin_level}</td>
        <td>${c.osm_id}</td>
        <td>${c.name}</td>
      </tr>
    `).join("");
    $("candidatesWrap").style.display = "block";
    setBadge("bBadge", `${data.candidates.length} found`, "warn");
  } catch (err) {
    setBadge("bBadge", "Error", "err");
    $("logBox").textContent = `Boundary search error: ${err.message}`;
  }
});

async function saveBoundary(indices) {
  const city = $("cityInput").value.trim();
  try {
    const res = await api("/api/boundary/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        city,
        indices,
        overwrite: $("bOverwrite").checked,
      }),
    });
    $("logBox").textContent = `Saved ${res.count} feature(s) to ${res.path}`;
    $("candidatesWrap").style.display = "none";
    await refreshStatus();
  } catch (err) {
    setBadge("bBadge", "Error", "err");
    $("logBox").textContent = `Save boundary error: ${err.message}`;
  }
}

$("saveBoundaryBtn").addEventListener("click", () => {
  const indices = [...document.querySelectorAll(".cand-chk:checked")].map((el) => Number(el.value));
  if (!indices.length) return alert("Select at least one boundary row.");
  saveBoundary(indices);
});

$("saveAllBoundaryBtn").addEventListener("click", () => {
  saveBoundary(state.candidates.map((_, i) => i));
});

async function startJob(endpoint, payload) {
  try {
    const res = await api(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("logBox").textContent = res.message || "Started...";
    setBadge("jobBadge", "Running", "warn");
    setButtonsDisabled(true);
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(pollJob, 600);
  } catch (err) {
    setBadge("jobBadge", "Error", "err");
    $("logBox").textContent = `Error: ${err.message}`;
  }
}

async function pollJob() {
  const job = await api("/api/job");
  const box = $("logBox");
  box.textContent = job.log || "Running...";
  box.scrollTop = box.scrollHeight;
  if (!job.running) {
    clearInterval(pollTimer);
    pollTimer = null;
    setButtonsDisabled(false);
    setBadge("jobBadge", job.ok ? "Done" : "Failed", job.ok ? "ok" : "err");
    await refreshStatus();
  }
}

$("runRoadsBtn").addEventListener("click", () => {
  const city = $("cityInput").value.trim();
  if (!city) return alert("Enter a city folder name first.");
  startJob("/api/run/roads", {
    city,
    osm_file: $("pbfSelect").value,
    year: Number($("osmYearInput").value),
    overwrite: $("rOverwrite").checked,
  });
});

$("runLandsatBtn").addEventListener("click", () => {
  const city = $("cityInput").value.trim();
  if (!city) return alert("Enter a city folder name first.");
  startJob("/api/run/landsat", {
    city,
    year: Number($("imageryYearInput").value),
    project: $("projectInput").value.trim(),
    cloud_cover: Number($("cloudInput").value),
    overwrite: $("lOverwrite").checked,
  });
});

$("runMaskBtn").addEventListener("click", () => {
  const city = $("cityInput").value.trim();
  if (!city) return alert("Enter a city folder name first.");
  startJob("/api/run/rasterize", {
    city,
    osm_year: Number($("osmYearInput").value),
    imagery_year: Number($("imageryYearInput").value),
    resolution: Number($("resInput").value),
    overwrite: $("mOverwrite").checked,
  });
});

loadMeta().then(refreshStatus);
</script>
</body>
</html>
"""


class PipelineState:
    """Holds cached boundary search results and background subprocess job logs."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.last_city: str | None = None
        self.last_gdf: gpd.GeoDataFrame | None = None
        self.job_running = False
        self.job_ok = True
        self.log_lines: list[str] = []

    def append_chunk(self, text: str) -> None:
        with self.lock:
            for part in re.split(r"(\r|\n)", text):
                if part == "\r":
                    if self.log_lines and not self.log_lines[-1].endswith("\n"):
                        self.log_lines[-1] = ""
                elif part == "\n":
                    if not self.log_lines:
                        self.log_lines.append("\n")
                    else:
                        self.log_lines[-1] += "\n"
                elif part:
                    if not self.log_lines or self.log_lines[-1].endswith("\n"):
                        self.log_lines.append(part)
                    else:
                        self.log_lines[-1] += part

    def start_subprocess(self, cmd: list[str]) -> None:
        with self.lock:
            if self.job_running:
                raise RuntimeError("Another step is already running.")
            self.job_running = True
            self.job_ok = False
            self.log_lines = [f"$ {' '.join(cmd)}\n"]

        def worker() -> None:
            ok = False
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    cwd=str(li.REPO_ROOT),
                )
                assert proc.stdout is not None
                while True:
                    ch = proc.stdout.read(256)
                    if not ch:
                        break
                    self.append_chunk(ch)
                rc = proc.wait()
                ok = rc == 0
                self.append_chunk(f"\n[Exited with code {rc}]\n")
            except Exception as exc:
                self.append_chunk(f"\n[Error: {exc}]\n")
            finally:
                with self.lock:
                    self.job_ok = ok
                    self.job_running = False

        threading.Thread(target=worker, daemon=True).start()


STATE = PipelineState()


def list_meta() -> dict:
    cities = sorted(p.name for p in db.OSM_DIR.iterdir() if p.is_dir()) if db.OSM_DIR.is_dir() else []
    pbfs = []
    if dhr.OTHER_RESOURCES_DIR.is_dir():
        for p in sorted(dhr.OTHER_RESOURCES_DIR.glob("*.osm.pbf")):
            try:
                yr = dhr.infer_year(p.name)
            except ValueError:
                yr = None
            pbfs.append({"name": p.name, "size_mb": round(p.stat().st_size / 1e6, 1), "year": yr})
    return {"cities": cities, "pbfs": pbfs, "default_project": li.DEFAULT_PROJECT_ID}


def city_status(city: str, osm_year: int | None, imagery_year: int | None) -> dict:
    boundary_path = db.OSM_DIR / city / "boundary.geojson"
    b_feats = 0
    if boundary_path.is_file() and boundary_path.stat().st_size > 0:
        try:
            b_feats = len(gpd.read_file(boundary_path))
        except Exception:
            b_feats = 0

    imagery_dir = li.REPO_ROOT / "Dataset" / "data" / "imagery" / city
    imagery_years = []
    if imagery_dir.is_dir():
        for p in sorted(imagery_dir.glob("landsat_rgb_*.tif")):
            m = re.search(r"(\d{4})\.tif$", p.name)
            if m:
                imagery_years.append(int(m.group(1)))

    masks_dir = rr.MASKS_DIR / city
    masks = sorted(p.name for p in masks_dir.glob("road_mask_*.tif")) if masks_dir.is_dir() else []

    roads_info = {"valid": False, "partial": False, "pbf_name": ""}
    mask_info = {"exists": False, "path": "", "size_mb": 0.0}
    if osm_year is not None:
        yy = f"{osm_year % 100:02d}"
        out_dir = dhr.OSM_DIR / city / str(osm_year)
        pbf = out_dir / f"{city}_{yy}.osm.pbf"
        cr = out_dir / "city_roads.geojson"
        mr = out_dir / "major_roads.geojson"
        roads_info["pbf_name"] = pbf.name
        roads_info["valid"] = (
            pbf.is_file() and pbf.stat().st_size > 200
            and cr.is_file() and cr.stat().st_size > 200
            and mr.is_file() and mr.stat().st_size > 0
        )
        roads_info["partial"] = not roads_info["valid"] and any(p.exists() for p in (pbf, cr, mr))

        mask_path = masks_dir / f"road_mask_{yy}.tif"
        mask_info = {
            "exists": mask_path.is_file() and mask_path.stat().st_size > 0,
            "path": str(mask_path.relative_to(li.REPO_ROOT)),
            "size_mb": round(mask_path.stat().st_size / 1e6, 2) if mask_path.is_file() else 0.0,
        }

    landsat_info = {"exists": False, "path": "", "size_mb": 0.0}
    if imagery_year is not None:
        l_path = imagery_dir / f"landsat_rgb_{imagery_year}.tif"
        landsat_info = {
            "exists": l_path.is_file() and l_path.stat().st_size > 0,
            "path": str(l_path.relative_to(li.REPO_ROOT)),
            "size_mb": round(l_path.stat().st_size / 1e6, 2) if l_path.is_file() else 0.0,
        }

    return {
        "boundary": {
            "exists": boundary_path.is_file() and b_feats > 0,
            "path": str(boundary_path.relative_to(li.REPO_ROOT)),
            "features": b_feats,
        },
        "roads": roads_info,
        "landsat": landsat_info,
        "mask": mask_info,
        "imagery_years": imagery_years,
        "masks": masks,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/meta":
            self._send_json(HTTPStatus.OK, list_meta())
            return

        if parsed.path == "/api/status":
            qs = urllib.parse.parse_qs(parsed.query)
            city = qs.get("city", [""])[0].strip()
            osm_y = int(qs["osm_year"][0]) if qs.get("osm_year", [""])[0].isdigit() else None
            img_y = int(qs["imagery_year"][0]) if qs.get("imagery_year", [""])[0].isdigit() else None
            self._send_json(HTTPStatus.OK, city_status(city, osm_y, img_y))
            return

        if parsed.path == "/api/job":
            with STATE.lock:
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "running": STATE.job_running,
                        "ok": STATE.job_ok,
                        "log": "".join(STATE.log_lines[-200:]),
                    },
                )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        try:
            data = self._read_json()
            if self.path == "/api/boundary/search":
                city = data["city"].strip()
                levels = [s.strip() for s in data.get("admin_level", "5,6").split(",") if s.strip()]
                rel_raw = data.get("relation_id")
                rel_id = int(rel_raw) if rel_raw else None
                gdf = db.fetch_candidates(
                    query=data.get("query") or f"{city}, India",
                    admin_levels=levels,
                    relation_id=rel_id,
                )
                with STATE.lock:
                    STATE.last_city = city
                    STATE.last_gdf = gdf
                candidates = [
                    {
                        "admin_level": row["admin_level"],
                        "osm_id": row["@id"],
                        "name": row["name"] or row["name:en"] or "(unnamed)",
                    }
                    for _, row in gdf.iterrows()
                ]
                self._send_json(HTTPStatus.OK, {"candidates": candidates})
                return

            if self.path == "/api/boundary/save":
                city = data["city"].strip()
                indices = [int(i) for i in data["indices"]]
                overwrite = bool(data.get("overwrite"))
                with STATE.lock:
                    if STATE.last_gdf is None or STATE.last_city != city:
                        raise RuntimeError("Run boundary search for this city first.")
                    selected = STATE.last_gdf.iloc[indices]
                out_path = db.OSM_DIR / city / "boundary.geojson"
                if out_path.exists() and not overwrite:
                    raise FileExistsError(f"{out_path} already exists (check Overwrite existing).")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if overwrite:
                    out_path.unlink(missing_ok=True)
                selected.to_file(out_path, driver="GeoJSON")
                self._send_json(HTTPStatus.OK, {"path": str(out_path), "count": len(selected)})
                return

            if self.path == "/api/run/roads":
                city = data["city"].strip()
                year = int(data["year"])
                yy = f"{year % 100:02d}"
                out_dir = dhr.OSM_DIR / city / str(year)
                partial = any(
                    p.exists()
                    for p in (out_dir / f"{city}_{yy}.osm.pbf", out_dir / "city_roads.geojson", out_dir / "major_roads.geojson")
                ) and not (
                    (out_dir / "major_roads.geojson").is_file()
                    and (out_dir / "major_roads.geojson").stat().st_size > 0
                )
                cmd = [
                    sys.executable, "-u", str(SCRIPTS_DIR / "download_historic_roads.py"),
                    city, data["osm_file"], "--year", str(year),
                ]
                if data.get("overwrite") or partial:
                    cmd.append("--overwrite")
                STATE.start_subprocess(cmd)
                self._send_json(HTTPStatus.OK, {"message": "Started Step 2..."})
                return

            if self.path == "/api/run/landsat":
                cmd = [
                    sys.executable, "-u", str(SCRIPTS_DIR / "landsat_image.py"),
                    data["city"].strip(), str(int(data["year"])),
                    "--project", data.get("project") or li.DEFAULT_PROJECT_ID,
                    "--cloud-cover", str(float(data.get("cloud_cover", 10))),
                ]
                if data.get("overwrite"):
                    cmd.append("--overwrite")
                STATE.start_subprocess(cmd)
                self._send_json(HTTPStatus.OK, {"message": "Started Step 3..."})
                return

            if self.path == "/api/run/rasterize":
                cmd = [
                    sys.executable, "-u", str(SCRIPTS_DIR / "rasterize_roads.py"),
                    data["city"].strip(), str(int(data["osm_year"])),
                    "--imagery-year", str(int(data["imagery_year"])),
                    "--resolution", str(float(data.get("resolution", 30.0))),
                ]
                if data.get("overwrite"):
                    cmd.append("--overwrite")
                STATE.start_subprocess(cmd)
                self._send_json(HTTPStatus.OK, {"message": "Started Step 4..."})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local web UI for the 4-step pipeline.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Pipeline UI running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Pipeline UI.")
        server.server_close()


if __name__ == "__main__":
    main()
