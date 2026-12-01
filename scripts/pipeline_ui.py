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
      color-scheme: dark;
      --bg: #080c14;
      --surface: #0f1623;
      --surface-2: #151e2f;
      --surface-hover: #1b273d;
      --input-bg: #0a101b;
      --border: rgba(148, 163, 184, 0.14);
      --border-strong: rgba(148, 163, 184, 0.28);
      --text: #f1f5f9;
      --text-dim: #cbd5e1;
      --muted: #8494ac;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --accent-glow: rgba(59, 130, 246, 0.25);
      --cyan: #38bdf8;
      --ok-bg: rgba(16, 185, 129, 0.12);
      --ok-fg: #34d399;
      --ok-bd: rgba(16, 185, 129, 0.3);
      --warn-bg: rgba(245, 158, 11, 0.12);
      --warn-fg: #fbbf24;
      --warn-bd: rgba(245, 158, 11, 0.3);
      --err-bg: rgba(239, 68, 68, 0.12);
      --err-fg: #f87171;
      --err-bd: rgba(239, 68, 68, 0.3);
      --radius: 12px;
      --mono: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Monaco, Consolas, monospace;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      background-color: var(--bg);
      background-image:
        radial-gradient(ellipse 75% 45% at 50% -10%, rgba(56, 189, 248, 0.11), transparent 65%),
        radial-gradient(ellipse 50% 35% at 95% 15%, rgba(59, 130, 246, 0.08), transparent 60%);
      color: var(--text);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    /* Scrollbars */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.22); border-radius: 999px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.38); }

    .wrap {
      max-width: 1320px;
      margin: 0 auto;
      padding: 24px 20px 44px;
    }

    /* Header */
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 20px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 13px;
    }

    .brand-icon {
      width: 42px;
      height: 42px;
      border-radius: 11px;
      background: linear-gradient(135deg, rgba(59, 130, 246, 0.22), rgba(56, 189, 248, 0.12));
      border: 1px solid rgba(56, 189, 248, 0.32);
      display: grid;
      place-items: center;
      color: var(--cyan);
      box-shadow: 0 0 24px rgba(56, 189, 248, 0.14);
      flex-shrink: 0;
    }

    h1 {
      margin: 0;
      font-size: 20px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }

    .sub {
      color: var(--muted);
      font-size: 13px;
      margin: 2px 0 0;
    }

    /* Top Pipeline Progress Stepper */
    .stepper {
      display: flex;
      align-items: center;
      gap: 6px;
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 6px 10px;
      border-radius: 999px;
    }

    .step-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      padding: 4px 10px;
      border-radius: 999px;
      transition: all 0.2s ease;
    }

    .step-pill .s-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #475569;
      transition: all 0.2s ease;
    }

    .step-pill.ok { color: var(--ok-fg); background: var(--ok-bg); }
    .step-pill.ok .s-dot { background: var(--ok-fg); box-shadow: 0 0 8px var(--ok-fg); }
    .step-pill.warn { color: var(--warn-fg); background: var(--warn-bg); }
    .step-pill.warn .s-dot { background: var(--warn-fg); }
    .step-pill.err { color: var(--err-fg); background: var(--err-bg); }
    .step-pill.err .s-dot { background: var(--err-fg); }

    .step-sep {
      width: 14px;
      height: 1px;
      background: var(--border-strong);
    }

    /* Main split layout */
    .layout {
      display: grid;
      grid-template-columns: minmax(0, 1.45fr) minmax(340px, 0.95fr);
      gap: 18px;
      align-items: start;
    }

    @media (max-width: 1024px) {
      .layout { grid-template-columns: 1fr; }
      .log-card { position: static !important; height: 420px !important; }
    }

    .steps-col {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    /* Cards */
    .card {
      background: linear-gradient(180deg, rgba(21, 30, 47, 0.72) 0%, rgba(15, 22, 35, 0.92) 100%);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px 20px;
      box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
      transition: border-color 0.2s ease;
    }

    .card:hover {
      border-color: rgba(148, 163, 184, 0.24);
    }

    .card.city-card {
      background: linear-gradient(135deg, rgba(30, 41, 59, 0.72), rgba(15, 22, 35, 0.95));
      border-color: rgba(56, 189, 248, 0.22);
    }

    .step-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
    }

    .step-title-wrap {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }

    .step-num {
      width: 26px;
      height: 26px;
      border-radius: 8px;
      background: rgba(59, 130, 246, 0.14);
      border: 1px solid rgba(59, 130, 246, 0.32);
      color: var(--cyan);
      font-size: 12px;
      font-weight: 700;
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }

    .step-title {
      font-size: 15px;
      font-weight: 600;
      margin: 0;
      color: var(--text);
      letter-spacing: -0.01em;
    }

    code {
      font-family: var(--mono);
      font-size: 0.86em;
      background: rgba(148, 163, 184, 0.12);
      color: #93c5fd;
      padding: 2px 6px;
      border-radius: 5px;
      border: 1px solid rgba(148, 163, 184, 0.12);
    }

    /* Badges */
    .badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11.5px;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.1);
      border: 1px solid var(--border);
      color: var(--muted);
      white-space: nowrap;
    }

    .badge::before {
      content: "";
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: currentColor;
      opacity: 0.85;
    }

    .badge.ok { background: var(--ok-bg); color: var(--ok-fg); border-color: var(--ok-bd); }
    .badge.warn { background: var(--warn-bg); color: var(--warn-fg); border-color: var(--warn-bd); }
    .badge.err { background: var(--err-bg); color: var(--err-fg); border-color: var(--err-bd); }
    .badge.pulse::before { animation: pulse 1.2s ease-in-out infinite; }

    @keyframes pulse {
      0%, 100% { opacity: 1; transform: scale(1); }
      50% { opacity: 0.35; transform: scale(0.75); }
    }

    /* Status line */
    .status-line {
      font-size: 12.5px;
      font-family: var(--mono);
      color: var(--muted);
      margin-bottom: 12px;
      min-height: 18px;
      word-break: break-all;
    }

    /* Form Controls */
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px 14px;
      margin-bottom: 12px;
    }

    .city-row {
      display: flex;
      gap: 10px;
      align-items: flex-end;
      flex-wrap: wrap;
    }

    .city-row > .grow { flex: 1 1 240px; }

    label {
      display: block;
      font-size: 11.5px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin-bottom: 6px;
    }

    input[type="text"],
    input[type="number"],
    select {
      width: 100%;
      padding: 9px 12px;
      border: 1px solid var(--border-strong);
      border-radius: 8px;
      font-size: 13.5px;
      background: var(--input-bg);
      color: var(--text);
      outline: none;
      transition: border-color 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }

    input::placeholder { color: #52627a; }

    input[type="text"]:focus,
    input[type="number"]:focus,
    select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-glow);
      background: #0c1424;
    }

    select {
      appearance: none;
      padding-right: 34px;
      background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%238494ac' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E");
      background-repeat: no-repeat;
      background-position: right 10px center;
      cursor: pointer;
    }

    select option {
      background: #0f1623;
      color: var(--text);
    }

    /* Buttons */
    .row-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin-top: 6px;
    }

    button {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 7px;
      padding: 9px 15px;
      border-radius: 8px;
      border: 1px solid rgba(96, 165, 250, 0.35);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      background: linear-gradient(180deg, #3b82f6 0%, #2563eb 100%);
      color: #fff;
      box-shadow: 0 2px 10px rgba(37, 99, 235, 0.28);
      transition: transform 0.1s ease, filter 0.15s ease, box-shadow 0.15s ease, background 0.15s ease;
    }

    button:hover:not(:disabled) {
      filter: brightness(1.08);
      box-shadow: 0 4px 16px rgba(59, 130, 246, 0.38);
    }

    button:active:not(:disabled) {
      transform: translateY(1px);
    }

    button.secondary {
      background: var(--surface-2);
      color: var(--text-dim);
      border-color: var(--border-strong);
      box-shadow: none;
    }

    button.secondary:hover:not(:disabled) {
      background: var(--surface-hover);
      color: var(--text);
      filter: none;
      box-shadow: none;
    }

    button.ghost {
      background: transparent;
      border-color: transparent;
      color: var(--muted);
      padding: 5px 9px;
      font-size: 12px;
      box-shadow: none;
    }

    button.ghost:hover:not(:disabled) {
      background: rgba(148, 163, 184, 0.1);
      color: var(--text);
      filter: none;
    }

    button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
      box-shadow: none;
    }

    /* Checkbox */
    .check {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 13px;
      color: var(--muted);
      margin: 0;
      text-transform: none;
      letter-spacing: 0;
      font-weight: 500;
      cursor: pointer;
      user-select: none;
    }

    .check:hover { color: var(--text-dim); }

    input[type="checkbox"] {
      width: 15px;
      height: 15px;
      accent-color: var(--accent);
      cursor: pointer;
      margin: 0;
    }

    /* City Summary Chips */
    .hint {
      font-size: 12.5px;
      color: var(--muted);
      margin-top: 12px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }

    .chip-group {
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }

    .chip {
      font-family: var(--mono);
      font-size: 11.5px;
      padding: 2px 8px;
      border-radius: 6px;
      background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.24);
      color: #7dd3fc;
    }

    .chip.mask {
      background: rgba(16, 185, 129, 0.1);
      border-color: rgba(16, 185, 129, 0.24);
      color: #6ee7b7;
    }

    /* Candidates Table */
    .table-wrap {
      margin-top: 14px;
      border: 1px solid var(--border);
      border-radius: 9px;
      overflow: hidden;
      background: var(--input-bg);
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }

    th, td {
      text-align: left;
      padding: 9px 11px;
      border-bottom: 1px solid var(--border);
    }

    th {
      color: var(--muted);
      font-weight: 600;
      font-size: 11.5px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      background: rgba(21, 30, 47, 0.75);
    }

    tbody tr { cursor: pointer; transition: background 0.12s ease; }
    tbody tr:last-child td { border-bottom: none; }
    tbody tr:hover { background: rgba(59, 130, 246, 0.09); }
    td.mono { font-family: var(--mono); font-size: 12px; color: var(--text-dim); }

    /* Execution Log Panel */
    .log-card {
      position: sticky;
      top: 20px;
      height: calc(100vh - 40px);
      min-height: 460px;
      max-height: 820px;
      display: flex;
      flex-direction: column;
      padding: 0;
      overflow: hidden;
      background: #0a0f1a;
      border-color: rgba(148, 163, 184, 0.18);
    }

    .term-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 12px 16px;
      background: rgba(21, 30, 47, 0.85);
      border-bottom: 1px solid var(--border);
    }

    .term-left {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .term-dots {
      display: inline-flex;
      gap: 6px;
    }

    .term-dots span {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: rgba(148, 163, 184, 0.25);
    }
    .term-dots span:nth-child(1) { background: #ef4444; opacity: 0.8; }
    .term-dots span:nth-child(2) { background: #f59e0b; opacity: 0.8; }
    .term-dots span:nth-child(3) { background: #10b981; opacity: 0.8; }

    .term-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--text-dim);
      font-family: var(--mono);
    }

    .term-right {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    pre.log {
      margin: 0;
      flex: 1;
      background: #060a12;
      color: #cbd5e1;
      padding: 14px 16px;
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.55;
      overflow-y: auto;
      white-space: pre-wrap;
      word-break: break-word;
    }

    /* Toast notification */
    .toast-wrap {
      position: fixed;
      right: 20px;
      bottom: 20px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      z-index: 100;
      pointer-events: none;
    }

    .toast {
      background: var(--surface-2);
      border: 1px solid var(--border-strong);
      color: var(--text);
      padding: 10px 14px;
      border-radius: 9px;
      font-size: 13px;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
      animation: slideIn 0.2s ease;
    }

    .toast.err { border-color: var(--err-bd); color: var(--err-fg); }
    .toast.ok { border-color: var(--ok-bd); color: var(--ok-fg); }

    @keyframes slideIn {
      from { opacity: 0; transform: translateY(8px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="brand-icon" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polygon points="1 6 1 22 8 18 16 22 23 18 23 2 16 6 8 2 1 6"></polygon>
          <line x1="8" y1="2" x2="8" y2="18"></line>
          <line x1="16" y1="6" x2="16" y2="22"></line>
        </svg>
      </div>
      <div>
        <h1>City Data Pipeline</h1>
        <p class="sub">Boundary, OSM road extraction, Landsat RGB imagery, and road mask rasterization</p>
      </div>
    </div>

    <div class="stepper" aria-label="Pipeline status">
      <span class="step-pill" id="pill1"><span class="s-dot"></span>1. Boundary</span>
      <span class="step-sep"></span>
      <span class="step-pill" id="pill2"><span class="s-dot"></span>2. Roads</span>
      <span class="step-sep"></span>
      <span class="step-pill" id="pill3"><span class="s-dot"></span>3. Landsat</span>
      <span class="step-sep"></span>
      <span class="step-pill" id="pill4"><span class="s-dot"></span>4. Mask</span>
    </div>
  </header>

  <div class="layout">
    <main class="steps-col">
      <!-- City Selector -->
      <section class="card city-card">
        <div class="city-row">
          <div class="grow">
            <label for="cityInput">Target City Folder</label>
            <input id="cityInput" type="text" list="existingCities" placeholder="e.g. ahmedabad, jaipur, pune" />
            <datalist id="existingCities"></datalist>
          </div>
          <button class="secondary" id="refreshBtn" type="button">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="23 4 23 10 17 10"></polyline>
              <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"></path>
            </svg>
            Check Existing Files
          </button>
        </div>
        <div class="hint" id="citySummary">Enter a city name to inspect saved assets under <code>Dataset/data/</code>.</div>
      </section>

      <!-- Step 1 -->
      <section class="card">
        <div class="step-head">
          <div class="step-title-wrap">
            <span class="step-num">1</span>
            <h2 class="step-title">Administrative Boundary <code>boundary.geojson</code></h2>
          </div>
          <span class="badge" id="bBadge">Not checked</span>
        </div>
        <div class="status-line" id="bStatus"></div>
        <div class="grid">
          <div>
            <label for="queryInput">Nominatim Place Query</label>
            <input id="queryInput" type="text" placeholder="e.g. Jaipur, Rajasthan, India" />
          </div>
          <div>
            <label for="adminLevelInput">OSM admin_level(s)</label>
            <input id="adminLevelInput" type="text" value="5,6" />
          </div>
          <div>
            <label for="relIdInput">Exact Relation ID (optional)</label>
            <input id="relIdInput" type="text" placeholder="e.g. 7902476" />
          </div>
        </div>
        <div class="row-actions">
          <button id="searchBoundaryBtn" type="button">Search Boundaries</button>
          <label class="check"><input type="checkbox" id="bOverwrite" /> Overwrite existing</label>
        </div>
        <div id="candidatesWrap" style="display:none;">
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th style="width:48px;">Pick</th><th style="width:70px;">Level</th><th style="width:130px;">OSM ID</th><th>Name</th></tr>
              </thead>
              <tbody id="candidatesBody"></tbody>
            </table>
          </div>
          <div class="row-actions" style="margin-top:12px;">
            <button id="saveBoundaryBtn" type="button">Save Selected Boundary</button>
            <button class="secondary" id="saveAllBoundaryBtn" type="button">Save All Matching</button>
          </div>
        </div>
      </section>

      <!-- Step 2 -->
      <section class="card">
        <div class="step-head">
          <div class="step-title-wrap">
            <span class="step-num">2</span>
            <h2 class="step-title">Historic &amp; Major Roads <code>osmium</code> + <code>ogr2ogr</code></h2>
          </div>
          <span class="badge" id="rBadge">Waiting</span>
        </div>
        <div class="status-line" id="rStatus"></div>
        <div class="grid">
          <div>
            <label for="pbfSelect">OSM PBF File (<code>Dataset/other_resources/</code>)</label>
            <select id="pbfSelect"></select>
          </div>
          <div>
            <label for="osmYearInput">OSM Snapshot Year</label>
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
          <div class="step-title-wrap">
            <span class="step-num">3</span>
            <h2 class="step-title">Landsat RGB Imagery (Google Earth Engine)</h2>
          </div>
          <span class="badge" id="lBadge">Waiting</span>
        </div>
        <div class="status-line" id="lStatus"></div>
        <div class="grid">
          <div>
            <label for="imageryYearInput">Landsat Imagery Year</label>
            <input id="imageryYearInput" type="number" min="1984" max="2035" value="2025" />
          </div>
          <div>
            <label for="cloudInput">Max Cloud Cover (%)</label>
            <input id="cloudInput" type="number" min="1" max="100" step="1" value="10" />
          </div>
          <div>
            <label for="projectInput">GEE Project ID</label>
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
          <div class="step-title-wrap">
            <span class="step-num">4</span>
            <h2 class="step-title">Rasterize Road Mask <code>road_mask_&lt;YY&gt;.tif</code></h2>
          </div>
          <span class="badge" id="mBadge">Waiting</span>
        </div>
        <div class="status-line" id="mStatus"></div>
        <div class="grid">
          <div>
            <label for="resInput">Pixel Resolution (meters)</label>
            <input id="resInput" type="number" min="1" step="1" value="30" />
          </div>
        </div>
        <div class="row-actions">
          <button id="runMaskBtn" type="button">Run Step 4: Rasterize Mask</button>
          <label class="check"><input type="checkbox" id="mOverwrite" /> Overwrite existing</label>
        </div>
      </section>
    </main>

    <!-- Sticky Execution Log -->
    <aside class="card log-card">
      <div class="term-head">
        <div class="term-left">
          <span class="term-dots" aria-hidden="true"><span></span><span></span><span></span></span>
          <span class="term-title">execution.log</span>
        </div>
        <div class="term-right">
          <button class="ghost" id="clearLogBtn" type="button">Clear</button>
          <span class="badge" id="jobBadge">Idle</span>
        </div>
      </div>
      <pre class="log" id="logBox">Ready. Select a city and run any pipeline step.</pre>
    </aside>
  </div>
</div>

<div class="toast-wrap" id="toastWrap"></div>

<script>
const $ = (id) => document.getElementById(id);
let state = { pbfs: [], candidates: [], jobRunning: false };
let pollTimer = null;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg, cls = "") {
  const wrap = $("toastWrap");
  const el = document.createElement("div");
  el.className = "toast" + (cls ? " " + cls : "");
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transition = "opacity 0.2s ease";
    setTimeout(() => el.remove(), 220);
  }, 3000);
}

function setBadge(id, text, cls = "") {
  const el = $(id);
  el.textContent = text;
  el.className = "badge" + (cls ? " " + cls : "");
}

function setPill(num, cls = "") {
  const el = $("pill" + num);
  if (el) el.className = "step-pill" + (cls ? " " + cls : "");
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
  dl.innerHTML = meta.cities.map((c) => `<option value="${esc(c)}"></option>`).join("");

  state.pbfs = meta.pbfs;
  const sel = $("pbfSelect");
  sel.innerHTML = meta.pbfs.map((p) =>
    `<option value="${esc(p.name)}">${esc(p.name)} (${p.size_mb} MB${p.year ? ", ~" + p.year : ""})</option>`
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
    setBadge("rBadge", "Waiting");
    setBadge("lBadge", "Waiting");
    setBadge("mBadge", "Waiting");
    [1, 2, 3, 4].forEach((n) => setPill(n, ""));
    $("bStatus").textContent = "";
    $("rStatus").textContent = "";
    $("lStatus").textContent = "";
    $("mStatus").textContent = "";
    $("citySummary").innerHTML = 'Enter a city name to inspect saved assets under <code>Dataset/data/</code>.';
    return;
  }
  if (!$("queryInput").value.trim()) {
    $("queryInput").placeholder = `${city}, India`;
  }
  const osmYear = $("osmYearInput").value || "";
  const imgYear = $("imageryYearInput").value || "";
  const st = await api(`/api/status?city=${encodeURIComponent(city)}&osm_year=${encodeURIComponent(osmYear)}&imagery_year=${encodeURIComponent(imgYear)}`);

  const imgChips = st.imagery_years.length
    ? st.imagery_years.map((y) => `<span class="chip">${esc(y)}</span>`).join("")
    : `<span style="color:var(--muted)">none</span>`;
  const maskChips = st.masks.length
    ? st.masks.map((m) => `<span class="chip mask">${esc(m)}</span>`).join("")
    : `<span style="color:var(--muted)">none</span>`;

  $("citySummary").innerHTML = `
    <span class="chip-group"><strong>Imagery:</strong> ${imgChips}</span>
    <span style="opacity:.3">|</span>
    <span class="chip-group"><strong>Masks:</strong> ${maskChips}</span>
  `;

  if (st.boundary.exists) {
    setBadge("bBadge", "Ready", "ok");
    setPill(1, "ok");
    $("bStatus").textContent = `${st.boundary.path} (${st.boundary.features} feature(s))`;
  } else {
    setBadge("bBadge", "Missing", "warn");
    setPill(1, "warn");
    $("bStatus").textContent = `Not found at ${st.boundary.path}`;
  }

  if (st.roads.valid) {
    setBadge("rBadge", "Ready", "ok");
    setPill(2, "ok");
    $("rStatus").textContent = `Found ${st.roads.pbf_name}, city_roads.geojson, major_roads.geojson`;
  } else if (st.roads.partial) {
    setBadge("rBadge", "Incomplete", "err");
    setPill(2, "err");
    $("rStatus").textContent = "Incomplete/empty outputs found — will overwrite automatically.";
  } else {
    setBadge("rBadge", "Not extracted");
    setPill(2, "");
    $("rStatus").textContent = `Target: Dataset/data/osm/${city}/${osmYear}/`;
  }

  if (st.landsat.exists) {
    setBadge("lBadge", "Ready", "ok");
    setPill(3, "ok");
    $("lStatus").textContent = `Found ${st.landsat.path} (${st.landsat.size_mb} MB)`;
  } else {
    setBadge("lBadge", "Not downloaded");
    setPill(3, "");
    $("lStatus").textContent = `Target: ${st.landsat.path}`;
  }

  if (st.mask.exists) {
    setBadge("mBadge", "Ready", "ok");
    setPill(4, "ok");
    $("mStatus").textContent = `Found ${st.mask.path} (${st.mask.size_mb} MB)`;
  } else {
    setBadge("mBadge", "Not rasterized");
    setPill(4, "");
    $("mStatus").textContent = `Target: ${st.mask.path}`;
  }
}

$("cityInput").addEventListener("change", refreshStatus);
$("cityInput").addEventListener("keydown", (e) => { if (e.key === "Enter") refreshStatus(); });
$("refreshBtn").addEventListener("click", refreshStatus);
$("pbfSelect").addEventListener("change", onPbfChange);
$("osmYearInput").addEventListener("change", refreshStatus);
$("imageryYearInput").addEventListener("change", refreshStatus);
$("clearLogBtn").addEventListener("click", () => { $("logBox").textContent = "Log cleared."; });

$("searchBoundaryBtn").addEventListener("click", async () => {
  const city = $("cityInput").value.trim();
  if (!city) return showToast("Enter a city folder name first.", "err");
  try {
    setBadge("bBadge", "Searching...", "warn pulse");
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
      <tr data-idx="${i}">
        <td><input type="checkbox" class="cand-chk" value="${i}" ${i === 0 ? "checked" : ""}></td>
        <td class="mono">${esc(c.admin_level)}</td>
        <td class="mono">${esc(c.osm_id)}</td>
        <td>${esc(c.name)}</td>
      </tr>
    `).join("");
    body.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", (e) => {
        if (e.target.tagName !== "INPUT") {
          const chk = tr.querySelector(".cand-chk");
          if (chk) chk.checked = !chk.checked;
        }
      });
    });
    $("candidatesWrap").style.display = "block";
    setBadge("bBadge", `${data.candidates.length} found`, "warn");
  } catch (err) {
    setBadge("bBadge", "Error", "err");
    $("logBox").textContent = `Boundary search error: ${err.message}`;
    showToast(err.message, "err");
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
    showToast(`Saved ${res.count} boundary feature(s).`, "ok");
    await refreshStatus();
  } catch (err) {
    setBadge("bBadge", "Error", "err");
    $("logBox").textContent = `Save boundary error: ${err.message}`;
    showToast(err.message, "err");
  }
}

$("saveBoundaryBtn").addEventListener("click", () => {
  const indices = [...document.querySelectorAll(".cand-chk:checked")].map((el) => Number(el.value));
  if (!indices.length) return showToast("Select at least one boundary row.", "err");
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
    setBadge("jobBadge", "Running", "warn pulse");
    setButtonsDisabled(true);
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(pollJob, 600);
  } catch (err) {
    setBadge("jobBadge", "Error", "err");
    $("logBox").textContent = `Error: ${err.message}`;
    showToast(err.message, "err");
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
    showToast(job.ok ? "Step completed successfully." : "Step failed — check log.", job.ok ? "ok" : "err");
    await refreshStatus();
  }
}

$("runRoadsBtn").addEventListener("click", () => {
  const city = $("cityInput").value.trim();
  if (!city) return showToast("Enter a city folder name first.", "err");
  startJob("/api/run/roads", {
    city,
    osm_file: $("pbfSelect").value,
    year: Number($("osmYearInput").value),
    overwrite: $("rOverwrite").checked,
  });
});

$("runLandsatBtn").addEventListener("click", () => {
  const city = $("cityInput").value.trim();
  if (!city) return showToast("Enter a city folder name first.", "err");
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
  if (!city) return showToast("Enter a city folder name first.", "err");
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