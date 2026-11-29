# Historic Road Network Evolution from Satellite Images

**Project ID:** P147 — Open Ended Lab Project (OELP), IIT Palakkad (Semester V)  
**Team:** Satyam Rao (102401029) & Prachurjya Pratim Goswami (102401023)
**Mentor:** Dr. B. K. Bhavathrathan

---

## 1. Overview & Research Questions

This repository implements an end-to-end geospatial deep learning pipeline for extracting major road networks from 30 m Landsat RGB satellite imagery and reconstructing multi-year road network evolution across Indian cities.

Because historical OpenStreetMap (OSM) snapshots in Indian cities are incomplete, training directly on historical OSM introduces severe false negatives. Instead, this pipeline trains a **U-Net (ResNet-34 encoder)** exclusively on **contemporary (~2025) Landsat imagery** paired with **contemporary OSM major-road labels** (`motorway` through `tertiary`), and evaluates three research questions:

1. **Spatial Generalization:** Does a model trained on contemporary cities accurately extract major roads in a completely unseen held-out city (`test_city`) and geographically held-out 7.7 km blocks (`test_block`)?
2. **Temporal Generalization:** When applied without retraining to historical imagery (e.g., 2014, 2018, 2022) aligned onto the exact same 30 m grid, does the model retain high recall on the roads recorded in historical OSM snapshots?
3. **Network Growth Reconstruction:** Can multi-year centre-line predictions quantify urban road length growth, new road construction, and year-to-year network stability (churn and flicker) over a decade?

---

## 2. Repository Structure

```text
Transportation_OELP_SemV/
├── README.md
├── Template_Monthly_Progress_Report.docx
└── Dataset/
    ├── data/
    │   ├── imagery/                           # Raw multi-year Landsat RGB GeoTIFFs
    │   │   ├── bengaluru/
    │   │   │   ├── landsat_rgb_2014.tif
    │   │   │   ├── landsat_rgb_2018.tif
    │   │   │   ├── landsat_rgb_2022.tif
    │   │   │   └── landsat_rgb_2025.tif
    │   │   └── <city>/
    │   │       └── landsat_rgb_<YYYY>.tif
    │   └── osm/                               # OSM extracts & optional city boundaries
    │       ├── bengaluru/
    │       │   ├── Bengaluru.osm.pbf          # Or major_roads.geojson / city_roads.geojson
    │       │   ├── boundary.geojson           # Optional city clipping polygon
    │       │   └── <YYYY>/                    # Optional historical OSM snapshots
    │       └── <city>/
    │           └── ...
    │
    ├── derived/                               # [Step 01] Aligned 30 m UTM rasters & labels
    │   └── <city>/
    │       ├── grid.json                      # Canonical 30 m UTM grid from reference year
    │       └── <YYYY>/
    │           ├── image.tif                  # Reprojected uint8 RGB (2–98% percentile stretch)
    │           ├── valid.tif                  # Valid pixel + boundary mask
    │           ├── label.tif                  # Rasterized road mask (0, 1, 2, 255)
    │           └── meta.json                  # Stretch limits, valid %, road %, buffer metadata
    │
    ├── tiles/                                 # [Step 02] Reference-year 128x128 chips
    │   └── <city>.npz                         # images (N,128,128,3) uint8, labels (N,128,128) uint8
    │
    ├── splits/                                # [Steps 02–03] Leak-free geographic splits
    │   ├── chips_index.csv                    # All extracted chips and road/valid fractions
    │   ├── blocks.csv                         # 256x256 px (7.7 km) spatial block assignments
    │   └── manifest.csv                       # Final chip-level split manifest
    │
    ├── models/                                # [Step 04] Trained model artifacts
    │   ├── unet_best.pt                       # Checkpoint with highest validation IoU
    │   ├── train_summary.json                 # Best epoch, threshold, hyperparameters & metrics
    │   └── train_log.csv                      # Per-epoch train/val loss, IoU, F1, P, R, LR
    │
    ├── predictions/                           # [Steps 05–07] Heatmaps, metrics, change & vectors
    │   ├── <city>/
    │   │   ├── <YYYY>/
    │   │   │   ├── heatmap.tif                # Continuous road probability raster [0, 1]
    │   │   │   └── roads.geojson              # Vectorized road centre-lines (EPSG:4326)
    │   │   └── change/
    │   │       ├── first_year.tif             # Earliest persistent year per current road pixel
    │   │       └── change_<past>_<ref>.tif    # Tolerance change map (1=both, 2=new, 3=lost)
    │   ├── metrics.csv                        # Per-city, per-year, per-split evaluation scores
    │   ├── metrics_summary.json               # Pooled reference & past-year summary
    │   ├── growth_summary.csv                 # Multi-year centre-line km, new/lost km & churn %
    │   ├── road_age_summary.csv               # Current road km grouped by first year detected
    │   └── road_length_summary.csv            # Vectorized predicted km vs. OSM km
    │
    ├── qc/                                    # [Steps 00–06] Diagnostic previews & plots
    ├── runs/                                  # Optional archived runs (with note.txt)
    ├── site/                                  # [Steps 08–09] Interactive HTML results dashboard
    │
    └── scripts/
        ├── config.py                          # Paths, hyperparameters, splits & OSM tags
        ├── common.py                          # Shared geospatial I/O, model & metric helpers
        ├── 00_inspect.py                      # Read-only imagery & label audit
        ├── 01_rasterize_osm.py                # UTM reprojection, alignment & OSM label burning
        ├── 02_make_chips.py                   # 128x128 chip extraction (reference year only)
        ├── 03_split_spatial.py                # Spatial block & city-level holdout splitting
        ├── 04_train.py                        # U-Net training with BCE+Dice & threshold search
        ├── 05_eval.py                         # Whole-city sliding-window inference & scoring
        ├── 06_infer_mosaic.py                 # Multi-year centre-line growth, churn & age analysis
        ├── 07_vectorize.py                    # Skeleton graph tracing to GeoJSON LineStrings
        ├── 08_build_site.py                   # Static & standalone HTML report generator
        └── 09_serve_site.py                   # Auto-reloading local web server for results
```

---

## 3. Environment Setup

### Prerequisites
* Python 3.10+
* CUDA-capable GPU recommended for `04_train.py` and `05_eval.py` (automatically falls back to CPU if unavailable)

### Installation
```bash
pip install numpy pandas rasterio geopandas shapely pyosmium affine scipy scikit-image matplotlib torch segmentation-models-pytorch
```

### Platform & Offline Notes
* **Windows GDAL/Expat Compatibility:** Pipeline scripts (`00`–`07`) explicitly import `xml.parsers.expat` prior to `rasterio` and `matplotlib` to prevent `DLL load failed while importing pyexpat` conflicts on Windows.
* **Offline Training:** By default, `04_train.py` loads ImageNet-pretrained weights for the ResNet-34 encoder. To train without internet access, set `OELP_NO_PRETRAINED=1` before running `04_train.py`:
  ```bash
  export OELP_NO_PRETRAINED=1   # Linux/macOS
  set OELP_NO_PRETRAINED=1      # Windows CMD
  ```

---

## 4. Input Data Requirements

Place raw city inputs inside `Dataset/data/` before running the pipeline:

1. **Satellite Imagery (`Dataset/data/imagery/<city>/`):**
   * GeoTIFF filenames must contain a 4-digit year (e.g., `landsat_rgb_2025.tif`, `landsat_rgb_2014.tif`); undated `.tif` files are ignored.
   * Each raster must contain $\ge 3$ bands (RGB), ~30 m pixel resolution (`20–40 m`), and $\ge 20\%$ valid non-nodata pixels.
   * For every city, the **latest available year** is designated as the **reference year** and defines the canonical 30 m UTM grid (`grid.json`), onto which all earlier years are warped via bilinear resampling.
2. **OpenStreetMap Labels & Boundaries (`Dataset/data/osm/<city>/`):**
   * Supports `.osm.pbf` extracts (parsed via `osmium`), `major_roads.geojson` / `city_roads.geojson`, or pre-rasterized binary mask rasters.
   * Optional `boundary.geojson`: pixels outside the city boundary are marked invalid (`255`) so incomplete OSM extracts outside city limits do not penalize precision.
   * Optional historical OSM snapshots under `Dataset/data/osm/<city>/<YYYY>/` enable historical recall evaluation in `05_eval.py`.

---

## 5. Methodology

### Label Encoding (`01_rasterize_osm.py`)
OSM road geometries are reprojected to the city's UTM zone, buffered by `ROAD_BUFFER_M`, and rasterized into `label.tif` (`nodata=255`):
* `1` — **Target Major Roads:** `motorway` through `tertiary` (`TARGET_HIGHWAYS`).
* `2` — **Ignored Minor Roads:** `residential`, `service`, etc. (`IGNORE_HIGHWAYS`), excluded from both loss computation and evaluation metrics because minor streets are narrower than 30 m pixels.
* `0` — **Background.**
* `255` — **Invalid / Outside Boundary.**

### Leak-Free Geographic Splitting (`02_make_chips.py` & `03_split_spatial.py`)
* Only **reference-year** rasters are sliced into `128 × 128` pixel chips (`3.84 km × 3.84 km`, stride `64 px`), keeping zero-road chips so the network learns negative urban and rural background.
* Entire cities listed in `TEST_CITIES` in `config.py` are held out as `test_city`.
* Remaining cities are divided into `256 × 256` pixel (`7.7 km`) spatial blocks, sorted by road density, and stratified into `train`, `val`, and `test_block`. Chips straddling boundaries between different splits (`dropped_border`) are discarded so zero pixels are shared between training and evaluation.

### Model Specification & Training (`04_train.py`)
* **Architecture:** U-Net (`128 × 128` RGB input $\rightarrow$ `128 × 128` logits $\rightarrow$ sigmoid road probability map)
* **Encoder:** ResNet-34 (ImageNet-pretrained, normalized with ImageNet mean/std)
* **Framework:** PyTorch & `segmentation_models_pytorch` (with CUDA Automatic Mixed Precision)
* **Augmentations:**
  * Random 90° rotations ($k \in \{0, 1, 2, 3\}$)
  * Random horizontal flips ($p = 0.5$)
  * Mild radiometric jitter ($p = 0.5$): random gain $\in [0.9, 1.1]$ and brightness bias $\in [-10, 10]$, clipped to `[0, 255]`, to simulate multi-date imagery variations
* **Sampling & Loss:** `WeightedRandomSampler` (oversampling road-containing chips ~3×) trained with `0.5 × BCE (with sqrt class-imbalance pos_weight clipped to [1, 30]) + 0.5 × Dice` loss masked strictly to pixels with label `0` or `1` (ignoring classes `2` and `255`)
* **Optimization & Selection:** AdamW optimizer with `ReduceLROnPlateau` scheduler and early stopping; the checkpoint (`models/unet_best.pt`) and optimal binarization threshold (`0.05–0.95`) are selected by peak validation IoU

### Evaluation & Temporal Analysis (`05_eval.py`, `06_infer_mosaic.py`, `07_vectorize.py`)
* **Strict vs. Relaxed Metrics (`05_eval.py`):** Evaluates overlapping sliding-window heatmaps across whole cities using exact pixel IoU, Precision, Recall, F1, baseline random `chance` (`road_share`), and **1-pixel (30 m) relaxed** Precision, Recall, and F1.
* **Centre-Line Growth, Churn & Flicker (`06_infer_mosaic.py`):** Applies `3 × 3` morphological closing and skeletonization to extract 1-pixel road centre-lines across aligned years, computing year-to-year `churn_pct` within a `CHANGE_TOL_PX` tolerance, `first_year.tif` persistence maps, and `flicker` (road segments detected in the earliest year, missed in an intermediate year, and re-detected later).
* **Graph Vectorization (`07_vectorize.py`):** Traces skeleton junctions and endpoints (degree $\neq 2$) as well as closed loops into ordered pixel paths, filters short fragments (`< MIN_SEGMENT_PX`), simplifies geometries (`0.5 × TARGET_RES_M`), and exports `roads.geojson` in `EPSG:4326` alongside `road_length_summary.csv`.

---

## 6. End-to-End Pipeline Execution

Run all commands from the `Dataset/` directory:

| Step | Command | Purpose & Outputs |
| :--- | :--- | :--- |
| **00. Inspect** | `python scripts/00_inspect.py` | Read-only audit of imagery CRS, resolution, valid pixel %, and OSM coverage. Writes `qc/00_inventory.csv` and `qc/00_<city>_<year>_preview.png`. |
| **01. Align & Rasterize** | `python scripts/01_rasterize_osm.py`<br>`python scripts/01_rasterize_osm.py bengaluru --year 2014` | Reprojects imagery onto each city's 30 m UTM grid and burns OSM labels. Writes `derived/<city>/<year>/*.tif` and `qc/01_<city>_<year>_labels.png`. |
| **02. Make Chips** | `python scripts/02_make_chips.py` | Slices reference-year rasters into `128 × 128` chips. Writes `tiles/<city>.npz` and `splits/chips_index.csv`. |
| **03. Spatial Split** | `python scripts/03_split_spatial.py` | Assigns `train`, `val`, `test_block`, and `test_city` splits by `256 × 256` px blocks. Writes `splits/manifest.csv`, `splits/blocks.csv`, and `qc/03_split_map.png`. |
| **04. Train** | `python scripts/04_train.py`<br>`python scripts/04_train.py --epochs 5` | Trains U-Net (ResNet-34) with AMP and ReduceLROnPlateau. Writes `models/unet_best.pt`, `train_summary.json`, `train_log.csv`, and `qc/04_training_curves.png`. |
| **05. Evaluate** | `python scripts/05_eval.py`<br>`python scripts/05_eval.py --reuse` | Runs whole-city sliding-window inference across all cities/years and computes strict & 30 m relaxed metrics. Writes `predictions/metrics.csv`, `metrics_summary.json`, and `qc/05_*.png`. |
| **06. Temporal Growth** | `python scripts/06_infer_mosaic.py`<br>`python scripts/06_infer_mosaic.py bengaluru` | Computes multi-year centre-line length, new/lost km, churn %, flicker, and road age rasters. Writes `growth_summary.csv`, `road_age_summary.csv`, `change/*.tif`, and `qc/06_<city>_timeline.png`. |
| **07. Vectorize** | `python scripts/07_vectorize.py`<br>`python scripts/07_vectorize.py bengaluru` | Converts probability heatmaps into topological GeoJSON road networks (`roads.geojson`) and compares predicted vs. OSM km (`road_length_summary.csv`). |
| **08. Build Report** | `python scripts/08_build_site.py`<br>`python scripts/08_build_site.py --standalone` | Compiles metrics, SVG charts, verdicts, and QC figures into `site/index.html` (or a self-contained `site/report_standalone.html`). |
| **09. Live Dashboard** | `python scripts/09_serve_site.py --port 8000` | Serves `site/` locally at `http://127.0.0.1:8000/` and watches `qc/`, `models/`, `predictions/`, `splits/`, and `runs/` to auto-rebuild on changes. |

---

## 7. Experiment Tracking & Automated Verdicts

* **Archived Runs:** Copy `models/`, `predictions/`, and an optional `note.txt` into `Dataset/runs/<run_name>/` to populate the comparative **Experiments** table when running `08_build_site.py`.
* **Automated Verdict Rules:** The generated report evaluates three built-in rules across the pipeline outputs:
  * *Spatial generalization:* Supported if `test_city` relaxed F1 is within `0.05` of `test_block` relaxed F1 and precision is at least `1.5×` random chance.
  * *Temporal generalization:* Supported if recall in every past year remains within `0.10` of the city's reference-year recall.
  * *Growth reliability:* Supported if detected road length increases monotonically across periods with `≤ 5%` average year-to-year churn (partly supported if length rises with higher churn).

---

## 8. Known Limitations & Planned Improvements

* **Inter-Annual Radiometric Noise & Churn:** Seasonal differences (monsoon vs. dry-season vegetation/cloud cover) and sensor variations across historical Landsat scenes cause year-to-year prediction fluctuations (`churn_pct` and `flicker`). Re-exporting every year as a **dry-season (Nov–Mar) median composite** using consistent Landsat surface reflectance products is the primary next step.
* **30 m Spatial Resolution Ceiling:** At 30 m per pixel, major roads span 1–2 pixels, meaning the model relies partially on surrounding built-up texture and cannot recover narrow residential streets. Future experiments include testing **15 m pan-sharpened Landsat 8/9** imagery and calibrating probability thresholds per year.
* **Historical Ground Truth Coverage:** Because historical OSM under-reports existing roads, past-year precision scores are pessimistic. Adding multi-city historical imagery/OSM and hand-digitized validation patches for 2014 will provide an unbiased historical precision benchmark.
````[cite: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]