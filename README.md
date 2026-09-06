# Transportation OELP – Dataset Structure

## Folder Structure

```text
Transportation_OELP_SemV
│
├── Dataset/
│    │
│    ├── data/
|    │   ├── imagery/
|    │   │   ├── bengaluru/
|    │   │   │   └── rgb_map.tif
|    │   │   ├── hyderabad/
|    │   │   │   └── rgb_map.tif
|    │   │   └── ...
|    │   │
|    │   ├── mask/
|    │   │   ├── bengaluru/
|    │   │   │   └── roadmask.tif
|    │   │   ├── hyderabad/
|    │   │   │   └── roadmask.tif
|    │   │   └── ...
|    │   │
|    │   └── osm/
|    │       ├── bengaluru/
|    │       │   └── Bengaluru.osm.pbf
|    │       ├── hyderabad/
|    │       │   └── hyderabad.osm.pbf
|    │       └── ...
|    │
     ├── splits/
│         └── manifest.csv\

|    ├── other_resources/
|    │   └── (reference files, boundaries, metadata, etc.)

|    │── models/
│           └── unet_resnet34_best.pt

|    └── scripts/
            └── 00_inspect.py
            ├── 01_rasterize_osm.py
            ├── 02_make_chips.py
            ├── 03_split_spatial.py
            ├── 04_train.py
            ├── 05_eval.py
            ├── 06_infer_mosaic.py
            └── 07_vectorize.py
    
|
├── Template_Monthly_Progress_Report.docx
```

## Training Files

For each city, the model is trained using:

- **Input image:** `Dataset/data/imagery/<City>/rgb_map.tif`
- **Ground truth mask:** `Dataset/data/mask/<City>/roadmask.tif`
