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
|    ├── other_resources/
|    │   └── (reference files, boundaries, metadata, etc.)
|    │
|    └── scripts/
|        └── (preprocessing and utility scripts)
|
├── Template_Monthly_Progress_Report.docx
```

## Training Files

For each city, the model is trained using:

- **Input image:** `Dataset/data/imagery/<City>/rgb_map.tif`
- **Ground truth mask:** `Dataset/data/mask/<City>/roadmask.tif`
