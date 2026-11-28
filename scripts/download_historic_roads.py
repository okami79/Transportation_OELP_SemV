    import requests
import geopandas as gpd
import os

BOUNDARY = "../Dataset/data/osm/bengaluru/bengaluru_boundary.geojson"
DATE = "2010-01-01T00:00:00Z"

boundary = gpd.read_file(BOUNDARY)
xmin, ymin, xmax, ymax = boundary.total_bounds

query = f"""
[out:json][timeout:180][date:"{DATE}"];
(
  way["highway"]({ymin},{xmin},{ymax},{xmax});
);
out geom;
"""

response = requests.post(
    "https://overpass-api.de/api/interpreter",
    data=query,
    headers={"User-Agent": "Transportation_OELP_IITPKD/1.0"}
)

print(response.status_code)
response.raise_for_status()

os.makedirs("../Dataset/data/osm/bengaluru", exist_ok=True)

with open(f"../Dataset/data/osm/bengaluru/{DATE[:10]}.json", "w") as f:
    f.write(response.text)

print("Downloaded historical roads.")