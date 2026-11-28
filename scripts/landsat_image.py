import ee
import geemap
import geopandas as gpd
import os

PROJECT_ID = "dev-guild-454809-b2"
CITY_NAME = "ahmedabad"
BASE_DIR = "/home/peepeezii/Transportation_OELP_SemV"


# Authenticate with Google Earth Engine
# ee.Authenticate()
ee.Initialize(project=PROJECT_ID)

# Load your city boundary from local boundary.geojson
boundary_path = f"{BASE_DIR}/Dataset/data/osm/{CITY_NAME}/boundary.geojson"
gdf = gpd.read_file(boundary_path)
gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")
gdf = gdf[gdf.geometry.notna() & gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
gdf = gpd.GeoDataFrame(geometry=[gdf.geometry.union_all()], crs="EPSG:4326")
city = geemap.gdf_to_ee(gdf)

# Get Landsat 8 imagery for 2025
image = (
    ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
    .filterBounds(city)
    .filterDate("2025-01-01", "2025-12-31")
    .filter(ee.Filter.lt("CLOUD_COVER", 10))
    .median()
)

# Create RGB composite
rgb = (
    image.select(["SR_B4", "SR_B3", "SR_B2"])
    .multiply(0.0000275)
    .add(-0.2)
    .clip(city)
)

# Save directly to your local OELP directory
output_path = (
    f"/home/peepeezii/Transportation_OELP_SemV/"
    f"Dataset/data/imagery/{CITY_NAME}/landsat_rgb_2025.tif"
)

os.makedirs(os.path.dirname(output_path), exist_ok=True)

# Download the image in smaller tiles and merge them
geemap.download_ee_image(
    image=rgb,
    filename=output_path,
    scale=30,
    region=city.geometry(),
    crs="EPSG:4326",
    dtype="float32",
    overwrite=True,
    num_threads=4
)