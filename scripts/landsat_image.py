import ee
import geemap
import os

PROJECT_ID = "dev-guild-454809-b2"
CITY_NAME = "trivandrum"


# Authenticate with Google Earth Engine
# ee.Authenticate()
ee.Initialize(project=PROJECT_ID)

# Load your city boundary from Earth Engine Assets
city = ee.FeatureCollection(
    f"projects/{PROJECT_ID}/assets/{CITY_NAME}"
)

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