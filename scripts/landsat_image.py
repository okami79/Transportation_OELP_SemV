"""Download an annual cloud-filtered Landsat RGB composite clipped to a city's boundary.geojson."""
import argparse
from pathlib import Path

import ee
import geemap
import geopandas as gpd

DEFAULT_PROJECT_ID = "dev-guild-454809-b2"
REPO_ROOT = Path(__file__).resolve().parent.parent


def landsat_source(year: int) -> tuple[str, list[str]]:
    """Return the Earth Engine Collection 2 L2 asset ID and RGB band names for a year."""
    if year >= 2013:
        return "LANDSAT/LC08/C02/T1_L2", ["SR_B4", "SR_B3", "SR_B2"]
    if year >= 2012:
        return "LANDSAT/LE07/C02/T1_L2", ["SR_B3", "SR_B2", "SR_B1"]
    return "LANDSAT/LT05/C02/T1_L2", ["SR_B3", "SR_B2", "SR_B1"]


def load_city_geometry(boundary_path: Path) -> gpd.GeoDataFrame:
    """Load boundary.geojson as a single dissolved EPSG:4326 polygon GeoDataFrame."""
    if not boundary_path.is_file():
        raise FileNotFoundError(f"Boundary file not found: {boundary_path}")

    gdf = gpd.read_file(boundary_path)
    gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")
    gdf = gdf[
        gdf.geometry.notna() & gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    ]
    if gdf.empty:
        raise ValueError(f"No Polygon/MultiPolygon geometries found in {boundary_path}")

    return gpd.GeoDataFrame(geometry=[gdf.geometry.union_all()], crs="EPSG:4326")


def download_landsat_rgb(
    city_name: str,
    year: int,
    project_id: str = DEFAULT_PROJECT_ID,
    cloud_cover: float = 10.0,
    overwrite: bool = False,
) -> Path:
    """Download a median Landsat RGB composite for (city_name, year) to Dataset/data/imagery/."""
    boundary_path = REPO_ROOT / "Dataset" / "data" / "osm" / city_name / "boundary.geojson"
    output_path = (
        REPO_ROOT / "Dataset" / "data" / "imagery" / city_name / f"landsat_rgb_{year}.tif"
    )

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path} (pass --overwrite to replace it)"
        )

    gdf = load_city_geometry(boundary_path)

    # ee.Authenticate()
    ee.Initialize(project=project_id)
    city = geemap.gdf_to_ee(gdf)

    collection_id, bands = landsat_source(year)
    image = (
        ee.ImageCollection(collection_id)
        .filterBounds(city)
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .filter(ee.Filter.lt("CLOUD_COVER", cloud_cover))
        .median()
    )

    rgb = image.select(bands).multiply(0.0000275).add(-0.2).clip(city)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    geemap.download_ee_image(
        image=rgb,
        filename=str(output_path),
        scale=30,
        region=city.geometry(),
        crs="EPSG:4326",
        dtype="float32",
        overwrite=True,
    )
    print(f"Saved Landsat RGB composite to: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download an annual Landsat RGB GeoTIFF clipped to Dataset/data/osm/<city>/boundary.geojson."
    )
    parser.add_argument("city", help="City folder name under Dataset/data/osm/ (e.g. ahmedabad)")
    parser.add_argument("year", type=int, help="4-digit target year (e.g. 2014, 2018, 2022, 2025)")
    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT_ID,
        help=f"Google Earth Engine project ID (default: {DEFAULT_PROJECT_ID})",
    )
    parser.add_argument(
        "--cloud-cover",
        type=float,
        default=10.0,
        help="Maximum scene CLOUD_COVER percentage (default: 10)",
    )
    parser.add_argument(
        "-O",
        "--overwrite",
        action="store_true",
        help="Overwrite output GeoTIFF if it already exists",
    )
    args = parser.parse_args()

    download_landsat_rgb(
        city_name=args.city,
        year=args.year,
        project_id=args.project,
        cloud_cover=args.cloud_cover,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
