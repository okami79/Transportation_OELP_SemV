"""Rasterize major_roads.geojson into Dataset/data/masks/<city>/road_mask_<YY>.tif
using the spatial extent of landsat_rgb_<year>.tif (matching QGIS Rasterize settings).
"""
import argparse
from pathlib import Path
import re
import subprocess

import pyogrio
import rasterio
from rasterio.warp import transform_bounds

REPO_ROOT = Path(__file__).resolve().parent.parent
OSM_DIR = REPO_ROOT / "Dataset" / "data" / "osm"
IMAGERY_DIR = REPO_ROOT / "Dataset" / "data" / "imagery"
MASKS_DIR = REPO_ROOT / "Dataset" / "data" / "masks"


def find_landsat_image(city: str, osm_year: int, imagery_year: int | None = None) -> Path:
    """Find landsat_rgb_<year>.tif for a city, matching osm_year or closest available year."""
    city_imagery_dir = IMAGERY_DIR / city
    if not city_imagery_dir.is_dir():
        raise FileNotFoundError(f"Imagery directory not found: {city_imagery_dir}")

    if imagery_year is not None:
        p = city_imagery_dir / f"landsat_rgb_{imagery_year}.tif"
        if not p.is_file():
            raise FileNotFoundError(f"Reference Landsat image not found: {p}")
        return p

    exact = city_imagery_dir / f"landsat_rgb_{osm_year}.tif"
    if exact.is_file():
        return exact

    candidates: list[tuple[int, Path]] = []
    for p in sorted(city_imagery_dir.glob("landsat_rgb_*.tif")):
        m = re.search(r"landsat_rgb_((?:19|20)\d{2})\.tif$", p.name)
        if m:
            candidates.append((int(m.group(1)), p))

    if not candidates:
        raise FileNotFoundError(f"No landsat_rgb_<YYYY>.tif files found in {city_imagery_dir}")

    _, best_path = min(candidates, key=lambda item: (abs(item[0] - osm_year), -item[0]))
    return best_path


def compute_output_extent(landsat_path: Path, target_crs) -> tuple[float, float, float, float]:
    """Compute (xmin, ymin, xmax, ymax) of landsat_path transformed into target_crs."""
    with rasterio.open(landsat_path) as src:
        return transform_bounds(src.crs, target_crs, *src.bounds)


def rasterize_road_mask(
    city: str,
    osm_year: int,
    imagery_year: int | None = None,
    resolution: float = 30.0,
    burn_value: float = 1.0,
    nodata_value: float = 0.0,
    overwrite: bool = False,
    dry_run: bool = False,
) -> Path:
    """Rasterize Dataset/data/osm/<city>/<osm_year>/major_roads.geojson to road_mask_<YY>.tif."""
    vector_path = OSM_DIR / city / str(osm_year) / "major_roads.geojson"
    if not vector_path.is_file():
        raise FileNotFoundError(f"Vector file not found: {vector_path}")

    landsat_path = find_landsat_image(city, osm_year, imagery_year=imagery_year)
    yy = f"{osm_year % 100:02d}"
    out_dir = MASKS_DIR / city
    out_path = out_dir / f"road_mask_{yy}.tif"

    if out_path.exists() and not overwrite and not dry_run:
        raise FileExistsError(
            f"Output already exists: {out_path} (pass --overwrite to replace it)"
        )

    vec_info = pyogrio.read_info(str(vector_path))
    vec_crs = vec_info.get("crs") or "EPSG:4326"
    layer_name = str(pyogrio.list_layers(str(vector_path))[0][0])

    xmin, ymin, xmax, ymax = compute_output_extent(landsat_path, vec_crs)

    cmd = [
        "gdal_rasterize",
        "-l",
        layer_name,
        "-burn",
        str(burn_value),
        "-tr",
        str(resolution),
        str(resolution),
        "-a_nodata",
        str(nodata_value),
        "-te",
        str(xmin),
        str(ymin),
        str(xmax),
        str(ymax),
        "-ot",
        "Float32",
        "-of",
        "GTiff",
        str(vector_path),
        str(out_path),
    ]

    print(f"Reference imagery: {landsat_path}")
    print(f"Vector CRS:        {vec_crs}")
    print("Running:", " ".join(cmd))
    if dry_run:
        return out_path

    out_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        out_path.unlink(missing_ok=True)
    subprocess.run(cmd, check=True)
    print(f"Saved road mask to: {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rasterize major_roads.geojson to Dataset/data/masks/<city>/road_mask_<YY>.tif."
    )
    parser.add_argument("city", help="City folder name (e.g. ahmedabad, pune)")
    parser.add_argument(
        "year",
        type=int,
        help="4-digit OSM year folder under Dataset/data/osm/<city>/ (e.g. 2014, 2026)",
    )
    parser.add_argument(
        "--imagery-year",
        type=int,
        default=None,
        help="Year of landsat_rgb_<year>.tif for output extent (defaults to exact or closest year)",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=30.0,
        help="Output pixel size in georeferenced units (default: 30.0)",
    )
    parser.add_argument(
        "--burn",
        type=float,
        default=1.0,
        help="Fixed burn-in value for road pixels (default: 1.0)",
    )
    parser.add_argument(
        "--nodata",
        type=float,
        default=0.0,
        help="Output NoData / background value (default: 0.0)",
    )
    parser.add_argument(
        "-O",
        "--overwrite",
        action="store_true",
        help="Overwrite road_mask_<YY>.tif if it already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the gdal_rasterize command without running it",
    )
    args = parser.parse_args()

    rasterize_road_mask(
        city=args.city,
        osm_year=args.year,
        imagery_year=args.imagery_year,
        resolution=args.resolution,
        burn_value=args.burn,
        nodata_value=args.nodata,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
