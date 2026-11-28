"""Extract an OSM PBF snapshot for a city using its local boundary.geojson,
then export city_roads.geojson and major_roads.geojson via ogr2ogr.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

import geopandas as gpd
import pyogrio

REPO_ROOT = Path(__file__).resolve().parent.parent
OSM_DIR = REPO_ROOT / "Dataset" / "data" / "osm"
OTHER_RESOURCES_DIR = REPO_ROOT / "Dataset" / "other_resources"

MAJOR_HIGHWAYS = (
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
)
MAJOR_ROADS_WHERE = (
    "highway IN (" + ",".join(f"'{h}'" for h in MAJOR_HIGHWAYS) + ")"
)


def infer_year(osm_filename: str) -> int:
    """Infer a 4-digit year from filenames like ind_14.osm.pbf or india-180101.osm.pbf."""
    stem = osm_filename.removesuffix(".osm.pbf").removesuffix(".pbf")
    match_4 = re.search(r"(?<!\d)(20\d{2}|19\d{2})(?!\d)", stem)
    if match_4:
        return int(match_4.group(1))
    match_6 = re.search(r"(?<!\d)(\d{2})\d{4}(?!\d)", stem)
    if match_6:
        return 2000 + int(match_6.group(1))
    match_2 = re.search(r"(?<!\d)(\d{2})(?!\d)", stem)
    if match_2:
        return 2000 + int(match_2.group(1))
    raise ValueError(
        f"Could not infer year from '{osm_filename}'. Pass --year YYYY explicitly."
    )


def resolve_pbf(osm_file: str) -> Path:
    """Resolve an OSM PBF path inside Dataset/other_resources (or explicit path)."""
    candidate = Path(osm_file)
    if candidate.is_file():
        return candidate.resolve()

    for name in (osm_file, f"{osm_file}.osm.pbf"):
        p = OTHER_RESOURCES_DIR / name
        if p.is_file():
            return p

    available = sorted(p.name for p in OTHER_RESOURCES_DIR.glob("*.osm.pbf"))
    raise FileNotFoundError(
        f"OSM file '{osm_file}' not found in {OTHER_RESOURCES_DIR}.\n"
        f"Available files: {', '.join(available)}"
    )


def prepare_polygon_file(boundary_path: Path) -> tuple[Path, Path | None, str]:
    """Ensure the polygon file is EPSG:4326 and return (poly_path, tmp_path, utm_crs)."""
    gdf = gpd.read_file(boundary_path)
    gdf = gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf.to_crs("EPSG:4326")
    polys = gdf[
        gdf.geometry.notna() & gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    ]
    if polys.empty:
        raise ValueError(f"No Polygon/MultiPolygon geometries found in {boundary_path}")

    utm_crs = polys.estimate_utm_crs().to_string()

    if len(polys) == len(gdf) and len(polys) == 1:
        return boundary_path, None, utm_crs

    dissolved = gpd.GeoDataFrame(
        geometry=[polys.geometry.union_all()], crs="EPSG:4326"
    )
    fd, tmp_name = tempfile.mkstemp(suffix=".geojson", prefix="osmium_poly_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    dissolved.to_file(tmp_path, driver="GeoJSON")
    return tmp_path, tmp_path, utm_crs


def extract_city_roads(
    city: str,
    osm_file: str,
    year: int | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> tuple[Path, Path, Path]:
    boundary_path = OSM_DIR / city / "boundary.geojson"
    if not boundary_path.is_file():
        raise FileNotFoundError(f"Boundary file not found: {boundary_path}")

    pbf_path = resolve_pbf(osm_file)
    target_year = year if year is not None else infer_year(pbf_path.name)
    yy = f"{target_year % 100:02d}"

    out_dir = OSM_DIR / city / str(target_year)
    out_pbf = out_dir / f"{city}_{yy}.osm.pbf"
    city_roads_path = out_dir / "city_roads.geojson"
    major_roads_path = out_dir / "major_roads.geojson"

    if not overwrite and not dry_run:
        for existing in (out_pbf, city_roads_path, major_roads_path):
            if existing.exists():
                raise FileExistsError(
                    f"Output already exists: {existing} (pass --overwrite to replace it)"
                )

    poly_path, tmp_poly, utm_crs = prepare_polygon_file(boundary_path)
    try:
        extract_cmd = [
            "osmium",
            "extract",
            f"--polygon={poly_path}",
            str(pbf_path),
            "-o",
            str(out_pbf),
        ]
        if overwrite:
            extract_cmd.append("--overwrite")

        city_roads_cmd = [
            "ogr2ogr",
            "-f",
            "GeoJSON",
            str(city_roads_path),
            str(out_pbf),
            "lines",
        ]
        major_roads_cmd = [
            "ogr2ogr",
            "-f",
            "GeoJSON",
            "-t_srs",
            utm_crs,
            "-nln",
            "major_roads",
            "-where",
            MAJOR_ROADS_WHERE,
            str(major_roads_path),
            str(city_roads_path),
        ]

        print("Running:", " ".join(extract_cmd))
        print("Running:", " ".join(city_roads_cmd))
        print("Running:", " ".join(major_roads_cmd))
        if dry_run:
            return out_pbf, city_roads_path, major_roads_path

        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(extract_cmd, check=True)
        if overwrite:
            city_roads_path.unlink(missing_ok=True)
            major_roads_path.unlink(missing_ok=True)
        subprocess.run(city_roads_cmd, check=True)
        info = pyogrio.read_info(str(city_roads_path))
        if info["features"] == 0 or "highway" not in info["fields"]:
            raise ValueError(
                f"No highway features found in {pbf_path.name} inside {boundary_path} "
                f"(extracted {info['features']} features). Make sure you selected the "
                f"correct regional .osm.pbf file for '{city}'."
            )
        subprocess.run(major_roads_cmd, check=True)

        print(f"Saved extracted OSM PBF to: {out_pbf}")
        print(f"Saved all city roads to:    {city_roads_path}")
        print(f"Saved major roads to:       {major_roads_path}")
        return out_pbf, city_roads_path, major_roads_path
    finally:
        if tmp_poly is not None and tmp_poly.exists():
            tmp_poly.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a city's OSM PBF from Dataset/other_resources using boundary.geojson."
    )
    parser.add_argument("city", help="City folder name under Dataset/data/osm/ (e.g. ahmedabad)")
    parser.add_argument(
        "osm_file",
        help="OSM PBF filename in Dataset/other_resources/ (e.g. ind_14.osm.pbf or w_26.osm.pbf)",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="4-digit year for output folder/filename (inferred from osm_file if omitted)",
    )
    parser.add_argument(
        "-O",
        "--overwrite",
        action="store_true",
        help="Overwrite output .osm.pbf if it already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved osmium command without running it",
    )
    args = parser.parse_args()

    extract_city_roads(
        city=args.city,
        osm_file=args.osm_file,
        year=args.year,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
