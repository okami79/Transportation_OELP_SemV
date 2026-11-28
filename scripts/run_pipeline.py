"""End-to-end interactive (and CLI-driven) pipeline for preparing a city dataset:
  1. download_boundary.py      -> Dataset/data/osm/<city>/boundary.geojson
  2. download_historic_roads.py -> <city>_<YY>.osm.pbf, city_roads.geojson, major_roads.geojson
  3. landsat_image.py          -> Dataset/data/imagery/<city>/landsat_rgb_<imagery_year>.tif
  4. rasterize_roads.py        -> Dataset/data/masks/<city>/road_mask_<YY>.tif
"""
import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import download_boundary as db
import download_historic_roads as dhr
import landsat_image as li
import rasterize_roads as rr


def prompt_text(label: str, default: str | None = None) -> str:
    """Prompt the user for text input, returning default when input is blank."""
    suffix = f" [{default}]" if default is not None else ""
    while True:
        val = input(f"{label}{suffix}: ").strip()
        if val:
            return val
        if default is not None:
            return default


def prompt_yes_no(label: str, default_yes: bool = True) -> bool:
    """Prompt the user for a yes/no confirmation."""
    hint = "Y/n" if default_yes else "y/N"
    val = input(f"{label} [{hint}]: ").strip().lower()
    if not val:
        return default_yes
    return val in ("y", "yes")


def run_step_boundary(
    city: str,
    query: str | None,
    admin_level: str,
    relation_id: int | None,
    select: str | None,
    save_all: bool,
    overwrite: bool,
    interactive: bool,
) -> Path:
    print("\n=== Step 1/4: Administrative Boundary ===")
    boundary_path = db.OSM_DIR / city / "boundary.geojson"
    explicit_fetch = any([query is not None, relation_id is not None, select is not None, save_all])

    if boundary_path.is_file() and not overwrite and not explicit_fetch:
        if not interactive or prompt_yes_no(
            f"Found existing boundary at {boundary_path}. Use it?", default_yes=True
        ):
            return boundary_path
        overwrite = True

    if query is None and relation_id is None and interactive:
        query = prompt_text("Nominatim place query", default=f"{city}, India")
    elif query is None:
        query = f"{city}, India"

    if interactive and relation_id is None and select is None and not save_all:
        admin_level = prompt_text("OSM admin_level(s)", default=admin_level)

    levels = [lvl.strip() for lvl in admin_level.split(",") if lvl.strip()]
    gdf = db.fetch_candidates(query=query, admin_levels=levels, relation_id=relation_id)
    selected = db.choose_features(gdf, select=select, save_all=save_all)

    boundary_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        boundary_path.unlink(missing_ok=True)
    selected.to_file(boundary_path, driver="GeoJSON")
    print(f"Saved {len(selected)} boundary feature(s) to: {boundary_path}")
    return boundary_path


def choose_osm_file(osm_file: str | None, interactive: bool) -> str:
    """Return an OSM PBF filename/path, prompting from Dataset/other_resources if omitted."""
    if osm_file is not None:
        return osm_file
    if not interactive:
        raise ValueError("--osm-file is required in non-interactive mode.")

    pbfs = sorted(dhr.OTHER_RESOURCES_DIR.glob("*.osm.pbf"))
    if not pbfs:
        raise FileNotFoundError(f"No .osm.pbf files found in {dhr.OTHER_RESOURCES_DIR}")

    print("\nAvailable OSM PBF files in Dataset/other_resources:")
    for idx, p in enumerate(pbfs):
        size_mb = p.stat().st_size / 1e6
        try:
            yr = str(dhr.infer_year(p.name))
        except ValueError:
            yr = "?"
        print(f"  {idx:<3} {p.name:<30} ({size_mb:5.0f} MB, inferred year: {yr})")

    choice = prompt_text("Select PBF index or filename")
    if choice.isdigit():
        idx = int(choice)
        if 0 <= idx < len(pbfs):
            return pbfs[idx].name
        raise IndexError(f"Index {idx} out of range (0..{len(pbfs) - 1}).")
    return choice


def run_step_roads(
    city: str,
    osm_file: str | None,
    osm_year: int | None,
    overwrite: bool,
    interactive: bool,
) -> tuple[int, Path, Path, Path]:
    print("\n=== Step 2/4: Extract Historic Roads & Major Roads ===")
    chosen_file = choose_osm_file(osm_file, interactive=interactive)
    pbf_path = dhr.resolve_pbf(chosen_file)

    inferred_year = None
    try:
        inferred_year = dhr.infer_year(pbf_path.name)
    except ValueError:
        pass

    if osm_year is None:
        if interactive:
            default_yr = str(inferred_year) if inferred_year is not None else None
            osm_year = int(prompt_text("OSM snapshot year (4 digits)", default=default_yr))
        elif inferred_year is not None:
            osm_year = inferred_year
        else:
            raise ValueError("--osm-year is required when year cannot be inferred from PBF filename.")

    yy = f"{osm_year % 100:02d}"
    out_dir = dhr.OSM_DIR / city / str(osm_year)
    out_pbf = out_dir / f"{city}_{yy}.osm.pbf"
    city_roads = out_dir / "city_roads.geojson"
    major_roads = out_dir / "major_roads.geojson"

    all_exist = out_pbf.exists() and city_roads.exists() and major_roads.exists()
    valid_existing = (
        all_exist
        and out_pbf.stat().st_size > 200
        and city_roads.stat().st_size > 200
        and major_roads.stat().st_size > 0
    )
    if valid_existing and not overwrite:
        if not interactive or prompt_yes_no(
            f"Road outputs for {city}/{osm_year} already exist. Reuse them?", default_yes=True
        ):
            return osm_year, out_pbf, city_roads, major_roads
        overwrite = True
    elif any(p.exists() for p in (out_pbf, city_roads, major_roads)) and not overwrite:
        print(f"Found incomplete/empty road outputs for {city}/{osm_year}; regenerating...")
        overwrite = True

    pbf_out, city_out, major_out = dhr.extract_city_roads(
        city=city,
        osm_file=str(pbf_path),
        year=osm_year,
        overwrite=overwrite,
    )
    return osm_year, pbf_out, city_out, major_out


def run_step_landsat(
    city: str,
    osm_year: int,
    imagery_year: int | None,
    project_id: str,
    cloud_cover: float,
    overwrite: bool,
    interactive: bool,
) -> tuple[int, Path]:
    print("\n=== Step 3/4: Landsat RGB Imagery ===")
    if imagery_year is None:
        suggested = min(osm_year, 2025)
        if interactive:
            imagery_year = int(prompt_text("Landsat imagery year (4 digits)", default=str(suggested)))
        else:
            imagery_year = suggested

    out_path = li.REPO_ROOT / "Dataset" / "data" / "imagery" / city / f"landsat_rgb_{imagery_year}.tif"
    if out_path.exists() and out_path.stat().st_size > 0 and not overwrite:
        if not interactive or prompt_yes_no(
            f"Found existing Landsat image at {out_path}. Use it?", default_yes=True
        ):
            return imagery_year, out_path
        overwrite = True
    elif out_path.exists():
        overwrite = True

    downloaded = li.download_landsat_rgb(
        city_name=city,
        year=imagery_year,
        project_id=project_id,
        cloud_cover=cloud_cover,
        overwrite=overwrite,
    )
    return imagery_year, downloaded


def run_step_rasterize(
    city: str,
    osm_year: int,
    imagery_year: int,
    resolution: float,
    overwrite: bool,
    interactive: bool,
) -> Path:
    print("\n=== Step 4/4: Rasterize Road Mask ===")
    yy = f"{osm_year % 100:02d}"
    out_path = rr.MASKS_DIR / city / f"road_mask_{yy}.tif"

    if out_path.exists() and out_path.stat().st_size > 0 and not overwrite:
        if not interactive or prompt_yes_no(
            f"Found existing road mask at {out_path}. Keep it?", default_yes=True
        ):
            return out_path
        overwrite = True
    elif out_path.exists():
        overwrite = True

    return rr.rasterize_road_mask(
        city=city,
        osm_year=osm_year,
        imagery_year=imagery_year,
        resolution=resolution,
        overwrite=overwrite,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 4-step city preparation pipeline (prompts for any omitted arguments)."
    )
    parser.add_argument("--city", default=None, help="City folder name (e.g. ahmedabad, pune)")
    parser.add_argument("--query", default=None, help="Nominatim place query for boundary lookup")
    parser.add_argument("--admin-level", default="5,6", help="OSM admin_level(s) for boundary (default: 5,6)")
    parser.add_argument("--relation-id", type=int, default=None, help="Exact OSM relation ID for boundary")
    parser.add_argument("--select", default=None, help="Boundary index, name, or 'all'")
    parser.add_argument("--all", action="store_true", dest="save_all", help="Save all matching boundaries")
    parser.add_argument("--osm-file", default=None, help="OSM PBF filename in Dataset/other_resources/")
    parser.add_argument("--osm-year", type=int, default=None, help="4-digit OSM snapshot year")
    parser.add_argument("--imagery-year", type=int, default=None, help="4-digit Landsat imagery year")
    parser.add_argument("--project", default=li.DEFAULT_PROJECT_ID, help="Google Earth Engine project ID")
    parser.add_argument("--cloud-cover", type=float, default=10.0, help="Max Landsat CLOUD_COVER %% (default: 10)")
    parser.add_argument("--resolution", type=float, default=30.0, help="Mask pixel size in meters (default: 30)")
    parser.add_argument("-O", "--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Fail instead of prompting for missing inputs",
    )
    args = parser.parse_args()
    interactive = not args.non_interactive

    city = args.city
    if city is None:
        if not interactive:
            raise ValueError("--city is required in non-interactive mode.")
        city = prompt_text("City folder name (e.g. ahmedabad, pune)")

    boundary_path = run_step_boundary(
        city=city,
        query=args.query,
        admin_level=args.admin_level,
        relation_id=args.relation_id,
        select=args.select,
        save_all=args.save_all,
        overwrite=args.overwrite,
        interactive=interactive,
    )

    osm_year, out_pbf, city_roads, major_roads = run_step_roads(
        city=city,
        osm_file=args.osm_file,
        osm_year=args.osm_year,
        overwrite=args.overwrite,
        interactive=interactive,
    )

    imagery_year, landsat_path = run_step_landsat(
        city=city,
        osm_year=osm_year,
        imagery_year=args.imagery_year,
        project_id=args.project,
        cloud_cover=args.cloud_cover,
        overwrite=args.overwrite,
        interactive=interactive,
    )

    mask_path = run_step_rasterize(
        city=city,
        osm_year=osm_year,
        imagery_year=imagery_year,
        resolution=args.resolution,
        overwrite=args.overwrite,
        interactive=interactive,
    )

    print("\n=== Pipeline Complete ===")
    print(f"Boundary:    {boundary_path}")
    print(f"OSM PBF:     {out_pbf}")
    print(f"City roads:  {city_roads}")
    print(f"Major roads: {major_roads}")
    print(f"Landsat RGB: {landsat_path}")
    print(f"Road mask:   {mask_path}")


if __name__ == "__main__":
    main()
