"""Download an administrative boundary (admin_level 5 or 6) from OSM/Overpass
and save it as Dataset/data/osm/<city>/boundary.geojson.
"""
import argparse
import re
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union
from shapely.validation import make_valid

REPO_ROOT = Path(__file__).resolve().parent.parent
OSM_DIR = REPO_ROOT / "Dataset" / "data" / "osm"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
HEADERS = {"User-Agent": "Transportation_OELP_IITPKD/1.0"}


def lookup_place(query: str) -> dict:
    """Resolve a place name via Nominatim, returning its OSM info and coordinates."""
    resp = requests.get(
        NOMINATIM_URL,
        params={"q": query, "format": "jsonv2", "limit": 5},
        headers=HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    results = resp.json()
    if not results:
        raise ValueError(f"No place found in Nominatim for query: '{query}'")

    for item in results:
        if item.get("osm_type") == "relation":
            return item
    return results[0]


def build_overpass_query(
    admin_levels: list[str],
    relation_id: int | None = None,
    area_relation_id: int | None = None,
    lat: float | None = None,
    lon: float | None = None,
) -> str:
    """Build an Overpass QL query returning matching administrative boundary relations."""
    if relation_id is not None:
        return (
            f"[out:json][timeout:180];\n"
            f"relation({relation_id});\n"
            f"out geom;"
        )

    level_regex = "^(" + "|".join(re.escape(lvl) for lvl in admin_levels) + ")$"
    filters = f'["boundary"="administrative"]["admin_level"~"{level_regex}"]'
    parts = []

    if area_relation_id is not None:
        area_id = 3_600_000_000 + area_relation_id
        parts.append(f"  relation({area_relation_id}){filters};")
        parts.append(f"  area({area_id})->.searchArea;")
        parts.append(f"  relation(area.searchArea){filters};")

    if lat is not None and lon is not None:
        parts.append(f"  is_in({lat},{lon})->.containing;")
        parts.append(f"  relation(pivot.containing){filters};")

    if not parts:
        raise ValueError("Provide relation_id, area_relation_id, or (lat, lon).")

    body = "\n".join(parts)
    return f"[out:json][timeout:180];\n(\n{body}\n);\nout geom;"


def relation_to_geometry(element: dict):
    """Assemble an Overpass relation element (out geom) into a Polygon/MultiPolygon."""
    outer_lines = []
    inner_lines = []
    for member in element.get("members", []):
        if member.get("type") != "way":
            continue
        coords = [(pt["lon"], pt["lat"]) for pt in member.get("geometry", [])]
        if len(coords) < 2:
            continue
        line = LineString(coords)
        if member.get("role") == "inner":
            inner_lines.append(line)
        else:
            outer_lines.append(line)

    if not outer_lines:
        return None

    outer_polys = list(polygonize(unary_union(outer_lines)))
    if not outer_polys:
        return None
    geom = unary_union(outer_polys)

    if inner_lines:
        inner_polys = list(polygonize(unary_union(inner_lines)))
        if inner_polys:
            geom = geom.difference(unary_union(inner_polys))

    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
        return None
    return geom


def fetch_candidates(
    query: str,
    admin_levels: list[str],
    relation_id: int | None = None,
) -> gpd.GeoDataFrame:
    """Query Overpass for matching boundary relations and return a GeoDataFrame."""
    if relation_id is not None:
        overpass_ql = build_overpass_query(admin_levels, relation_id=relation_id)
    else:
        place = lookup_place(query)
        area_rel_id = (
            int(place["osm_id"]) if place.get("osm_type") == "relation" else None
        )
        lat = float(place["lat"]) if "lat" in place else None
        lon = float(place["lon"]) if "lon" in place else None
        overpass_ql = build_overpass_query(
            admin_levels, area_relation_id=area_rel_id, lat=lat, lon=lon
        )

    resp = requests.post(
        OVERPASS_URL, data=overpass_ql, headers=HEADERS, timeout=180
    )
    resp.raise_for_status()
    elements = resp.json().get("elements", [])

    rows = []
    seen_ids = set()
    for el in elements:
        if el.get("type") != "relation" or el.get("id") in seen_ids:
            continue
        geom = relation_to_geometry(el)
        if geom is None:
            continue
        seen_ids.add(el["id"])
        tags = el.get("tags", {})
        rows.append(
            {
                "@id": f"relation/{el['id']}",
                "name": tags.get("name", ""),
                "name:en": tags.get("name:en", ""),
                "admin_level": str(tags.get("admin_level", "")),
                "boundary": tags.get("boundary", ""),
                "geometry": geom,
            }
        )

    if not rows:
        raise ValueError(
            f"No administrative boundary geometries found for '{query}' "
            f"(admin_level={','.join(admin_levels)})."
        )

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    gdf["_lvl_sort"] = gdf["admin_level"].apply(
        lambda x: int(x) if x.isdigit() else 999
    )
    gdf = gdf.sort_values(["_lvl_sort", "name"]).drop(columns="_lvl_sort").reset_index(drop=True)
    return gdf


def choose_features(
    gdf: gpd.GeoDataFrame, select: str | None = None, save_all: bool = False
) -> gpd.GeoDataFrame:
    """Select one feature (by index, name, or prompt) or all features."""
    if save_all or len(gdf) == 1:
        return gdf

    print("\nMatching administrative boundaries:")
    print(f"{'#':<4} {'level':<7} {'osm_id':<18} {'name'}")
    print("-" * 60)
    for idx, row in gdf.iterrows():
        label = row["name"] or row["name:en"] or "(unnamed)"
        print(f"{idx:<4} {row['admin_level']:<7} {row['@id']:<18} {label}")

    choice = select
    if choice is None:
        choice = input("\nEnter index to save (or 'all' for all rows): ").strip()

    if choice.lower() == "all":
        return gdf
    if choice.isdigit():
        idx = int(choice)
        if 0 <= idx < len(gdf):
            return gdf.iloc[[idx]]
        raise IndexError(f"Index {idx} out of range (0..{len(gdf) - 1}).")

    mask = (gdf["name"].str.lower() == choice.lower()) | (
        gdf["name:en"].str.lower() == choice.lower()
    )
    if not mask.any():
        raise ValueError(f"No boundary matched name '{choice}'.")
    return gdf[mask]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch an OSM admin_level 5 or 6 boundary and save as boundary.geojson."
    )
    parser.add_argument(
        "city",
        help="City folder name under Dataset/data/osm/ (e.g. ahmedabad, pune)",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Place query for Nominatim (like QuickOSM 'In' box, e.g. 'Ahmedabad, Gujarat, India'). Defaults to <city>, India.",
    )
    parser.add_argument(
        "--admin-level",
        default="5,6",
        help="Comma-separated OSM admin_level(s) to fetch (default: 5,6)",
    )
    parser.add_argument(
        "--relation-id",
        type=int,
        default=None,
        help="Exact OSM relation ID (skips Nominatim lookup)",
    )
    parser.add_argument(
        "--select",
        default=None,
        help="Pick row by index (e.g. 0), exact name (e.g. 'Ahmedabad'), or 'all'",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="save_all",
        help="Save all matching boundaries without prompting",
    )
    parser.add_argument(
        "-O",
        "--overwrite",
        action="store_true",
        help="Overwrite existing Dataset/data/osm/<city>/boundary.geojson",
    )
    args = parser.parse_args()

    out_path = OSM_DIR / args.city / "boundary.geojson"
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Boundary already exists: {out_path} (pass --overwrite to replace it)"
        )

    admin_levels = [lvl.strip() for lvl in args.admin_level.split(",") if lvl.strip()]
    query = args.query or f"{args.city}, India"

    gdf = fetch_candidates(
        query=query,
        admin_levels=admin_levels,
        relation_id=args.relation_id,
    )
    selected = choose_features(gdf, select=args.select, save_all=args.save_all)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_file(out_path, driver="GeoJSON")
    print(f"\nSaved {len(selected)} boundary feature(s) to: {out_path}")


if __name__ == "__main__":
    main()
