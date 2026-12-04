"""
PPMX (Pompeii Archival Spatial Analysis) - Artwork-to-Room Spatial Join
Script: join_artworks_to_graph.py

Description:
Spatially joins archived PPM artworks (from the 35 query JSON dumps) to the
segmented domestic room polygons in rooms_v3_wgs84.geojson, attaches each
room's computed network metrics from frontend_graph_data.json (Eigenvector,
HITS Hub/Authority, Betweenness, Closeness, Degree, Step Depth), and exports:
  1. artworks_with_metrics.csv     -> Full tabular dataset for correlation analysis
  2. room_artworks_index.json      -> Compact node_id lookup for Map.svelte popups
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from shapely.geometry import Point, shape
from shapely.strtree import STRtree


# Approximate meters per degree at Pompeii's latitude (~40.75° N)
METERS_PER_DEG = 97_000.0


def load_domestic_rooms(rooms_path: Path, graph_nodes: dict) -> tuple[list, list, STRtree]:
    with open(rooms_path, "r", encoding="utf-8") as f:
        rooms_gj = json.load(f)

    room_geoms = []
    room_ids = []
    for feat in rooms_gj.get("features", []):
        nid = feat.get("properties", {}).get("node_id")
        if nid in graph_nodes:
            geom = shape(feat["geometry"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            room_geoms.append(geom)
            room_ids.append(nid)

    return room_geoms, room_ids, STRtree(room_geoms)


def match_room_geometry(
    gj: dict,
    room_geoms: list,
    room_ids: list,
    tree: STRtree,
    max_nearest_m: float = 5.0,
) -> tuple[int | None, str, float]:
    geom = shape(gj["geometry"])
    if not geom.is_valid:
        geom = geom.buffer(0)

    c = gj.get("properties", {}).get("centroid")
    pt = Point(c["lon"], c["lat"]) if (c and "lon" in c and "lat" in c) else geom.centroid

    # Tier 1: Largest polygon overlap area with a domestic room
    best_idx = None
    best_overlap = 0.0
    for idx in tree.query(geom):
        inter = geom.intersection(room_geoms[idx])
        if not inter.is_empty and inter.area > best_overlap:
            best_overlap = inter.area
            best_idx = int(idx)

    if best_idx is not None:
        return room_ids[best_idx], "polygon_overlap", 0.0

    # Tier 2: Centroid point-in-polygon fallback
    for idx in tree.query(pt):
        if room_geoms[idx].contains(pt):
            return room_ids[int(idx)], "point_in_polygon", 0.0

    # Tier 3: Nearest domestic room within max_nearest_m (minor georef drift)
    nearest_idx = int(tree.nearest(pt))
    dist_m = geom.distance(room_geoms[nearest_idx]) * METERS_PER_DEG
    if dist_m <= max_nearest_m:
        return room_ids[nearest_idx], f"nearest_{int(max_nearest_m)}m", round(dist_m, 3)

    return None, "unmatched", round(dist_m, 3)


def run_spatial_join(
    queries_dir: str,
    rooms_file: str,
    graph_file: str,
    output_csv: str,
    output_index: str,
    max_nearest_m: float = 5.0,
    max_popup_items: int = 10,
) -> None:
    queries_path = Path(queries_dir)
    rooms_path = Path(rooms_file)
    graph_path = Path(graph_file)
    csv_path = Path(output_csv)
    index_path = Path(output_index)

    query_files = sorted(queries_path.glob("ppmx_ai-vision-vectors_query_result-*.json"))
    if not query_files:
        raise FileNotFoundError(f"No query result JSON files found in: {queries_path.resolve()}")

    print("[1/4] Loading network graph metrics...")
    with open(graph_path, "r", encoding="utf-8") as f:
        graph_data = json.load(f)
    graph_nodes = {n["id"]: n for n in graph_data.get("nodes", [])}
    print(f"      -> Loaded {len(graph_nodes)} domestic graph nodes.")

    print("[2/4] Loading room polygons & building spatial R-tree index...")
    room_geoms, room_ids, tree = load_domestic_rooms(rooms_path, graph_nodes)
    print(f"      -> Indexed {len(room_geoms)} domestic room polygons.")

    print(f"[3/4] Joining artworks from {len(query_files)} query files...")
    loc_cache: dict[str, tuple[int | None, str, float]] = {}
    match_counts = Counter()
    scope_counts = Counter()
    csv_rows = []
    room_index = defaultdict(lambda: {"count": 0, "ppm_names": set(), "items": []})

    for qf in query_files:
        with open(qf, "r", encoding="utf-8") as f:
            items = json.load(f)

        for it in items:
            art_id = it.get("id", "")
            loc = it.get("location") or {}
            gj = loc.get("geojson") or {}
            props = gj.get("properties") or {}
            scope = props.get("scope", "unknown")
            ppm_name = props.get("name", "")
            centroid = props.get("centroid") or {}
            caption = (it.get("caption_en") or "").replace("\r", " ").replace("\n", " ").strip()

            scope_counts[scope] += 1

            node_id = None
            match_method = "skipped_coarse_scope"
            match_dist_m = ""

            if scope == "room" and gj.get("geometry"):
                cache_key = ppm_name or art_id
                if cache_key not in loc_cache:
                    loc_cache[cache_key] = match_room_geometry(
                        gj, room_geoms, room_ids, tree, max_nearest_m=max_nearest_m
                    )
                node_id, match_method, dist_m = loc_cache[cache_key]
                match_dist_m = dist_m

            match_counts[match_method] += 1
            node = graph_nodes.get(node_id) if node_id is not None else None

            csv_rows.append(
                {
                    "artwork_id": art_id,
                    "volume": it.get("volume", ""),
                    "page": it.get("page", ""),
                    "image_url": it.get("imageURL", ""),
                    "regio": loc.get("regio", ""),
                    "insula": loc.get("insula", ""),
                    "property": loc.get("property", ""),
                    "room_label": loc.get("room", ""),
                    "ppm_location_name": ppm_name,
                    "location_scope": scope,
                    "lat": centroid.get("lat", ""),
                    "lon": centroid.get("lon", ""),
                    "match_method": match_method,
                    "match_dist_m": match_dist_m,
                    "node_id": node_id if node_id is not None else "",
                    "parent_room_id": node.get("parent_room_id", "") if node else "",
                    "house_id": node.get("house_id", "") if node else "",
                    "house_room_count": node.get("house_room_count", "") if node else "",
                    "area_m2": node.get("area_m2", "") if node else "",
                    "is_entrance": node.get("is_entrance", "") if node else "",
                    "step_depth": node.get("step_depth", "") if node else "",
                    "degree": node.get("degree", "") if node else "",
                    "degree_centrality": node.get("degree_centrality", "") if node else "",
                    "betweenness_centrality": node.get("betweenness_centrality", "") if node else "",
                    "closeness_centrality": node.get("closeness_centrality", "") if node else "",
                    "eigenvector_centrality": node.get("eigenvector_centrality", "") if node else "",
                    "hub_score": node.get("hub_score", "") if node else "",
                    "authority_score": node.get("authority_score", "") if node else "",
                    "caption_en": caption,
                }
            )

            if node_id is not None:
                entry = room_index[str(node_id)]
                entry["count"] += 1
                if ppm_name:
                    entry["ppm_names"].add(ppm_name)
                if len(entry["items"]) < max_popup_items:
                    entry["items"].append(
                        {
                            "id": art_id,
                            "volume": it.get("volume"),
                            "page": it.get("page"),
                            "imageURL": it.get("imageURL"),
                            "caption": caption[:140] + ("..." if len(caption) > 140 else ""),
                        }
                    )

    print("[4/4] Writing outputs...")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    serializable_index = {
        nid: {
            "count": info["count"],
            "ppm_names": sorted(info["ppm_names"]),
            "items": info["items"],
        }
        for nid, info in room_index.items()
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(serializable_index, f, separators=(",", ":"))

    total = len(csv_rows)
    room_total = scope_counts["room"]
    matched_room = sum(v for k, v in match_counts.items() if k not in ("skipped_coarse_scope", "unmatched"))

    print("\n=== Spatial Join Summary ===")
    print(f"Total artworks processed : {total}")
    print(f"Location scopes          : {dict(scope_counts)}")
    print(f"Room-scope matched       : {matched_room} / {room_total} ({matched_room / max(room_total, 1) * 100:.1f}%)")
    print(f"Match breakdown          : {dict(match_counts)}")
    print(f"Unique graph nodes hit   : {len(serializable_index)}")
    print(f"CSV exported to          : {csv_path}")
    print(f"Frontend index exported  : {index_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Spatially join PPM archival artworks to segmented Pompeii room graph metrics."
    )
    parser.add_argument(
        "--queries-dir",
        default="embedding_search_tools/Caption Generation Kit/data/queries",
        help="Folder containing ppmx_ai-vision-vectors_query_result-*.json files",
    )
    parser.add_argument(
        "--rooms",
        default="pompeii_segmentation/v3/rooms_v3_wgs84.geojson",
        help="Path to rooms_v3_wgs84.geojson",
    )
    parser.add_argument(
        "--graph",
        default="static/data/frontend_graph_data.json",
        help="Path to frontend_graph_data.json",
    )
    parser.add_argument(
        "--output-csv",
        default="pompeii_segmentation/v3/artworks_with_metrics.csv",
        help="Path to output CSV for statistical analysis",
    )
    parser.add_argument(
        "--output-index",
        default="static/data/room_artworks_index.json",
        help="Path to compact JSON lookup for Map.svelte popups",
    )
    args = parser.parse_args()

    run_spatial_join(
        queries_dir=args.queries_dir,
        rooms_file=args.rooms,
        graph_file=args.graph,
        output_csv=args.output_csv,
        output_index=args.output_index,
    )