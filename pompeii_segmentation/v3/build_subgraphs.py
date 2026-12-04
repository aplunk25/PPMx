"""
PPMX (Pompeii Archival Spatial Analysis) - Network Graph Analysis Pipeline
Script: build_subgraphs.py

Description:
Ingests georeferenced WGS84 room and doorway GeoJSONs from the v3 segmentation
pipeline, constructs a spatial adjacency graph using NetworkX, isolates domestic
house structures by stripping street/exterior boundaries, computes internal
micro-level traffic & accessibility metrics per house subgraph (betweenness
centrality, closeness centrality, degree centrality, and doorway step_depth
from street entrances), maps those metrics back onto the graph, and serializes
the output using nx.node_link_data() for the SvelteKit MapLibre UI.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import networkx as nx
import numpy as np


def build_ppm_subgraphs(
    rooms_file: str = "rooms_v3_wgs84.geojson",
    openings_file: str = "openings_v3_wgs84.geojson",
    output_file: str = "frontend_graph_data.json",
    include_streets_in_export: bool = False,
) -> dict:
    rooms_path = Path(rooms_file)
    openings_path = Path(openings_file)
    output_path = Path(output_file)

    if not rooms_path.exists():
        raise FileNotFoundError(f"Rooms GeoJSON not found at: {rooms_path.resolve()}")
    if not openings_path.exists():
        raise FileNotFoundError(f"Openings GeoJSON not found at: {openings_path.resolve()}")

    print("[1/5] Loading GeoJSON files...")
    with open(rooms_path, "r", encoding="utf-8") as f:
        rooms_data = json.load(f)

    with open(openings_path, "r", encoding="utf-8") as f:
        openings_data = json.load(f)

    G = nx.Graph()

    # Track split room quarters (rooms > 100 m^2 split into 4 quarters).
    # Per the v3 pipeline README, quarters have no doorway lines between them
    # and must be linked through their shared parent_room_id.
    parent_quarters = defaultdict(list)
    skipped_fragments = 0

    print("[2/5] Building spatial graph nodes (Rooms)...")
    for feature in rooms_data.get("features", []):
        props = feature.get("properties", {})
        node_id = props.get("node_id")
        node_class = props.get("node_class")

        if node_id is None:
            continue

        # Filter out 'fragment' polygons (< 1.5 m^2 drawing artifacts, niches, hatching)
        if node_class == "fragment":
            skipped_fragments += 1
            continue

        rep_lon = props.get("rep_lon")
        rep_lat = props.get("rep_lat")

        # Create a standard [lon, lat] centroid array for SvelteKit / MapLibre
        centroid = (
            [rep_lon, rep_lat]
            if (rep_lon is not None and rep_lat is not None)
            else None
        )

        G.add_node(
            node_id,
            **props,
            centroid=centroid,
        )

        # Group split room quarters by parent_room_id so we can link them internally
        if node_class == "room_quarter" or props.get("quarter", 0) > 0:
            parent_id = props.get("parent_room_id")
            if parent_id is not None:
                parent_quarters[parent_id].append(node_id)

    print(
        f"      -> Added {G.number_of_nodes()} valid nodes "
        f"(filtered {skipped_fragments} fragment artifacts)."
    )

    print("[3/5] Building spatial graph edges (Doorways & Internal Room Quarters)...")
    doorway_edges = 0
    for feature in openings_data.get("features", []):
        props = feature.get("properties", {})
        node_a = props.get("node_a")
        node_b = props.get("node_b")

        # Only add doorway edge if both connected nodes exist in our filtered graph
        if node_a is not None and node_b is not None:
            if G.has_node(node_a) and G.has_node(node_b) and node_a != node_b:
                G.add_edge(
                    node_a,
                    node_b,
                    edge_type="doorway",
                    **props,
                )
                doorway_edges += 1

    # Connect split room quarters belonging to the same parent_room_id
    quarter_edges = 0
    for parent_id, q_nodes in parent_quarters.items():
        if len(q_nodes) > 1:
            for i in range(len(q_nodes)):
                for j in range(i + 1, len(q_nodes)):
                    u, v = q_nodes[i], q_nodes[j]
                    if not G.has_edge(u, v):
                        G.add_edge(
                            u,
                            v,
                            door_id=f"quarter_{parent_id}_{u}_{v}",
                            node_a=u,
                            node_b=v,
                            width_m=None,
                            closure_rule="quarter_internal",
                            edge_type="quarter_link",
                        )
                        quarter_edges += 1

    print(
        f"      -> Added {doorway_edges} doorway edges and "
        f"{quarter_edges} internal room-quarter links."
    )

    print("[4/5] Shattering macro-graph into isolated domestic subgraphs...")
    # Identify street and exterior nodes before removing them so we can also flag
    # which domestic rooms serve as direct street entrances (fauces / shop fronts).
    boundary_nodes = {
        n
        for n, attr in G.nodes(data=True)
        if attr.get("node_class") in ("street", "exterior")
    }

    entrance_nodes = set()
    for n in G.nodes():
        if n not in boundary_nodes:
            has_street_access = any(nbr in boundary_nodes for nbr in G.neighbors(n))
            G.nodes[n]["is_entrance"] = has_street_access
            if has_street_access:
                entrance_nodes.add(n)
        else:
            G.nodes[n]["is_entrance"] = False

    # Create a working copy without street/exterior nodes to isolate house structures
    G_houses = G.copy()
    G_houses.remove_nodes_from(boundary_nodes)

    # Calculate micro-level metrics independently per connected component (house subgraph).
    centrality_map = {}
    closeness_map = {}
    degree_centrality_map = {}
    step_depth_map = {}
    house_id_map = {}
    house_size_map = {}
    eigenvector_map = {}
    hub_map = {}
    authority_map = {}

    components = list(nx.connected_components(G_houses))
    components.sort(key=len, reverse=True)

    multi_room_houses = 0
    for idx, comp_nodes in enumerate(components, start=1):
        subG = G_houses.subgraph(comp_nodes)
        comp_size = len(comp_nodes)
        if comp_size > 1:
            multi_room_houses += 1

        bc = nx.betweenness_centrality(subG, normalized=True)
        cc = (
            nx.closeness_centrality(subG)
            if comp_size > 1
            else {n: 0.0 for n in comp_nodes}
        )
        dc = (
            nx.degree_centrality(subG)
            if comp_size > 1
            else {n: 0.0 for n in comp_nodes}
        )

        # Minimum doorway hops from any street-adjacent room within this house
        comp_entrances = [n for n in comp_nodes if n in entrance_nodes]
        depths = {}
        for src in comp_entrances:
            lengths = nx.shortest_path_length(subG, source=src)
            for target, dist in lengths.items():
                if target not in depths or dist < depths[target]:
                    depths[target] = dist

        # 1. Eigenvector Centrality (undirected prestige core)
        if comp_size == 1:
            ev = {n: 0.0 for n in comp_nodes}
        elif comp_size == 2:
            ev = {n: 1.0 for n in comp_nodes}
        else:
            try:
                raw_ev = nx.eigenvector_centrality_numpy(subG)
            except Exception:
                raw_ev = nx.eigenvector_centrality(subG, max_iter=1000, tol=1e-6)
            ev_max = max(abs(v) for v in raw_ev.values()) or 1.0
            ev = {n: abs(v) / ev_max for n, v in raw_ev.items()}

        # 2. HITS Hubs & Authorities (directed by inward step_depth from street)
        if comp_size == 1:
            hubs = {n: 0.0 for n in comp_nodes}
            auths = {n: 0.0 for n in comp_nodes}
        else:
            dirG = nx.DiGraph()
            dirG.add_nodes_from(comp_nodes)
            for u, v in subG.edges():
                du = depths.get(u, -1)
                dv = depths.get(v, -1)
                if du >= 0 and dv >= 0 and du != dv:
                    if du < dv:
                        dirG.add_edge(u, v)
                    else:
                        dirG.add_edge(v, u)
                else:
                    # Same depth or no street entrance: bidirectional peer link
                    dirG.add_edge(u, v)
                    dirG.add_edge(v, u)

            try:
                raw_h, raw_a = nx.hits(dirG, max_iter=1000, tol=1e-6, normalized=True)
            except nx.PowerIterationFailedConvergence:
                nodes = list(comp_nodes)
                A = nx.to_numpy_array(dirG, nodelist=nodes, dtype=float)
                if A.sum() == 0:
                    raw_h = {n: 0.0 for n in nodes}
                    raw_a = {n: 0.0 for n in nodes}
                else:
                    U, _, Vt = np.linalg.svd(A, full_matrices=False)
                    h_vec = np.abs(U[:, 0])
                    a_vec = np.abs(Vt[0, :])
                    raw_h = {n: float(h_vec[i]) for i, n in enumerate(nodes)}
                    raw_a = {n: float(a_vec[i]) for i, n in enumerate(nodes)}
            h_max = max(raw_h.values()) or 1.0
            a_max = max(raw_a.values()) or 1.0
            hubs = {n: v / h_max for n, v in raw_h.items()}
            auths = {n: v / a_max for n, v in raw_a.items()}

        for node in comp_nodes:
            centrality_map[node] = round(bc[node], 6)
            closeness_map[node] = round(cc[node], 6)
            degree_centrality_map[node] = round(dc[node], 6)
            eigenvector_map[node] = round(ev[node], 6)
            hub_map[node] = round(max(0.0, float(hubs[node])), 6)
            authority_map[node] = round(max(0.0, float(auths[node])), 6)
            step_depth_map[node] = int(depths[node]) if node in depths else -1
            house_id_map[node] = f"house_{idx:04d}"
            house_size_map[node] = comp_size

    print(
        f"      -> Isolated {len(components)} domestic subgraphs "
        f"({multi_room_houses} multi-room structures) by removing "
        f"{len(boundary_nodes)} street/exterior nodes."
    )

    # Map calculated micro-level metrics back onto the main graph (and domestic graph)
    for node in G.nodes():
        if node in centrality_map:
            metrics = {
                "betweenness_centrality": centrality_map[node],
                "closeness_centrality": closeness_map[node],
                "degree_centrality": degree_centrality_map[node],
                "eigenvector_centrality": eigenvector_map[node],
                "hub_score": hub_map[node],
                "authority_score": authority_map[node],
                "step_depth": step_depth_map[node],
                "house_id": house_id_map[node],
                "house_room_count": house_size_map[node],
                "degree": int(G_houses.degree(node)),
            }
            G.nodes[node].update(metrics)
            G_houses.nodes[node].update(metrics)
        else:
            G.nodes[node].update(
                {
                    "betweenness_centrality": 0.0,
                    "closeness_centrality": 0.0,
                    "degree_centrality": 0.0,
                    "eigenvector_centrality": 0.0,
                    "hub_score": 0.0,
                    "authority_score": 0.0,
                    "step_depth": -1,
                    "house_id": None,
                    "house_room_count": 0,
                    "degree": int(G.degree(node)),
                }
            )

    print("[5/5] Serializing graph data for SvelteKit frontend...")
    target_graph = G if include_streets_in_export else G_houses

    try:
        graph_data = nx.node_link_data(target_graph, edges="links")
    except TypeError:
        graph_data = nx.node_link_data(target_graph)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2)

    print(
        f"Done! Serialized {target_graph.number_of_nodes()} nodes and "
        f"{target_graph.number_of_edges()} links to: {output_path}"
    )
    return graph_data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build isolated Pompeian house subgraphs and compute internal traffic centrality."
    )
    parser.add_argument(
        "--rooms",
        default="rooms_v3_wgs84.geojson",
        help="Path to rooms_v3_wgs84.geojson (default: rooms_v3_wgs84.geojson)",
    )
    parser.add_argument(
        "--openings",
        default="openings_v3_wgs84.geojson",
        help="Path to openings_v3_wgs84.geojson (default: openings_v3_wgs84.geojson)",
    )
    parser.add_argument(
        "--output",
        default="frontend_graph_data.json",
        help="Path to output JSON file (default: frontend_graph_data.json)",
    )
    parser.add_argument(
        "--include-streets",
        action="store_true",
        help="Include street and exterior nodes in the exported JSON (default: False, exports domestic subgraphs only)",
    )
    args = parser.parse_args()

    build_ppm_subgraphs(
        rooms_file=args.rooms,
        openings_file=args.openings,
        output_file=args.output,
        include_streets_in_export=args.include_streets,
    )