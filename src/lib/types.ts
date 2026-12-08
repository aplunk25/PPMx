import type { LngLatLike, LngLatBoundsLike } from 'maplibre-gl';

export type PPMGeoJSONFeatureCollection = {
  type: 'FeatureCollection';
  features: PPMGeoJSONFeature[];
};

export type PPMGeoJSONFeature = {
  type: 'Feature';
  properties: {
    title: string;
    color: 'blue' | 'green' | 'yellow' | 'red';
    centroid: LngLatLike;
    bbox: LngLatBoundsLike;
    ppmItemIDs: string[];
  };
  geometry: {
    type: 'Polygon';
    coordinates: number[][][];
  };
  id: string;
};

// Search results that share a location, shown as one marker on the map
export type ResultMarker = {
  name: string;
  lngLat: [number, number];
  items: { id: string; label: string }[];
};

export type PPMItem = {
  id: string;
  imageURL: string;
  caption: string;
  caption_en: string;
  volume: number;
  page: number;
  location: {
    regio: number;
    insula: number;
    property: string;
    room: string | null;
    geojson: PPMGeoJSONFeatureCollection;
  };
  imageVector?: number[];
  captionVector?: number[];
};

export type NetworkMetric =
  | 'betweenness_centrality'
  | 'eigenvector_centrality'
  | 'hub_score'
  | 'authority_score';

export type GraphNode = {
  id: number;
  node_id: number;
  parent_room_id: number;
  node_class: string;
  area_m2: number;
  centroid: [number, number] | null;
  is_entrance: boolean;
  betweenness_centrality: number;
  closeness_centrality: number;
  degree_centrality: number;
  eigenvector_centrality: number;
  hub_score: number;
  authority_score: number;
  step_depth: number;
  house_id: string | null;
  house_room_count: number;
  degree: number;
};

export type GraphLink = {
  source: number;
  target: number;
  edge_type?: string;
  width_m?: number | null;
};

export type FrontendGraphData = {
  nodes: GraphNode[];
  links: GraphLink[];
};

export type RoomArtworkItem = {
  id: string;
  volume: number | null;
  page: number | null;
  imageURL: string;
  caption: string;
};

export type RoomArtworkSummary = {
  count: number;
  ppm_names: string[];
  items: RoomArtworkItem[];
};