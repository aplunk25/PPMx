<script lang="ts">
  import { onMount } from 'svelte';
  import { browser } from '$app/environment';
  import { modeCurrent } from '@skeletonlabs/skeleton';
  import { derived } from 'svelte/store';
  import {
    MapLibre,
    GeoJSON,
    FillLayer,
    LineLayer,
    CircleLayer,
    Marker,
    Popup
  } from 'svelte-maplibre';
  import type { ExpressionSpecification, LngLatLike } from 'maplibre-gl';
  import tailwindColors from 'tailwindcss/colors';

  import { urnToTitle, regios } from '$lib/helpers';
  import type {
    PPMGeoJSONFeatureCollection,
    ResultMarker,
    FrontendGraphData,
    NetworkMetric,
    RoomArtworkSummary
  } from '$lib/types';

  export let geojson: PPMGeoJSONFeatureCollection;
  export let center: LngLatLike;
  export let zoom: number;
  export let showMarker: boolean = false;
  export let showRegios: boolean = false;
  export let showSegmentation: boolean = false;
  export let showNetwork: boolean = false;
  export let resultMarkers: ResultMarker[] = [];
  export let selectedMetric: NetworkMetric = 'eigenvector_centrality';
  export let minMetricScore: number = 0;

  // Trimmed export of pompeii_segmentation/v3/rooms_v3_wgs84.geojson (see export_web.py)
  const segmentationURL = '/data/pompeii_rooms_v3.geojson';
  const networkGraphURL = '/data/frontend_graph_data.json';
  const roomArtworksURL = '/data/room_artworks_index.json';
  let roomArtworksIndex: Record<string, RoomArtworkSummary> = {};
  let allNodeFeatures: any[] = [];
  let allEdgeFeatures: any[] = [];
  let networkLoaded = false;
  let networkLoading = false;

  const loadNetworkGraph = async () => {
    if (!browser || networkLoaded || networkLoading) return;
    networkLoading = true;

    try {
      const [graphRes, artRes] = await Promise.all([
        fetch(networkGraphURL),
        fetch(roomArtworksURL)
      ]);
      if (!graphRes.ok) return;
      const graph: FrontendGraphData = await graphRes.json();
      if (artRes.ok) {
        roomArtworksIndex = await artRes.json();
      }

      const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));

      allEdgeFeatures = graph.links
        .map((link) => {
          const src = nodeMap.get(link.source);
          const tgt = nodeMap.get(link.target);
          if (!src?.centroid || !tgt?.centroid) return null;

          return {
            type: 'Feature',
            properties: {
              source_id: link.source,
              target_id: link.target,
              edge_type: link.edge_type ?? 'doorway',
              width_m: link.width_m ?? null
            },
            geometry: {
              type: 'LineString',
              coordinates: [src.centroid, tgt.centroid]
            }
          };
        })
        .filter(Boolean);

      allNodeFeatures = graph.nodes
        .filter((n) => Array.isArray(n.centroid) && n.centroid.length === 2)
        .map((n) => ({
          type: 'Feature',
          properties: {
            node_id: n.node_id,
            house_id: n.house_id,
            house_room_count: n.house_room_count,
            area_m2: n.area_m2,
            degree: n.degree,
            is_entrance: n.is_entrance,
            step_depth: n.step_depth,
            betweenness_centrality: n.betweenness_centrality,
            closeness_centrality: n.closeness_centrality,
            degree_centrality: n.degree_centrality,
            eigenvector_centrality: n.eigenvector_centrality ?? 0,
            hub_score: n.hub_score ?? 0,
            authority_score: n.authority_score ?? 0
          },
          geometry: {
            type: 'Point',
            coordinates: n.centroid
          }
        }));

      networkLoaded = true;
    } catch (err) {
      console.error('Failed to load network graph:', err);
    } finally {
      networkLoading = false;
    }
  };

  $: if (browser && showNetwork) {
    loadNetworkGraph();
  }

  $: networkGeojson = (() => {
    if (!networkLoaded) return null;
    const threshold = Number(minMetricScore);
    const visibleNodes =
      threshold <= 0
        ? allNodeFeatures
        : allNodeFeatures.filter((f) => (f.properties[selectedMetric] ?? 0) >= threshold);

    const visibleIds = new Set(visibleNodes.map((f) => f.properties.node_id));
    const visibleEdges =
      threshold <= 0
        ? allEdgeFeatures
        : allEdgeFeatures.filter(
            (f) => visibleIds.has(f.properties.source_id) && visibleIds.has(f.properties.target_id)
          );

    return {
      type: 'FeatureCollection' as const,
      features: [...visibleEdges, ...visibleNodes]
    };
  })();

  const segmentationColor: ExpressionSpecification = [
    'match',
    ['get', 'node_class'],
    'street',
    tailwindColors.slate[400],
    tailwindColors.amber[500]
  ];

  const colorMap: { [key in 'blue' | 'green' | 'yellow' | 'red']: string } = {
    blue: tailwindColors.blue[500],
    green: tailwindColors.green[500],
    yellow: tailwindColors.yellow[500],
    red: tailwindColors.red[500]
  };

  const style = derived(modeCurrent, ($isDarkMode) =>
    $isDarkMode
      ? 'https://basemaps.cartocdn.com/gl/voyager-gl-style/style.json'
      : 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json'
  );

  let map: maplibregl.Map | undefined;
  const reset = () => {
    map?.resize();
    map?.setCenter(center);
    map?.setZoom(zoom);
  };
  onMount(() => {
    reset();
  });
</script>

<MapLibre
  bind:map
  on:resize={reset}
  style={$style}
  {center}
  {zoom}
  minZoom={14}
  maxZoom={20}
  class="map"
  standardControls
>
  {#if showSegmentation}
    <GeoJSON data={segmentationURL}>
      <FillLayer
        paint={{
          'fill-color': segmentationColor,
          'fill-opacity': 0.25
        }}
      />
      <LineLayer
        paint={{
          'line-color': segmentationColor,
          'line-width': ['interpolate', ['linear'], ['zoom'], 14, 0.3, 18, 1.5]
        }}
      />
    </GeoJSON>
  {/if}
  {#if showNetwork && networkGeojson}
    <GeoJSON data={networkGeojson}>
      <LineLayer
        filter={['==', ['geometry-type'], 'LineString']}
        paint={{
          'line-color': [
            'match',
            ['get', 'edge_type'],
            'quarter_link',
            tailwindColors.purple[400],
            tailwindColors.cyan[400]
          ],
          'line-width': ['interpolate', ['linear'], ['zoom'], 15, 0.8, 19, 2.2],
          'line-opacity': 0.75
        }}
      />

      <CircleLayer
        hoverCursor="pointer"
        filter={['==', ['geometry-type'], 'Point']}
        paint={{
          'circle-color': [
            'interpolate',
            ['linear'],
            ['coalesce', ['get', selectedMetric], 0],
            0.0,
            tailwindColors.blue[500],
            0.25,
            tailwindColors.emerald[400],
            0.5,
            tailwindColors.amber[400],
            0.85,
            tailwindColors.red[500]
          ],
          'circle-radius': [
            'interpolate',
            ['linear'],
            ['zoom'],
            15,
            ['interpolate', ['linear'], ['coalesce', ['get', selectedMetric], 0], 0, 2, 1, 5.5],
            19,
            ['interpolate', ['linear'], ['coalesce', ['get', selectedMetric], 0], 0, 3.5, 1, 11]
          ],
          'circle-stroke-width': ['case', ['get', 'is_entrance'], 2, 0.75],
          'circle-stroke-color': ['case', ['get', 'is_entrance'], '#facc15', '#ffffff']
        }}
      >
        <Popup openOn="click" let:features>
          {#if features?.[0]?.properties}
            {@const p = features[0].properties}
            {@const artInfo = roomArtworksIndex[String(p.node_id)]}
            <div class="max-w-xs space-y-1 text-xs text-slate-900">
              <div class="text-sm font-bold text-primary-600">
                Room #{p.node_id} ({p.house_id})
              </div>
              {#if artInfo?.ppm_names?.length}
                <div class="text-[11px] font-medium text-slate-600">
                  {artInfo.ppm_names.join(' / ')}
                </div>
              {/if}
              <div class:font-bold={selectedMetric === 'eigenvector_centrality'}>
                <strong>Eigenvector Centrality:</strong>
                {Number(p.eigenvector_centrality).toFixed(4)}
              </div>
              <div class:font-bold={selectedMetric === 'hub_score'}>
                <strong>HITS Hub Score:</strong>
                {Number(p.hub_score).toFixed(4)}
              </div>
              <div class:font-bold={selectedMetric === 'authority_score'}>
                <strong>HITS Authority Score:</strong>
                {Number(p.authority_score).toFixed(4)}
              </div>
              <div class:font-bold={selectedMetric === 'betweenness_centrality'}>
                <strong>Betweenness Centrality:</strong>
                {Number(p.betweenness_centrality).toFixed(4)}
              </div>
              <hr class="my-1 border-slate-300" />
              <div>
                <strong>Closeness:</strong> {Number(p.closeness_centrality).toFixed(4)}
                · <strong>Degree:</strong> {p.degree} ({Number(p.degree_centrality).toFixed(3)})
              </div>
              <div>
                <strong>Step Depth from Street:</strong>
                {Number(p.step_depth) >= 0 ? `${p.step_depth} hops` : 'No street entrance'}
              </div>
              <div>
                <strong>House Size:</strong> {p.house_room_count} rooms
                · <strong>Area:</strong> {Number(p.area_m2).toFixed(1)} m²
              </div>
              <div>
                <strong>Street Entrance:</strong>
                {p.is_entrance ? 'Yes (Fauces / Shop)' : 'No (Interior)'}
              </div>

              <hr class="my-1 border-slate-300" />
              {#if artInfo && artInfo.count > 0}
                <div class="font-semibold text-primary-700">
                  Archived PPM Artworks ({artInfo.count})
                </div>
                <div class="max-h-44 space-y-1.5 overflow-y-auto pr-1">
                  {#each artInfo.items as art}
                    <a
                      href={art.imageURL}
                      target="_blank"
                      rel="noopener noreferrer"
                      class="flex items-start gap-2 rounded p-1 hover:bg-slate-100"
                    >
                      <img
                        src={art.imageURL}
                        alt={art.id}
                        loading="lazy"
                        class="h-10 w-10 shrink-0 rounded object-cover"
                      />
                      <div class="min-w-0">
                        <div class="font-semibold text-tertiary-700">
                          Vol. {art.volume}, p. {art.page}
                        </div>
                        <div class="line-clamp-2 text-[11px] text-slate-700">
                          {art.caption || art.id}
                        </div>
                      </div>
                    </a>
                  {/each}
                </div>
                {#if artInfo.count > artInfo.items.length}
                  <div class="text-[10px] italic text-slate-500">
                    Showing {artInfo.items.length} of {artInfo.count} artworks in this room
                  </div>
                {/if}
              {:else}
                <div class="italic text-slate-500">
                  No room-level PPM artworks linked to this node.
                </div>
              {/if}
            </div>
          {/if}
        </Popup>
      </CircleLayer>
    </GeoJSON>
  {/if}

  {#if showRegios}
    <GeoJSON data={regios}>
      <FillLayer
        paint={{
          'fill-color': colorMap['blue'],
          'fill-opacity': 0.2
        }}
      />
      <LineLayer
        paint={{
          'line-color': colorMap['blue'],
          'line-width': 3
        }}
      />
    </GeoJSON>
  {/if}
  {#each resultMarkers as marker (marker.name)}
    <Marker lngLat={marker.lngLat}>
      <div class="rounded-full bg-primary-500 px-2 py-1 text-xs font-bold text-white shadow">
        {marker.items.length}
      </div>
      <Popup offset={[0, -10]}>
        <div class="text-lg font-bold text-primary-500">{marker.name}</div>
        <div class="mb-2 text-xs opacity-75">
          {marker.lngLat[1].toFixed(6)}, {marker.lngLat[0].toFixed(6)}
        </div>
        <ul class="list-inside list-disc space-y-1">
          {#each marker.items as item}
            <li class="text-sm">
              <a href={`#result-${item.id}`} class="text-tertiary-600 hover:text-tertiary-700">
                {item.label}
              </a>
            </li>
          {/each}
        </ul>
      </Popup>
    </Marker>
  {/each}

  {#each geojson.features as feature}
    {#if feature}
      <GeoJSON data={feature}>
        <FillLayer
          paint={{
            'fill-color': colorMap[feature.properties.color],
            'fill-opacity': 0.2 * (showMarker ? feature.properties.ppmItemIDs.length : 1)
          }}
        />
        <LineLayer
          paint={{
            'line-color': colorMap[feature.properties.color],
            'line-width': 3
          }}
        />
        {#if showMarker}
          <Marker lngLat={feature.properties.centroid}>
            {#if feature.properties.ppmItemIDs.length === 1}
              <div class="rounded-full bg-primary-400 p-1">
                <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="6 2 16 20">
                  <path
                    fill="currentColor"
                    d="M14 11.5A2.5 2.5 0 0 0 16.5 9A2.5 2.5 0 0 0 14 6.5A2.5 2.5 0 0 0 11.5 9a2.5 2.5 0 0 0 2.5 2.5M14 2c3.86 0 7 3.13 7 7c0 5.25-7 13-7 13S7 14.25 7 9a7 7 0 0 1 7-7"
                  />
                </svg>
              </div>
            {:else}
              <div class="rounded-full bg-primary-600 p-1">
                <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24">
                  <path
                    fill="currentColor"
                    d="M14 11.5A2.5 2.5 0 0 0 16.5 9A2.5 2.5 0 0 0 14 6.5A2.5 2.5 0 0 0 11.5 9a2.5 2.5 0 0 0 2.5 2.5M14 2c3.86 0 7 3.13 7 7c0 5.25-7 13-7 13S7 14.25 7 9a7 7 0 0 1 7-7M5 9c0 4.5 5.08 10.66 6 11.81L10 22S3 14.25 3 9c0-3.17 2.11-5.85 5-6.71C6.16 3.94 5 6.33 5 9Z"
                  />
                </svg>
              </div>
            {/if}
            <Popup offset={[0, -10]}>
              <div class="mb-2 text-lg font-bold text-primary-500">
                {urnToTitle(feature.properties.title)}
              </div>
              <ul class="list-inside list-disc space-y-1 text-tertiary-500">
                {#each feature.properties.ppmItemIDs as itemID}
                  <li class="text-sm">
                    <a href={`/item/${itemID}`} class="text-tertiary-600 hover:text-tertiary-700">
                      Volume {parseInt(itemID.split('_')[1])}, Page {parseInt(itemID.split('_')[3])}
                      (Image {parseInt(itemID.split('_')[5])})
                    </a>
                  </li>
                {/each}
              </ul>
            </Popup>
          </Marker>
        {/if}
      </GeoJSON>
    {/if}
  {/each}
</MapLibre>

<style>
  :global(.map) {
    height: 100%;
    width: 100%;
    font-family: inherit;
  }
</style>
