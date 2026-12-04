<script lang="ts">
  import { SlideToggle } from '@skeletonlabs/skeleton';
  import Map from '$lib/components/Map.svelte';
  import type { PPMGeoJSONFeatureCollection, ResultMarker, NetworkMetric } from '$lib/types';

  type SearchItem = {
    id: string;
    image_id: string;
    imageURL: string;
    caption_en: string;
    volume: number;
    page: number;
    rank: number;
    entity_type: 'image' | 'caption';
    hybrid_score: number;
    image_clip_similarity: number | null;
    caption_clip_similarity: number | null;
    image_clip_rank: number | null;
    caption_clip_rank: number | null;
    bm25_score: number;
    bm25_rank: number | null;
    exact_phrase: boolean;
    location: { name: string; scope: string; lat: number; lon: number } | null;
  };

  let items: SearchItem[] = [];
  let enlargedItem: SearchItem | null = null;
  let query = '';
  let limitResults = true;
  let resultLimit = 10;
  let errorMessage = '';
  let showRegios = true;
  let showSegmentation = true;
  let showNetwork = false;
  let itemsLoading = false;
  let hasSearched = false;
  let selectedMetric: NetworkMetric = 'eigenvector_centrality';
  let minMetricScore = 0;

  const metricOptions: { value: NetworkMetric; label: string }[] = [
    { value: 'eigenvector_centrality', label: 'Eigenvector Centrality (Prestige Core)' },
    { value: 'hub_score', label: 'HITS Hub Score (Gateways / Distributors)' },
    { value: 'authority_score', label: 'HITS Authority Score (Focal Destinations)' },
    { value: 'betweenness_centrality', label: 'Betweenness Centrality (Traffic Bottlenecks)' }
  ];

  const geojson: PPMGeoJSONFeatureCollection = {
    type: 'FeatureCollection',
    features: []
  };

  const itemLabel = (item: SearchItem) => {
    const match = item.image_id.match(/Volume_(\d+)_Page_(\d+)_image_(\d+)/);

    return match
      ? `Volume ${match[1]}, Page ${Number(match[2])} (Image ${match[3]})`
      : item.image_id;
  };

  // Only image entities create map markers.
  // Caption entities refer to the same underlying images.
  $: resultMarkers = Object.values(
    items.reduce<Record<string, ResultMarker>>((markers, item) => {
      if (item.entity_type !== 'image' || !item.location) return markers;

      const { name, lat, lon } = item.location;

      markers[name] ??= { name, lngLat: [lon, lat], items: [] };
      markers[name].items.push({ id: item.id, label: itemLabel(item) });

      return markers;
    }, {})
  );

  const search = async () => {
    if (!query.trim()) return;

    itemsLoading = true;
    errorMessage = '';
    hasSearched = true;

    try {
      const response = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          resultLimit: limitResults ? resultLimit : null
        })
      });

      const data = await response.json();

      if (!response.ok) throw new Error(data.error || 'Search failed.');

      items = data.items;
    } catch (error) {
      console.error(error);
      errorMessage =
        error instanceof Error ? error.message : 'Search failed. Please try again.';
      items = [];
    } finally {
      itemsLoading = false;
    }
  };
</script>

<svelte:window
  on:keydown={(event) => event.key === 'Escape' && (enlargedItem = null)}
/>

<main class="container mx-auto p-6">
  <div class="grid grid-cols-1 gap-6 lg:h-[calc(100vh-8rem)] lg:grid-cols-5 lg:grid-rows-1">
    <section class="flex min-h-0 flex-col overflow-y-auto border-r border-primary-500 p-5 lg:col-span-2">
      <h1 class="mb-4 text-2xl font-bold">Search the sample collection</h1>

      <p class="mb-5 text-sm opacity-80">
        Search Pompeii images and captions using Hybrid V3, combining OpenCLIP semantic rankings
        with BM25 lexical matching and reciprocal rank fusion.
      </p>

      <label class="mb-2 block">
        <span>Text query</span>
        <input
          class="input mt-1 block w-full"
          type="text"
          bind:value={query}
          placeholder="Describe an image or scene"
          on:keydown={(event) => event.key === 'Enter' && search()}
        />
      </label>

      <label class="mb-4 flex items-center gap-2 text-sm">
        <input type="checkbox" bind:checked={limitResults} />
        <span>Limit the number of results</span>
      </label>

      {#if limitResults}
        <label class="mb-4 block text-sm">
          <span>Maximum results: {resultLimit}</span>
          <input
            class="mt-2 block w-full"
            type="range"
            min="1"
            max="50"
            step="1"
            bind:value={resultLimit}
          />
        </label>
      {/if}

      <button
        type="button"
        class="variant-filled-secondary btn mb-5 w-full text-white"
        disabled={itemsLoading || !query.trim()}
        on:click={search}
      >
        {itemsLoading ? 'Searching…' : 'Search'}
      </button>

      {#if errorMessage}
        <p class="mb-4 text-red-500">{errorMessage}</p>
      {/if}

      <div class="space-y-5">
        {#if !itemsLoading && hasSearched && !errorMessage && items.length === 0}
          <p>No results found.</p>
        {/if}

        {#each items as item}
          <article id={`result-${item.id}`} class="card variant-ghost-tertiary mx-auto w-[95%] p-4">
            <header class="flex justify-center">
              <button
                type="button"
                class="cursor-zoom-in border-0 bg-transparent p-0"
                aria-label={`Enlarge ${itemLabel(item)}`}
                on:click={() => (enlargedItem = item)}
              >
                <img
                  class="max-h-72 max-w-full object-contain"
                  src={item.imageURL}
                  alt={item.image_id}
                />
              </button>
            </header>

            <div class="space-y-3 p-3">
              <h2 class="font-bold">
                {itemLabel(item)}
              </h2>

              <p class="text-sm font-semibold">
                {item.entity_type === 'image' ? 'Image result' : 'Caption result'}
              </p>

              {#if item.location}
                <p class="text-sm opacity-80">
                  {item.location.name} · {item.location.lat.toFixed(6)}, {item.location.lon.toFixed(6)}
                </p>
              {/if}

              <p>{item.caption_en}</p>

              <div class="space-y-1 text-sm opacity-80">
                <p>Hybrid score: {item.hybrid_score.toFixed(5)}</p>

                {#if item.image_clip_similarity !== null}
                  <p>
                    Image CLIP similarity: {item.image_clip_similarity.toFixed(3)}
                    · Rank: {item.image_clip_rank}
                  </p>
                {/if}

                {#if item.caption_clip_similarity !== null}
                  <p>
                    Caption CLIP similarity: {item.caption_clip_similarity.toFixed(3)}
                    · Rank: {item.caption_clip_rank}
                  </p>
                {/if}

                {#if item.bm25_rank !== null}
                  <p>BM25 lexical rank: {item.bm25_rank}</p>
                {/if}

                {#if item.exact_phrase}
                  <p class="font-semibold text-success-500">Exact phrase match</p>
                {/if}
              </div>
            </div>
          </article>
        {/each}
      </div>
    </section>

    <section class="flex min-h-0 flex-col p-5 lg:col-span-3">
      <SlideToggle name="show-regios" bind:checked={showRegios} active="bg-secondary-500" size="sm">
        Show Regios
      </SlideToggle>

      <SlideToggle
        name="show-segmentation"
        bind:checked={showSegmentation}
        active="bg-secondary-500"
        size="sm"
      >
        Show Segmented Rooms
      </SlideToggle>

      <SlideToggle
        name="show-network"
        bind:checked={showNetwork}
        active="bg-secondary-500"
        size="sm"
      >
        Show Network Graph
      </SlideToggle>

      {#if showNetwork}
        <div class="mt-2 flex flex-wrap items-center gap-3 text-xs">
          <label class="flex items-center gap-2">
            <span class="font-semibold">Metric:</span>
            <select
              bind:value={selectedMetric}
              class="select py-1 pl-2 pr-7 text-xs"
            >
              {#each metricOptions as opt}
                <option value={opt.value}>{opt.label}</option>
              {/each}
            </select>
          </label>

          <label class="flex items-center gap-2">
            <span>Min Score: {minMetricScore.toFixed(2)}</span>
            <input
              type="range"
              min="0"
              max="0.9"
              step="0.05"
              bind:value={minMetricScore}
            />
          </label>
        </div>

        <div class="mt-2 flex flex-wrap items-center gap-4 text-xs opacity-80">
          <span class="flex items-center gap-1.5">
            <span class="inline-block h-2.5 w-2.5 rounded-full bg-blue-500"></span> Low (0.0)
          </span>
          <span class="flex items-center gap-1.5">
            <span class="inline-block h-2.5 w-2.5 rounded-full bg-emerald-400"></span> Med (0.25)
          </span>
          <span class="flex items-center gap-1.5">
            <span class="inline-block h-2.5 w-2.5 rounded-full bg-amber-400"></span> High (0.5)
          </span>
          <span class="flex items-center gap-1.5">
            <span class="inline-block h-2.5 w-2.5 rounded-full bg-red-500"></span> Peak (0.85+)
          </span>
          <span class="flex items-center gap-1.5">
            <span class="inline-block h-2.5 w-2.5 rounded-full border-2 border-yellow-400"></span> Street Entrance
          </span>
          <span class="flex items-center gap-1.5">
            <span class="inline-block h-0.5 w-3 bg-cyan-400"></span> Doorway
          </span>
          <span class="flex items-center gap-1.5">
            <span class="inline-block h-0.5 w-3 bg-purple-400"></span> Quarter Link
          </span>
        </div>
      {/if}

      <div class="mt-4 min-h-80 flex-1">
        <Map
          {geojson}
          center={[14.4884, 40.75103]}
          zoom={14.5}
          {showRegios}
          {showSegmentation}
          {showNetwork}
          {resultMarkers},
          {selectedMetric},
          {minMetricScore}
        />
      </div>

      {#if resultMarkers.length}
        <p class="mt-3 text-sm opacity-75">
          {items.length} ranked results across {resultMarkers.length} mapped locations.
          Click a marker to see its images.
        </p>
      {/if}
    </section>
  </div>
</main>

{#if enlargedItem}
  <div class="fixed inset-0 z-50 flex items-center justify-center p-4">
    <button
      type="button"
      class="absolute inset-0 cursor-zoom-out bg-black/90"
      aria-label="Close enlarged image"
      on:click={() => (enlargedItem = null)}
    ></button>

    <section
      role="dialog"
      aria-modal="true"
      aria-label={itemLabel(enlargedItem)}
      class="relative z-10 flex max-h-full max-w-full flex-col items-center"
    >
      <button
        type="button"
        class="variant-filled-secondary btn mb-3 self-end text-white"
        on:click={() => (enlargedItem = null)}
      >
        Close
      </button>

      <img
        class="max-h-[85vh] max-w-[94vw] object-contain"
        src={enlargedItem.imageURL}
        alt={itemLabel(enlargedItem)}
      />

      <p class="mt-3 text-center text-white">{itemLabel(enlargedItem)}</p>
    </section>
  </div>
{/if}
