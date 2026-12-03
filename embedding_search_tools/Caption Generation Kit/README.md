# PPMX Caption Generation Kit

This kit prepares image-caption records from the PPMX query exports, downloads the corresponding images, and generates OpenCLIP embeddings.

The kit uses captions already present in the query JSON files. It does **not** generate new captions.

## Folder structure

Keep the kit and its output folders arranged like this:

```text
embedding_search_tools/
├── Caption Generation Kit/
│   ├── data/
│   │   └── queries/                 # Source query JSON files
│   ├── download_images.py
│   ├── extract_random.py
│   ├── generate_embeddings.py
│   ├── export_locations.py
│   ├── README.md
│   └── requirements.txt
├── data/
│   ├── random_samples.csv           # Created by extract_random.py
│   └── images/                      # Downloaded image files
└── embeddings/
    └── random_samples/              # Generated embeddings and metadata
```

Keep the source JSON files in `Caption Generation Kit/data/queries/`. Generated CSV and image files go in the sibling `data/` folder. Embeddings and metadata go in the sibling `embeddings/random_samples/` folder.

The scripts resolve their default paths relative to their own locations. Run the commands below from the `Caption Generation Kit` folder.

## 1. Install Python packages

You do not need to create or activate a virtual environment.

Open PowerShell in the `Caption Generation Kit` folder and run:

```powershell
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

## 2. Extract image-caption pairs

`extract_random.py` reads all `.json` files in `Caption Generation Kit/data/queries/`, collects records containing `id` and `caption_en`, removes duplicate image IDs across the combined collection, and writes:

```text
../data/random_samples.csv
```

The CSV contains:

- `image_id`
- `image_path`
- `caption`
- `query_file`

### Choose how many records to extract

The `--samples` option is the **total number of unique records across all query JSON files combined**, not a limit per file.

Select 100 records:

```powershell
py .\extract_random.py --samples 100
```

Select 1,000 records:

```powershell
py .\extract_random.py --samples 1000
```

Select all available unique records:

```powershell
py .\extract_random.py --samples all
```

If you omit `--samples`, the default is 10:

```powershell
py .\extract_random.py
```

If you request more records than are available, the script prints a warning and selects all available unique records.

### Random seed

The default seed is `42`, which makes the selection repeatable when the source files have not changed:

```powershell
py .\extract_random.py --samples 500 --seed 42
```

Use `-1` to get a different random selection each time:

```powershell
py .\extract_random.py --samples 500 --seed -1
```

### Optional input and output paths

By default, every JSON file in `data/queries/` is processed. You can provide particular JSON files or wildcard patterns after the script name:

```powershell
py .\extract_random.py .\data\queries\*.json --samples 500
```

You can also choose a different CSV output path. Relative output paths are resolved from the parent `embedding_search_tools` directory:

```powershell
py .\extract_random.py --samples 500 --output data\random_samples.csv
```

Running extraction again replaces the output CSV.

## 3. Download the images

Run:

```powershell
py .\download_images.py
```

The downloader reads `../data/random_samples.csv`, finds each image's source URL in the query JSON files under `./data/queries/`, and saves the downloaded images in `../data/images/`.

Existing non-empty image files are skipped. The downloader waits approximately one second between requests. Review its completion summary for successful downloads, skipped files, and failures.

## 4. Generate CLIP embeddings

Run:

```powershell
py .\generate_embeddings.py
```

The generator reads the CSV and downloaded images from the sibling `data/` folder. It uses OpenCLIP ViT-B-32 with the OpenAI pretrained weights. It automatically uses CUDA when available; otherwise, it runs on the CPU.

The output is saved in `../embeddings/random_samples/`:

- `image_embeddings.npy` — normalized image vectors.
- `text_embeddings.npy` — normalized aggregate caption vectors.
- `metadata.csv` — metadata aligned with the generated image and caption vectors.
- `caption_chunk_embeddings.npy` — normalized vectors for overlapping caption chunks.
- `caption_chunk_metadata.csv` — mapping information and token offsets for the caption chunks.

Long captions are split into overlapping chunks to preserve text beyond CLIP's token limit. The aggregate caption vector is retained alongside the chunk vectors.

The generator skips images it cannot process. Check its final summary to see how many image-caption pairs were embedded. If the embedding count is lower than the CSV row count, check the downloader summary and confirm that the corresponding image files exist in `../data/images/`.

## 5. Export location metadata (optional)

After generating embeddings and metadata, run:

```powershell
py .\export_locations.py
```

This script matches the generated metadata image IDs against the source query JSON files and writes `locations.json` into `../embeddings/random_samples/` when location information is available.

## Run order

Run these steps in order:

1. Install the requirements.
2. Extract the desired number of records with `extract_random.py`.
3. Download the corresponding images with `download_images.py`.
4. Generate embeddings with `generate_embeddings.py`.
5. Optionally export location metadata with `export_locations.py`.

For example, to generate embeddings for 3,500 unique records:

```powershell
py .\extract_random.py --samples 3500
py .\download_images.py
py .\generate_embeddings.py
py .\export_locations.py
```

## Important notes

- Use the Python Launcher commands shown (`py`). This README does not require a virtual environment or an activated environment.
- Do not move or rename `generate_embeddings.py`; that filename is used by the PPMX workflow.
- Keep query JSON files in `Caption Generation Kit/data/queries/`.
- Do not put downloaded images or generated embeddings inside `Caption Generation Kit/data/queries/`.
- The sample count is global across all selected JSON files, and duplicate image IDs are removed before sampling.
- `--samples all` selects every unique record found in the selected query JSON files.
- Running extraction again replaces `data/random_samples.csv`.
- Running embedding generation again replaces the generated files in `embeddings/random_samples/`. Back up outputs you need to keep before regenerating them.
- A successful embedding run does not guarantee every requested image was downloaded. Compare the downloader and generator summaries if the final embedding count is lower than the CSV row count.
