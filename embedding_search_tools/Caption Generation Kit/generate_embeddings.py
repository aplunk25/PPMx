# Generate CLIP image embeddings and full-caption text embeddings.
# Long captions are split into overlapping CLIP-sized chunks so no caption
# content is discarded by the model's 77-token context window.

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

KIT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = KIT_DIR.parent
CSV_PATH = PROJECT_DIR / "data" / "random_samples.csv"
IMAGE_DIR = PROJECT_DIR / "data" / "images"
OUTPUT_DIR = PROJECT_DIR / "embeddings" / "random_samples"

BATCH_SIZE = 32
CHUNK_OVERLAP = 12  # Content tokens shared between adjacent chunks.
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"


# ============================================================
# 2. DEVICE AND MODEL
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("\n" + "=" * 58)
print("       POMPEII CLIP EMBEDDING GENERATOR")
print("       FULL-CAPTION / OVERLAPPING CHUNKS")
print("=" * 58)
print(f"\nDevice: {device}")
print(f"Model:  {MODEL_NAME} ({PRETRAINED})")

print("\nLoading CLIP model...")
model, _, preprocess = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED,
)
tokenizer = open_clip.get_tokenizer(MODEL_NAME)
model = model.to(device)
model.eval()

context_length = int(getattr(model, "context_length", 77))
content_capacity = context_length - 2  # Reserve start/end special tokens.

# OpenCLIP's ViT-B-32 tokenizer exposes these IDs. Building token batches
# directly avoids decoding/re-tokenizing chunks and preserves token boundaries.
required_tokenizer_attrs = ("encode", "sot_token_id", "eot_token_id")
missing_attrs = [name for name in required_tokenizer_attrs if not hasattr(tokenizer, name)]
if missing_attrs:
    raise RuntimeError(
        "The loaded OpenCLIP tokenizer does not expose the expected token API: "
        + ", ".join(missing_attrs)
    )

if content_capacity <= 0:
    raise RuntimeError(f"Invalid CLIP context length: {context_length}")
if not 0 <= CHUNK_OVERLAP < content_capacity:
    raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than content capacity.")

print(f"CLIP loaded. Context: {context_length} tokens; "
      f"content per chunk: {content_capacity}; overlap: {CHUNK_OVERLAP}.")


# ============================================================
# 3. LOAD DATASET
# ============================================================

if not CSV_PATH.exists():
    raise FileNotFoundError(f"CSV file not found: {CSV_PATH.resolve()}")

df = pd.read_csv(CSV_PATH)
required_columns = {"image_id", "image_path", "caption", "query_file"}
missing_columns = required_columns - set(df.columns)
if missing_columns:
    raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

# Keep source captions intact; only convert missing values to empty strings
# for tokenization. The original metadata column is not rewritten.
total = len(df)
if total == 0:
    raise ValueError("CSV contains no records.")

print(f"\nLoaded {total:,} image-caption pairs.")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. IMAGE FILE LOOKUP
# ============================================================

def find_image(image_path):
    """Locate an image using its CSV path, with or without an extension."""
    image_path = Path(str(image_path))

    if image_path.is_absolute() and image_path.exists():
        return image_path

    project_relative = PROJECT_DIR / image_path
    if project_relative.exists():
        return project_relative

    if image_path.exists():
        return image_path.resolve()

    filename = image_path.name
    candidates = list(IMAGE_DIR.glob(filename + ".*"))
    if candidates:
        return candidates[0]

    if image_path.suffix:
        candidates = list(IMAGE_DIR.glob(image_path.stem + ".*"))
        if candidates:
            return candidates[0]

    return None


# ============================================================
# 5. FULL-CAPTION CHUNKING AND ENCODING
# ============================================================

def split_caption_token_ids(caption):
    """Return overlapping content-token chunks and their original offsets."""
    token_ids = tokenizer.encode(caption)
    if not token_ids:
        return [( [], 0, 0 )]

    step = content_capacity - CHUNK_OVERLAP
    chunks = []
    start = 0

    while start < len(token_ids):
        end = min(start + content_capacity, len(token_ids))
        chunks.append((token_ids[start:end], start, end))
        if end == len(token_ids):
            break
        start += step

    return chunks


def make_token_batch(content_chunks):
    """Build fixed-length CLIP token rows with SOT/EOT and zero padding."""
    rows = []
    for content_ids in content_chunks:
        row = [tokenizer.sot_token_id] + list(content_ids) + [tokenizer.eot_token_id]
        row.extend([0] * (context_length - len(row)))
        if len(row) != context_length:
            raise RuntimeError("Constructed token row does not match CLIP context length.")
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long, device=device)


def encode_captions_full(captions):
    """Encode every caption chunk and return one aggregate plus all chunk vectors."""
    caption_chunks = [split_caption_token_ids(caption) for caption in captions]

    flat_chunks = []
    flat_metadata = []
    chunk_ranges = []

    for caption_index, chunks in enumerate(caption_chunks):
        first_chunk = len(flat_chunks)
        for chunk_index, (content_ids, token_start, token_end) in enumerate(chunks):
            flat_chunks.append(content_ids)
            flat_metadata.append({
                "caption_index_in_batch": caption_index,
                "chunk_index": chunk_index,
                "token_start": token_start,
                "token_end": token_end,
                "content_token_count": len(content_ids),
            })
        chunk_ranges.append((first_chunk, len(flat_chunks)))

    encoded_parts = []
    with torch.no_grad():
        for start in range(0, len(flat_chunks), BATCH_SIZE):
            content_batch = flat_chunks[start:start + BATCH_SIZE]
            token_batch = make_token_batch(content_batch)
            vectors = model.encode_text(token_batch)
            vectors = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            encoded_parts.append(vectors.float().cpu())

    chunk_embeddings = torch.cat(encoded_parts, dim=0).numpy()

    # One vector per original caption preserves the existing V3 file contract.
    # Token-count-weighted mean gives longer chunks proportionate influence;
    # the final aggregate is normalized for cosine similarity.
    aggregate_embeddings = []
    for first, last in chunk_ranges:
        vectors = chunk_embeddings[first:last]
        weights = np.asarray(
            [max(flat_metadata[i]["content_token_count"], 1) for i in range(first, last)],
            dtype=np.float32,
        )
        aggregate = np.average(vectors, axis=0, weights=weights)
        norm = np.linalg.norm(aggregate)
        if norm > 0:
            aggregate = aggregate / norm
        aggregate_embeddings.append(aggregate.astype(np.float32))

    return (
        np.vstack(aggregate_embeddings).astype(np.float32),
        chunk_embeddings.astype(np.float32),
        flat_metadata,
    )


# ============================================================
# 6. GENERATE IMAGE AND CAPTION EMBEDDINGS
# ============================================================

all_image_embeddings = []
all_text_embeddings = []
all_chunk_embeddings = []
successful_metadata = []
chunk_metadata_rows = []

failed = 0
processed = 0
total_chunks = 0
num_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE

print("\nStarting embedding generation...\n")

for batch_number, start in enumerate(range(0, total, BATCH_SIZE), start=1):
    batch = df.iloc[start:start + BATCH_SIZE]
    images = []
    captions = []
    valid_rows = []

    for index, row in batch.iterrows():
        image_path = find_image(row["image_path"])
        if image_path is None:
            failed += 1
            continue

        try:
            with Image.open(image_path) as image:
                processed_image = preprocess(image.convert("RGB"))

            images.append(processed_image)
            caption = row["caption"]
            captions.append("" if pd.isna(caption) else str(caption))
            valid_rows.append(index)
        except Exception as exc:
            failed += 1
            print(f"\nSkipping {row['image_id']}: {exc}")

    if images:
        image_input = torch.stack(images).to(device)
        with torch.no_grad():
            image_vectors = model.encode_image(image_input)
            image_vectors = image_vectors / image_vectors.norm(
                dim=-1, keepdim=True
            ).clamp_min(1e-12)

        text_vectors, chunk_vectors, batch_chunk_metadata = encode_captions_full(captions)

        all_image_embeddings.append(image_vectors.float().cpu().numpy())
        all_text_embeddings.append(text_vectors)
        all_chunk_embeddings.append(chunk_vectors)

        # Convert batch-local chunk references to global successful-caption indices.
        successful_caption_offset = sum(len(part) for part in successful_metadata)
        for item in batch_chunk_metadata:
            item["caption_index"] = successful_caption_offset + item.pop("caption_index_in_batch")
            chunk_metadata_rows.append(item)

        total_chunks += len(chunk_vectors)
        successful_metadata.append(df.loc[valid_rows].copy())

    processed = min(start + len(batch), total)
    successful = sum(len(part) for part in successful_metadata)
    percentage = processed / total * 100

    print(
        f"\rProgress: {processed:>5}/{total} ({percentage:5.1f}%) | "
        f"Successful: {successful} | Failed: {failed} | "
        f"Caption chunks: {total_chunks} | Batch: {batch_number}/{num_batches}",
        end="",
        flush=True,
    )


# ============================================================
# 7. VALIDATE AND COMBINE
# ============================================================

if not all_image_embeddings:
    raise RuntimeError(
        "No images were successfully processed. Check data/images/ and CSV image paths."
    )

image_embeddings = np.vstack(all_image_embeddings).astype(np.float32)
text_embeddings = np.vstack(all_text_embeddings).astype(np.float32)
caption_chunk_embeddings = np.vstack(all_chunk_embeddings).astype(np.float32)
metadata = pd.concat(successful_metadata, ignore_index=True)
chunk_metadata = pd.DataFrame(chunk_metadata_rows)

if not (len(metadata) == len(image_embeddings) == len(text_embeddings)):
    raise RuntimeError("Metadata and image/caption embedding counts do not match.")
if len(chunk_metadata) != len(caption_chunk_embeddings):
    raise RuntimeError("Chunk metadata and chunk embedding counts do not match.")
if not np.allclose(np.linalg.norm(image_embeddings, axis=1), 1.0, atol=1e-4):
    raise RuntimeError("Image embeddings failed unit-normalization validation.")
if not np.allclose(np.linalg.norm(text_embeddings, axis=1), 1.0, atol=1e-4):
    raise RuntimeError("Aggregated caption embeddings failed unit-normalization validation.")
if not np.allclose(np.linalg.norm(caption_chunk_embeddings, axis=1), 1.0, atol=1e-4):
    raise RuntimeError("Caption chunk embeddings failed unit-normalization validation.")


# ============================================================
# 8. SAVE OUTPUTS
# ============================================================

np.save(OUTPUT_DIR / "image_embeddings.npy", image_embeddings)
np.save(OUTPUT_DIR / "text_embeddings.npy", text_embeddings)
metadata.to_csv(OUTPUT_DIR / "metadata.csv", index=False)

# Additional chunk-level outputs are retained for future retrieval strategies
# (for example, max similarity over chunks). Hybrid V3 does not require them.
np.save(OUTPUT_DIR / "caption_chunk_embeddings.npy", caption_chunk_embeddings)
chunk_metadata.to_csv(OUTPUT_DIR / "caption_chunk_metadata.csv", index=False)


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

long_caption_count = sum(
    len(split_caption_token_ids("" if pd.isna(value) else str(value))) > 1
    for value in metadata["caption"]
)

print("\n\n" + "=" * 58)
print("          EMBEDDING GENERATION COMPLETE")
print("=" * 58)
print(f"\nTotal pairs:                 {total}")
print(f"Successful:                  {len(metadata)}")
print(f"Failed:                      {failed}")
print(f"Captions requiring chunks:   {long_caption_count}")
print(f"Total caption chunks:        {len(caption_chunk_embeddings)}")
print(f"\nImage embeddings:             {image_embeddings.shape}")
print(f"Aggregated caption embeddings:{text_embeddings.shape}")
print(f"Individual chunk embeddings:  {caption_chunk_embeddings.shape}")
print(f"\nOutput directory:             {OUTPUT_DIR}")
print("\nSaved files:")
print("  - image_embeddings.npy")
print("  - text_embeddings.npy                 (one vector per full caption)")
print("  - metadata.csv                        (original full captions preserved)")
print("  - caption_chunk_embeddings.npy        (all individual chunk vectors)")
print("  - caption_chunk_metadata.csv          (chunk-to-caption mapping)")
print("\n" + "=" * 58)
print("                  DONE")
print("=" * 58)
