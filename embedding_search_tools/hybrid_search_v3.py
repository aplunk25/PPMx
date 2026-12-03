import argparse
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip


# ==================================================
# CONFIGURATION
# ==================================================

EMBEDDINGS_DIR = Path("embeddings/random_samples")
OUTPUT_DIR = Path("reports/hybrid_search_v3")

MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"

QUERIES = [
    "aedicule",
    "Venus",
    "Aphrodite",
    "Fourth Style",
    "cubicle",
    "garden painting",
    "female",
    "mythological woman",
    "Cupid",
    "architectural decoration",
]

TOP_K = 10
RRF_K = 60

BM25_WEIGHT = 0.5
CLIP_CAPTION_WEIGHT = 0.5
CLIP_IMAGE_WEIGHT = 1.0

EXACT_BOOSTS = [0.0, 0.001, 0.002]


# ==================================================
# TEXT PROCESSING
# ==================================================

def tokenize(text):
    if pd.isna(text):
        return []

    return re.findall(
        r"\b[a-z0-9]+(?:[-'][a-z0-9]+)*\b",
        str(text).lower()
    )


def normalize_text(text):
    return " ".join(tokenize(text))


def has_exact_phrase(query, caption):
    phrase = normalize_text(query)
    text = normalize_text(caption)

    if not phrase:
        return False

    return f" {phrase} " in f" {text} "


# ==================================================
# BM25
# ==================================================

class BM25:

    def __init__(self, documents, k1=1.5, b=0.75):

        self.documents = [tokenize(x) for x in documents]
        self.k1 = k1
        self.b = b
        self.n = len(self.documents)

        self.lengths = [
            len(document) for document in self.documents
        ]

        self.avgdl = sum(self.lengths) / max(self.n, 1)

        self.term_freqs = [
            Counter(document)
            for document in self.documents
        ]

        self.doc_freq = Counter()

        for document in self.documents:
            for term in set(document):
                self.doc_freq[term] += 1

    def score(self, query, index):

        score = 0.0
        frequencies = self.term_freqs[index]
        length = self.lengths[index]

        for term in tokenize(query):

            tf = frequencies.get(term, 0)

            if tf == 0:
                continue

            df = self.doc_freq[term]

            idf = math.log(
                1 + (self.n - df + 0.5) / (df + 0.5)
            )

            denominator = tf + self.k1 * (
                1 - self.b + self.b * length / self.avgdl
            )

            score += idf * (
                tf * (self.k1 + 1) / denominator
            )

        return score


# ==================================================
# RANKING HELPERS
# ==================================================

def get_ranking(scores):
    return np.argsort(-scores, kind="stable")


def get_rank_lookup(ranking):
    return {
        int(index): rank
        for rank, index in enumerate(ranking, start=1)
    }


def get_positive_bm25_ranking(scores):
    """
    Only documents with a positive BM25 score receive
    lexical ranking positions and RRF contributions.
    """

    positive_indices = np.flatnonzero(scores > 0)

    if len(positive_indices) == 0:
        return []

    ordered = positive_indices[
        np.argsort(-scores[positive_indices], kind="stable")
    ]

    return [
        (int(index), rank)
        for rank, index in enumerate(ordered, start=1)
    ]


def score_caption_chunks(query_vector, chunk_embeddings, chunk_metadata, caption_count):
    """
    Score every chunk and retain the strongest chunk per caption.

    Returns per-caption maximum chunk similarity plus the metadata for the
    best-matching chunk. Chunk vectors are normalized, so dot products are
    cosine similarities.
    """

    caption_indices = chunk_metadata["caption_index"].to_numpy(dtype=np.int64)
    chunk_scores = chunk_embeddings @ query_vector

    if np.any(caption_indices < 0) or np.any(caption_indices >= caption_count):
        raise ValueError("Chunk metadata contains caption_index values outside metadata.csv.")

    max_scores = np.full(caption_count, -np.inf, dtype=np.float32)
    best_chunk_rows = np.full(caption_count, -1, dtype=np.int64)

    # Keep the strongest individual chunk for each original caption.
    for chunk_row, (caption_index, score) in enumerate(zip(caption_indices, chunk_scores)):
        if score > max_scores[caption_index]:
            max_scores[caption_index] = score
            best_chunk_rows[caption_index] = chunk_row

    if np.any(best_chunk_rows < 0):
        missing = np.flatnonzero(best_chunk_rows < 0)
        raise ValueError(
            f"Chunk metadata has no chunk for {len(missing)} captions; "
            f"first missing indices: {missing[:10].tolist()}"
        )

    best_chunks = chunk_metadata.iloc[best_chunk_rows].reset_index(drop=True)
    return max_scores, best_chunks


# ==================================================
# HYBRID SCORING
# ==================================================

def build_hybrid_scores(
    metadata,
    bm25_scores,
    bm25_rank_lookup,
    caption_rank_lookup,
    image_rank_lookup,
    exact_flags,
    exact_boost
):

    results = {}

    for index in range(len(metadata)):

        # ------------------------------------------
        # Caption contribution
        # ------------------------------------------

        bm25_rank = bm25_rank_lookup.get(index)

        bm25_contribution = 0.0

        if bm25_rank is not None:
            bm25_contribution = (
                BM25_WEIGHT / (RRF_K + bm25_rank)
            )

        clip_caption_contribution = (
            CLIP_CAPTION_WEIGHT
            / (RRF_K + caption_rank_lookup[index])
        )

        exact_contribution = (
            exact_boost if exact_flags[index] else 0.0
        )

        caption_score = (
            bm25_contribution
            + clip_caption_contribution
            + exact_contribution
        )

        # ------------------------------------------
        # Image contribution
        # ------------------------------------------

        image_contribution = (
            CLIP_IMAGE_WEIGHT
            / (RRF_K + image_rank_lookup[index])
        )

        results[f"caption:{index}"] = {
            "score": caption_score,
            "bm25_contribution": bm25_contribution,
            "clip_caption_contribution": clip_caption_contribution,
            "clip_image_contribution": 0.0,
            "exact_contribution": exact_contribution,
        }

        results[f"image:{index}"] = {
            "score": image_contribution,
            "bm25_contribution": 0.0,
            "clip_caption_contribution": 0.0,
            "clip_image_contribution": image_contribution,
            "exact_contribution": 0.0,
        }

    return results


def rank_entities(
    fused_scores,
    caption_rank_lookup,
    image_rank_lookup
):

    def tie_break(entity_id):

        entity_type, index_string = entity_id.split(":")
        index = int(index_string)

        # Use the corresponding CLIP rank to break
        # exact score ties rather than preferring a modality.
        clip_rank = (
            image_rank_lookup[index]
            if entity_type == "image"
            else caption_rank_lookup[index]
        )

        return (
            -fused_scores[entity_id]["score"],
            clip_rank,
            index,
            entity_type
        )

    return sorted(
        fused_scores.keys(),
        key=tie_break
    )


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K
    )

    parser.add_argument(
        "--model",
        default=MODEL_NAME
    )

    parser.add_argument(
        "--pretrained",
        default=PRETRAINED
    )

    parser.add_argument(
        "--queries",
        nargs="+",
        default=QUERIES
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # Load data
    # --------------------------------------------------

    print("Loading metadata and embeddings...")

    metadata = pd.read_csv(
        EMBEDDINGS_DIR / "metadata.csv"
    )

    required_columns = [
        "image_id",
        "image_path",
        "caption",
        "query_file"
    ]

    missing = [
        col for col in required_columns
        if col not in metadata.columns
    ]

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    metadata["caption"] = (
        metadata["caption"].fillna("").astype(str)
    )

    image_embeddings = np.load(
        EMBEDDINGS_DIR / "image_embeddings.npy"
    )

    text_embeddings = np.load(
        EMBEDDINGS_DIR / "text_embeddings.npy"
    )

    chunk_embeddings_path = EMBEDDINGS_DIR / "caption_chunk_embeddings.npy"
    chunk_metadata_path = EMBEDDINGS_DIR / "caption_chunk_metadata.csv"

    use_chunk_search = chunk_embeddings_path.exists() and chunk_metadata_path.exists()

    if use_chunk_search:
        print("Loading full-caption chunk embeddings...")
        caption_chunk_embeddings = np.load(chunk_embeddings_path)
        chunk_metadata = pd.read_csv(chunk_metadata_path)

        required_chunk_columns = {
            "caption_index", "chunk_index", "token_start", "token_end",
            "content_token_count"
        }
        missing_chunk_columns = required_chunk_columns - set(chunk_metadata.columns)
        if missing_chunk_columns:
            raise ValueError(
                f"Chunk metadata is missing columns: {sorted(missing_chunk_columns)}"
            )

        if len(caption_chunk_embeddings) != len(chunk_metadata):
            raise ValueError(
                "Caption chunk embedding count does not match chunk metadata count."
            )
        if caption_chunk_embeddings.ndim != 2:
            raise ValueError("Caption chunk embeddings must be a 2D array.")
        if caption_chunk_embeddings.shape[1] != text_embeddings.shape[1]:
            raise ValueError("Caption chunk dimensions differ from stored caption dimensions.")

        chunk_norms = np.linalg.norm(caption_chunk_embeddings, axis=1)
        if not np.allclose(chunk_norms, 1.0, atol=1e-4):
            raise ValueError("Caption chunk embeddings are not normalized.")

        if chunk_metadata["caption_index"].isna().any():
            raise ValueError("Chunk metadata contains missing caption_index values.")
        chunk_metadata["caption_index"] = chunk_metadata["caption_index"].astype(np.int64)
        print(f"Loaded {len(caption_chunk_embeddings):,} caption chunks.")
    else:
        caption_chunk_embeddings = None
        chunk_metadata = None
        print(
            "WARNING: Caption chunk files were not both found. "
            "Falling back to aggregated caption embeddings."
        )

    if not (
        len(metadata)
        == len(image_embeddings)
        == len(text_embeddings)
    ):
        raise ValueError(
            "Metadata and embedding counts do not match."
        )

    if image_embeddings.shape[1] != text_embeddings.shape[1]:
        raise ValueError(
            "Image and caption dimensions differ."
        )

    # Verify normalization.
    image_norms = np.linalg.norm(image_embeddings, axis=1)
    text_norms = np.linalg.norm(text_embeddings, axis=1)

    if not (
        np.allclose(image_norms, 1.0, atol=1e-4)
        and np.allclose(text_norms, 1.0, atol=1e-4)
    ):
        raise ValueError(
            "Embeddings are not normalized."
        )

    print(f"Loaded {len(metadata):,} image-caption pairs.")
    print(f"Embedding dimensions: {image_embeddings.shape[1]}")
    print(
        "Caption retrieval: "
        + ("aggregate + best chunk" if use_chunk_search else "aggregate only (legacy fallback)")
    )

    # --------------------------------------------------
    # Build BM25
    # --------------------------------------------------

    print("\nBuilding BM25 index...")

    bm25 = BM25(metadata["caption"].tolist())

    # --------------------------------------------------
    # Load CLIP
    # --------------------------------------------------

    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nLoading CLIP: {args.model} / {args.pretrained}")
    print(f"Device: {device}")

    model, _, _ = open_clip.create_model_and_transforms(
        args.model,
        pretrained=args.pretrained
    )

    tokenizer = open_clip.get_tokenizer(args.model)

    model = model.to(device)
    model.eval()

    # --------------------------------------------------
    # Search
    # --------------------------------------------------

    all_results = []
    all_summaries = []

    for query in args.queries:

        print(f"\nSearching: {query}")

        # ------------------------------------------
        # BM25
        # ------------------------------------------

        bm25_scores = np.array([
            bm25.score(query, i)
            for i in range(len(metadata))
        ])

        positive_bm25 = get_positive_bm25_ranking(
            bm25_scores
        )

        bm25_rank_lookup = {
            index: rank
            for index, rank in positive_bm25
        }

        # ------------------------------------------
        # CLIP query embedding
        # ------------------------------------------

        tokens = tokenizer([query]).to(device)

        with torch.no_grad():

            query_vector = model.encode_text(tokens)

            query_vector /= query_vector.norm(
                dim=-1,
                keepdim=True
            )

        query_vector = query_vector.cpu().numpy()[0]

        if query_vector.shape[0] != image_embeddings.shape[1]:
            raise ValueError(
                "CLIP query dimension does not match "
                "stored embeddings. Check model settings."
            )

        # Cosine similarity. Image scoring is unchanged.
        image_scores = image_embeddings @ query_vector
        caption_aggregate_scores = text_embeddings @ query_vector

        if use_chunk_search:
            caption_chunk_scores, best_chunks = score_caption_chunks(
                query_vector=query_vector,
                chunk_embeddings=caption_chunk_embeddings,
                chunk_metadata=chunk_metadata,
                caption_count=len(metadata),
            )

            # Use the stronger of the full-caption aggregate and its best
            # individual chunk. This preserves the aggregate signal while
            # allowing details late in long captions to rank highly.
            caption_scores = np.maximum(
                caption_aggregate_scores, caption_chunk_scores
            )
            best_chunk_indices = best_chunks["chunk_index"].to_numpy(dtype=np.int64)
            best_chunk_starts = best_chunks["token_start"].to_numpy(dtype=np.int64)
            best_chunk_ends = best_chunks["token_end"].to_numpy(dtype=np.int64)
            caption_chunk_counts = (
                chunk_metadata.groupby("caption_index").size()
                .reindex(range(len(metadata)), fill_value=0)
                .to_numpy(dtype=np.int64)
            )
        else:
            caption_chunk_scores = caption_aggregate_scores.copy()
            caption_scores = caption_aggregate_scores
            best_chunk_indices = np.full(len(metadata), -1, dtype=np.int64)
            best_chunk_starts = np.full(len(metadata), -1, dtype=np.int64)
            best_chunk_ends = np.full(len(metadata), -1, dtype=np.int64)
            caption_chunk_counts = np.zeros(len(metadata), dtype=np.int64)

        image_ranking = get_ranking(image_scores)
        caption_ranking = get_ranking(caption_scores)

        image_rank_lookup = get_rank_lookup(image_ranking)
        caption_rank_lookup = get_rank_lookup(caption_ranking)

        exact_flags = [
            has_exact_phrase(query, caption)
            for caption in metadata["caption"]
        ]

        # ------------------------------------------
        # Evaluate three variants
        # ------------------------------------------

        for boost in EXACT_BOOSTS:

            variant = (
                "V3_BASELINE"
                if boost == 0
                else f"V3_EXACT_{boost:.3f}"
            )

            fused_scores = build_hybrid_scores(
                metadata=metadata,
                bm25_scores=bm25_scores,
                bm25_rank_lookup=bm25_rank_lookup,
                caption_rank_lookup=caption_rank_lookup,
                image_rank_lookup=image_rank_lookup,
                exact_flags=exact_flags,
                exact_boost=boost
            )

            ranked_entities = rank_entities(
                fused_scores,
                caption_rank_lookup,
                image_rank_lookup
            )

            top_entities = ranked_entities[:args.top_k]

            image_count = 0
            caption_count = 0
            exact_count = 0
            bm25_supported_count = 0

            for rank, entity_id in enumerate(
                top_entities,
                start=1
            ):

                entity_type, index_string = entity_id.split(":")
                index = int(index_string)

                row = metadata.iloc[index]
                contributions = fused_scores[entity_id]

                exact = (
                    entity_type == "caption"
                    and exact_flags[index]
                )

                if entity_type == "image":
                    image_count += 1
                else:
                    caption_count += 1

                if exact:
                    exact_count += 1

                if (
                    entity_type == "caption"
                    and bm25_scores[index] > 0
                ):
                    bm25_supported_count += 1

                all_results.append({

                    "query": query,
                    "variant": variant,
                    "rank": rank,

                    "hybrid_score": contributions["score"],

                    "entity_type": entity_type,

                    "image_id": row["image_id"],
                    "image_path": row["image_path"],
                    "caption": row["caption"],
                    "query_file": row["query_file"],

                    "exact_phrase_match": exact,

                    # Raw retrieval scores.
                    "bm25_score": bm25_scores[index],
                    "clip_caption_score": caption_scores[index],
                    "clip_caption_aggregate_score": caption_aggregate_scores[index],
                    "clip_caption_best_chunk_score": caption_chunk_scores[index],
                    "best_caption_chunk_index": best_chunk_indices[index],
                    "best_caption_chunk_token_start": best_chunk_starts[index],
                    "best_caption_chunk_token_end": best_chunk_ends[index],
                    "caption_chunk_count": caption_chunk_counts[index],
                    "clip_image_score": image_scores[index],

                    # Original ranks.
                    "bm25_rank": bm25_rank_lookup.get(index),
                    "clip_caption_rank": caption_rank_lookup[index],
                    "clip_image_rank": image_rank_lookup[index],

                    # Actual fusion contributions.
                    "bm25_contribution": contributions[
                        "bm25_contribution"
                    ],

                    "clip_caption_contribution": contributions[
                        "clip_caption_contribution"
                    ],

                    "clip_image_contribution": contributions[
                        "clip_image_contribution"
                    ],

                    "exact_boost_contribution": contributions[
                        "exact_contribution"
                    ],

                })

            top_result = (
                fused_scores[top_entities[0]]
                if top_entities else None
            )

            all_summaries.append({

                "query": query,
                "variant": variant,

                "top_k": args.top_k,

                "images": image_count,
                "captions": caption_count,

                "image_share": (
                    image_count / args.top_k
                    if args.top_k else 0
                ),

                "exact_phrase_matches": exact_count,
                "bm25_supported_captions": bm25_supported_count,

                "positive_bm25_documents": len(positive_bm25),

                "top_result_type": (
                    top_entities[0].split(":")[0]
                    if top_entities else None
                ),

                "top_result_score": (
                    top_result["score"]
                    if top_result else 0.0
                ),

            })

            print(
                f"  {variant}: "
                f"{image_count} images, "
                f"{caption_count} captions, "
                f"{exact_count} exact matches, "
                f"{bm25_supported_count} BM25-supported captions"
            )

    # --------------------------------------------------
    # Save reports
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(all_results)
    summary_df = pd.DataFrame(all_summaries)

    results_path = OUTPUT_DIR / "hybrid_v3_results.csv"
    summary_path = OUTPUT_DIR / "hybrid_v3_summary.csv"

    results_df.to_csv(results_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n================================")
    print("HYBRID SEARCH V3 COMPLETE")
    print("================================")

    print(f"Results: {results_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
