"""Hybrid V3 search worker for the PPMX SvelteKit frontend.

Loads paired image/caption embeddings, optional caption-chunk embeddings,
then ranks image and caption entities together using BM25 + CLIP Reciprocal
Rank Fusion (RRF). The --server JSON-lines protocol and response fields remain
compatible with src/routes/api/search/+server.ts.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch


DEFAULT_EMBEDDINGS_DIR = Path("embeddings/random_samples")
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"
RRF_K = 60
BM25_WEIGHT = 0.5
CLIP_CAPTION_WEIGHT = 0.5
CLIP_IMAGE_WEIGHT = 1.0
EXACT_BOOST = 0.001


def tokenize(text):
    if pd.isna(text):
        return []
    return re.findall(r"\b[a-z0-9]+(?:[-'][a-z0-9]+)*\b", str(text).lower())


def normalize_text(text):
    return " ".join(tokenize(text))


def has_exact_phrase(query, caption):
    phrase = normalize_text(query)
    if not phrase:
        return False
    return f" {phrase} " in f" {normalize_text(caption)} "


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = [tokenize(value) for value in documents]
        self.k1 = k1
        self.b = b
        self.n = len(self.documents)
        self.lengths = [len(document) for document in self.documents]
        self.avgdl = sum(self.lengths) / max(self.n, 1)
        self.term_freqs = [Counter(document) for document in self.documents]
        self.doc_freq = Counter()
        for document in self.documents:
            for term in set(document):
                self.doc_freq[term] += 1

    def scores(self, query):
        terms = tokenize(query)
        scores = np.zeros(self.n, dtype=np.float32)
        if not terms:
            return scores
        for index, frequencies in enumerate(self.term_freqs):
            length = self.lengths[index]
            score = 0.0
            for term in terms:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                df = self.doc_freq[term]
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * length / max(self.avgdl, 1e-12)
                )
                score += idf * (tf * (self.k1 + 1) / denominator)
            scores[index] = score
        return scores


def rank_lookup(scores):
    order = np.argsort(-scores, kind="stable")
    return {int(index): rank for rank, index in enumerate(order, start=1)}


def positive_rank_lookup(scores):
    indices = np.flatnonzero(scores > 0)
    if not len(indices):
        return {}
    ordered = indices[np.argsort(-scores[indices], kind="stable")]
    return {int(index): rank for rank, index in enumerate(ordered, start=1)}


def score_caption_chunks(query_vector, chunk_embeddings, chunk_metadata, caption_count):
    caption_indices = chunk_metadata["caption_index"].to_numpy(dtype=np.int64)
    if np.any(caption_indices < 0) or np.any(caption_indices >= caption_count):
        raise ValueError("Chunk metadata contains caption_index values outside metadata.csv.")

    scores = chunk_embeddings @ query_vector
    max_scores = np.full(caption_count, -np.inf, dtype=np.float32)
    best_rows = np.full(caption_count, -1, dtype=np.int64)
    for row_index, (caption_index, score) in enumerate(zip(caption_indices, scores)):
        if score > max_scores[caption_index]:
            max_scores[caption_index] = score
            best_rows[caption_index] = row_index

    if np.any(best_rows < 0):
        missing = np.flatnonzero(best_rows < 0)
        raise ValueError(
            f"Chunk metadata has no chunk for {len(missing)} captions; "
            f"first missing indices: {missing[:10].tolist()}"
        )
    return max_scores, chunk_metadata.iloc[best_rows].reset_index(drop=True)


class HybridSearchWorker:
    def __init__(self, embeddings_dir, model_name=MODEL_NAME, pretrained=PRETRAINED):
        directory = Path(embeddings_dir)
        metadata_path = directory / "metadata.csv"
        image_path = directory / "image_embeddings.npy"
        text_path = directory / "text_embeddings.npy"
        for required in (metadata_path, image_path, text_path):
            if not required.exists():
                raise FileNotFoundError(
                    f"Required embedding file not found: {required}. "
                    "Run generate_embeddings.py first."
                )

        self.metadata = pd.read_csv(metadata_path)
        required_columns = {"image_id", "image_path", "caption", "query_file"}
        missing = required_columns - set(self.metadata.columns)
        if missing:
            raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
        self.metadata["caption"] = self.metadata["caption"].fillna("").astype(str)

        self.image_embeddings = np.load(image_path).astype(np.float32, copy=False)
        self.text_embeddings = np.load(text_path).astype(np.float32, copy=False)
        if self.image_embeddings.ndim != 2 or self.text_embeddings.ndim != 2:
            raise ValueError("Image and caption embedding files must contain 2D arrays.")
        if not (len(self.metadata) == len(self.image_embeddings) == len(self.text_embeddings)):
            raise ValueError("Metadata and embedding row counts do not match.")
        if self.image_embeddings.shape != self.text_embeddings.shape:
            raise ValueError("Image and caption embeddings must have matching dimensions.")

        for name, vectors in (("image", self.image_embeddings), ("caption", self.text_embeddings)):
            norms = np.linalg.norm(vectors, axis=1)
            if not np.allclose(norms, 1.0, atol=1e-4):
                raise ValueError(f"{name.title()} embeddings are not unit-normalized.")

        chunk_vectors_path = directory / "caption_chunk_embeddings.npy"
        chunk_metadata_path = directory / "caption_chunk_metadata.csv"
        self.use_chunks = chunk_vectors_path.exists() and chunk_metadata_path.exists()
        self.chunk_embeddings = None
        self.chunk_metadata = None
        if self.use_chunks:
            self.chunk_embeddings = np.load(chunk_vectors_path).astype(np.float32, copy=False)
            self.chunk_metadata = pd.read_csv(chunk_metadata_path)
            required_chunk_columns = {
                "caption_index", "chunk_index", "token_start", "token_end", "content_token_count"
            }
            missing_chunks = required_chunk_columns - set(self.chunk_metadata.columns)
            if missing_chunks:
                raise ValueError(f"Chunk metadata is missing columns: {sorted(missing_chunks)}")
            if len(self.chunk_embeddings) != len(self.chunk_metadata):
                raise ValueError("Caption chunk embedding count does not match chunk metadata count.")
            if self.chunk_embeddings.ndim != 2 or self.chunk_embeddings.shape[1] != self.text_embeddings.shape[1]:
                raise ValueError("Caption chunk embedding dimensions do not match caption embeddings.")
            if not np.allclose(np.linalg.norm(self.chunk_embeddings, axis=1), 1.0, atol=1e-4):
                raise ValueError("Caption chunk embeddings are not unit-normalized.")
            if self.chunk_metadata["caption_index"].isna().any():
                raise ValueError("Chunk metadata contains missing caption_index values.")
            self.chunk_metadata["caption_index"] = self.chunk_metadata["caption_index"].astype(np.int64)

        self.bm25 = BM25(self.metadata["caption"].tolist())
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading OpenCLIP {model_name} ({pretrained}) on {self.device}...", file=sys.stderr)
        self.model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"Loaded {len(self.metadata):,} pairs; {self.image_embeddings.shape[1]} dimensions; "
              f"caption chunks: {'enabled' if self.use_chunks else 'not found (aggregate fallback)' }.",
              file=sys.stderr)

    def search(self, query, image_radius, caption_radius):
        tokens = self.tokenizer([query]).to(self.device)
        with torch.no_grad():
            query_vector = self.model.encode_text(tokens)
            query_vector = torch.nn.functional.normalize(query_vector, dim=-1)
        query_vector = query_vector.cpu().numpy()[0].astype(np.float32, copy=False)
        if query_vector.shape[0] != self.image_embeddings.shape[1]:
            raise ValueError("CLIP query dimension does not match stored embeddings.")

        image_scores = self.image_embeddings @ query_vector
        caption_aggregate_scores = self.text_embeddings @ query_vector
        if self.use_chunks:
            chunk_scores, best_chunks = score_caption_chunks(
                query_vector, self.chunk_embeddings, self.chunk_metadata, len(self.metadata)
            )
            caption_scores = np.maximum(caption_aggregate_scores, chunk_scores)
            best_chunk_index = best_chunks["chunk_index"].to_numpy(dtype=np.int64)
            best_chunk_start = best_chunks["token_start"].to_numpy(dtype=np.int64)
            best_chunk_end = best_chunks["token_end"].to_numpy(dtype=np.int64)
            chunk_counts = (self.chunk_metadata.groupby("caption_index").size()
                            .reindex(range(len(self.metadata)), fill_value=0).to_numpy(dtype=np.int64))
        else:
            chunk_scores = caption_aggregate_scores.copy()
            caption_scores = caption_aggregate_scores
            best_chunk_index = np.full(len(self.metadata), -1, dtype=np.int64)
            best_chunk_start = np.full(len(self.metadata), -1, dtype=np.int64)
            best_chunk_end = np.full(len(self.metadata), -1, dtype=np.int64)
            chunk_counts = np.zeros(len(self.metadata), dtype=np.int64)

        image_ranks = rank_lookup(image_scores)
        caption_ranks = rank_lookup(caption_scores)
        bm25_scores = self.bm25.scores(query)
        bm25_ranks = positive_rank_lookup(bm25_scores)
        exact_flags = [has_exact_phrase(query, caption) for caption in self.metadata["caption"]]

        image_min_similarity = 1.0 - image_radius
        caption_min_similarity = 1.0 - caption_radius
        entities = []
        for index, row in self.metadata.iterrows():
            image_in_radius = bool(image_scores[index] >= image_min_similarity)
            caption_in_radius = bool(caption_scores[index] >= caption_min_similarity)
            lexical_match = bool(bm25_scores[index] > 0)

            # Keep the frontend's existing modality sliders meaningful. A lexical
            # caption hit can also enter, even when its CLIP score is below threshold.
            image_hybrid = CLIP_IMAGE_WEIGHT / (RRF_K + image_ranks[index])
            caption_hybrid = (
                (BM25_WEIGHT / (RRF_K + bm25_ranks[index]) if index in bm25_ranks else 0.0)
                + CLIP_CAPTION_WEIGHT / (RRF_K + caption_ranks[index])
                + (EXACT_BOOST if exact_flags[index] else 0.0)
            )

            if image_in_radius:
                entities.append((image_hybrid, image_ranks[index], index, "image"))
            if caption_in_radius or lexical_match:
                entities.append((caption_hybrid, caption_ranks[index], index, "caption"))

        # One visual card per paired record. If both nodes qualify, keep the
        # stronger node's rank/type while exposing both modality scores.
        best_by_pair = {}
        for score, clip_rank, index, entity_type in entities:
            current = best_by_pair.get(index)
            candidate = (score, clip_rank, entity_type)
            if current is None or (-score, clip_rank, entity_type) < (-current[0], current[1], current[2]):
                best_by_pair[index] = candidate

        ranked = sorted(
            ((index, *value) for index, value in best_by_pair.items()),
            key=lambda item: (-item[1], item[2], item[0], item[3])
        )
        records = []
        for rank, (index, hybrid_score, clip_rank, entity_type) in enumerate(ranked, start=1):
            row = self.metadata.iloc[index]
            image_in_radius = bool(image_scores[index] >= image_min_similarity)
            caption_in_radius = bool(caption_scores[index] >= caption_min_similarity)
            record = {
                "rank": rank,
                "image_id": str(row["image_id"]),
                "image_path": str(row["image_path"]),
                "associated_caption": str(row["caption"]),
                "image_similarity": float(image_scores[index]),
                "caption_similarity": float(caption_scores[index]),
                # Preserve the individual modality and lexical ranks for the API/UI.
                "image_clip_rank": int(image_ranks[index]),
                "caption_clip_rank": int(caption_ranks[index]),
                "bm25_rank": int(bm25_ranks[index]) if index in bm25_ranks else None,
                "exact_phrase": bool(exact_flags[index]),
                "image_in_radius": image_in_radius,
                "caption_in_radius": caption_in_radius,
                "included_by": (
                    "image and caption" if image_in_radius and caption_in_radius
                    else "image" if image_in_radius
                    else "caption" if caption_in_radius
                    else "BM25"
                ),
                "entity_type": entity_type,
                "hybrid_score": float(hybrid_score),
                "bm25_score": float(bm25_scores[index]),
                "caption_aggregate_similarity": float(caption_aggregate_scores[index]),
                "caption_best_chunk_similarity": float(chunk_scores[index]),
                "best_chunk_index": int(best_chunk_index[index]),
                "best_chunk_token_start": int(best_chunk_start[index]),
                "best_chunk_token_end": int(best_chunk_end[index]),
                "caption_chunk_count": int(chunk_counts[index]),
                "image_cosine_distance_radius": float(image_radius),
                "caption_cosine_distance_radius": float(caption_radius),
                "image_minimum_similarity": float(image_min_similarity),
                "caption_minimum_similarity": float(caption_min_similarity),
                "query": query,
            }
            records.append(record)
        return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="Text query; omit for server mode")
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--pretrained", default=PRETRAINED)
    parser.add_argument("--image-radius", type=float, default=0.76,
                        help="Image cosine-distance radius (default similarity threshold 0.24)")
    parser.add_argument("--caption-radius", type=float, default=0.24,
                        help="Caption cosine-distance radius (default similarity threshold 0.76)")
    parser.add_argument("--server", action="store_true",
                        help="Read newline-delimited JSON requests and emit JSON responses")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    if not 0 <= args.image_radius <= 2 or not 0 <= args.caption_radius <= 2:
        parser.error("Search radii must be between 0 and 2.")

    # In server mode, stdout is reserved exclusively for JSON-line replies.
    if args.server:
        sys.stdout = sys.stderr

    worker = HybridSearchWorker(args.embeddings_dir, args.model, args.pretrained)

    if args.server:
        protocol_output = sys.__stdout__
        for line in sys.stdin:
            request = None
            try:
                request = json.loads(line)
                image_radius = float(request["image_radius"])
                caption_radius = float(request["caption_radius"])
                if not 0 <= image_radius <= 2 or not 0 <= caption_radius <= 2:
                    raise ValueError("Search radii must be between 0 and 2.")
                results = worker.search(str(request["query"]).strip(), image_radius, caption_radius)
                response = {"id": request["id"], "results": results}
            except Exception as error:
                response = {
                    "id": request.get("id") if isinstance(request, dict) else None,
                    "error": str(error),
                }
            print(json.dumps(response, ensure_ascii=False), file=protocol_output, flush=True)
        return

    if not args.query:
        parser.error("Provide a query or use --server.")
    results = worker.search(args.query, args.image_radius, args.caption_radius)
    if args.json:
        print(json.dumps(results, ensure_ascii=False))
    else:
        print(f"\n{len(results)} results for: {args.query}")
        for result in results[:20]:
            print(f"{result['rank']:>3}. [{result['entity_type']}] {result['image_id']} "
                  f"hybrid={result['hybrid_score']:.6f} image={result['image_similarity']:.4f} "
                  f"caption={result['caption_similarity']:.4f}")
            print(f"     {result['associated_caption'][:240]}")


if __name__ == "__main__":
    main()
