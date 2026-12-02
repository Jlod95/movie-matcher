"""A film's "vibe": an embedding of its Wikipedia plot summary.

bge-small-en-v1.5 only reads ~512 tokens (~380 words) and most plots are
longer, so each plot is split into overlapping 250-word chunks, every chunk is
embedded, and the chunk vectors are averaged and re-normalised. With unit
vectors, cosine similarity is just the dot product.

The vectors are saved as a hash-stamped snapshot: rebuilt only when the plot
texts (or the model/chunk settings) change.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.wikipedia import fetch_plot, title_from_url

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_WORDS = 250
OVERLAP_WORDS = 50
EMBED_BATCH_SIZE = 16
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_PATH = PROJECT_ROOT / "data" / "derived" / "vibe.npz"

Embedder = Callable[[list[str]], np.ndarray]


def chunk_words(text: str) -> list[str]:
    """Split text into CHUNK_WORDS-word chunks, each overlapping the last by
    OVERLAP_WORDS. 600 words -> words 0-250, 200-450, 400-600."""
    words = text.split()
    if not words:
        return []
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks, start = [], 0
    while True:
        chunks.append(" ".join(words[start : start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            return chunks
        start += step


def plots_hash(plots: dict[str, str]) -> str:
    """SHA-256 of the plot texts plus the settings that shape the vectors."""
    payload = {
        "model": MODEL_NAME,
        "chunk_words": CHUNK_WORDS,
        "overlap_words": OVERLAP_WORDS,
        "plots": plots,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _fastembed() -> Embedder:
    from fastembed import TextEmbedding  # imported here so tests never load it

    model = TextEmbedding(MODEL_NAME)
    # The default batch of 256 chunks needed one 2.2 GB block and failed.
    return lambda texts: np.array(list(model.embed(texts, batch_size=EMBED_BATCH_SIZE)))


def embed_plots(films: list[dict], embed: Embedder | None = None) -> dict:
    """Return {"ids", "vectors", "hash"} for every film with a non-empty plot.

    Loads data/derived/vibe.npz if its hash matches the current plots;
    otherwise embeds them (with fastembed unless `embed` is given) and saves it.
    """
    plots = {f["id"]: fetch_plot(title_from_url(f["wikipedia_url"])) for f in films}
    digest = plots_hash(plots)

    if SNAPSHOT_PATH.exists():
        snapshot = load_snapshot()
        if snapshot["hash"] == digest:
            return snapshot

    embed = embed or _fastembed()
    ids, chunks, owner = [], [], []
    for film_id, plot in plots.items():
        film_chunks = chunk_words(plot)
        if film_chunks:
            ids.append(film_id)
            chunks.extend(film_chunks)
            owner.extend([len(ids) - 1] * len(film_chunks))

    if chunks:
        chunk_vectors = np.asarray(embed(chunks), dtype=np.float32)
        owner = np.array(owner)
        vectors = np.stack(
            [chunk_vectors[owner == i].mean(axis=0) for i in range(len(ids))]
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    else:
        vectors = np.zeros((0, 0), dtype=np.float32)

    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SNAPSHOT_PATH, ids=np.array(ids, dtype=str), vectors=vectors, hash=digest)
    return {"ids": ids, "vectors": vectors, "hash": digest}


def load_snapshot() -> dict:
    with np.load(SNAPSHOT_PATH) as data:
        return {
            "ids": [str(i) for i in data["ids"]],
            "vectors": data["vectors"],
            "hash": str(data["hash"]),
        }


def nearest(film_id: str, k: int = 5) -> list[tuple[str, float]]:
    """The k films whose plots are most similar to `film_id`'s, as (id, cosine)."""
    snapshot = load_snapshot()
    ids, vectors = snapshot["ids"], snapshot["vectors"]
    if film_id not in ids:
        raise ValueError(f"No plot vector for film {film_id!r}")
    similarities = vectors @ vectors[ids.index(film_id)]
    order = [i for i in np.argsort(-similarities) if ids[i] != film_id]
    return [(ids[i], float(similarities[i])) for i in order[:k]]
