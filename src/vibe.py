"""A film's "vibe": an embedding of its Wikipedia plot summary.

bge-small-en-v1.5 only reads ~512 tokens (~380 words) and most plots are
longer, so each plot is split into overlapping 250-word chunks, every chunk is
embedded, and the chunk vectors are averaged and re-normalised. With unit
vectors, cosine similarity is just the dot product.

Raw plot vectors all point roughly the same way (every plot is "a story about
people"), so nearly every pair scored 0.75-0.96. Mean-centring subtracts the
average film vector and re-normalises, so similarity measures how two films
differ from a typical film in the same direction. The mean is stored in the
snapshot so any vector compared later is centred the same way.

The vectors are saved as a hash-stamped snapshot: rebuilt only when the plot
texts (or the model/chunk settings) change.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.config import GENRE_WEIGHT, PLOT_WEIGHT
from src.wikipedia import fetch_plot, title_from_url

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHUNK_WORDS = 250
OVERLAP_WORDS = 50
EMBED_BATCH_SIZE = 16
SNAPSHOT_FORMAT = 2  # 2 = adds raw_vectors and mean; bumping it forces a rebuild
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
        "snapshot_format": SNAPSHOT_FORMAT,
        "plots": plots,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def fastembed_embedder() -> Embedder:
    from fastembed import TextEmbedding  # imported here so tests never load it

    model = TextEmbedding(MODEL_NAME)
    # The default batch of 256 chunks needed one 2.2 GB block and failed.
    return lambda texts: np.array(list(model.embed(texts, batch_size=EMBED_BATCH_SIZE)))


def mean_centre(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract the average vector, then re-normalise. Returns (centred, mean)."""
    if len(vectors) == 0:
        return vectors, np.zeros(vectors.shape[1:], dtype=np.float32)
    mean = vectors.mean(axis=0)
    return _normalise(vectors - mean), mean


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)  # leave all-zero rows as zero


def embed_plots(films: list[dict], embed: Embedder | None = None) -> dict:
    """Return {"ids", "vectors", "raw_vectors", "mean", "hash"} for every film
    with a non-empty plot. "vectors" are mean-centred; "raw_vectors" are not.

    Loads data/derived/vibe.npz if its hash matches the current plots;
    otherwise embeds them (with fastembed unless `embed` is given) and saves it.
    """
    plots = {f["id"]: fetch_plot(title_from_url(f["wikipedia_url"])) for f in films}
    digest = plots_hash(plots)

    if SNAPSHOT_PATH.exists():
        with np.load(SNAPSHOT_PATH) as data:
            stored_hash = str(data["hash"])
        if stored_hash == digest:
            return load_snapshot()

    embed = embed or fastembed_embedder()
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
        raw = _normalise(
            np.stack([chunk_vectors[owner == i].mean(axis=0) for i in range(len(ids))])
        )
    else:
        raw = np.zeros((0, 0), dtype=np.float32)
    vectors, mean = mean_centre(raw)

    save_snapshot(SNAPSHOT_PATH, ids, vectors, raw, mean, digest)
    return load_snapshot()


def save_snapshot(
    path: Path,
    ids: list[str],
    vectors: np.ndarray,
    raw: np.ndarray | None,
    mean: np.ndarray,
    digest: str,
) -> None:
    """Save a snapshot; `raw` (un-centred vectors) is optional, since the
    centred vectors and the mean are all that chain search needs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if raw is None else {"raw_vectors": raw}
    np.savez(
        path,
        ids=np.array(ids, dtype=str),
        vectors=vectors,
        mean=mean,
        hash=digest,
        **extra,
    )


def load_snapshot(path: Path | None = None) -> dict:
    """Load a snapshot; raw_vectors is None if it was saved without them."""
    with np.load(path or SNAPSHOT_PATH) as data:
        return {
            "ids": [str(i) for i in data["ids"]],
            "vectors": data["vectors"],
            "raw_vectors": data.get("raw_vectors"),
            "mean": data["mean"],
            "hash": str(data["hash"]),
        }


def nearest(film_id: str, k: int = 5) -> list[tuple[str, float]]:
    """The k films whose plots are most similar to `film_id`'s, as (id, cosine
    of the mean-centred vectors)."""
    snapshot = load_snapshot()
    ids, vectors = snapshot["ids"], snapshot["vectors"]
    if film_id not in ids:
        raise ValueError(f"No plot vector for film {film_id!r}")
    similarities = vectors @ vectors[ids.index(film_id)]
    order = [i for i in np.argsort(-similarities) if ids[i] != film_id]
    return [(ids[i], float(similarities[i])) for i in order[:k]]


def genre_overlap(a: set[str], b: set[str]) -> float:
    """Jaccard overlap of two genre sets: shared / combined (0 if both empty)."""
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def similarity_matrices(
    ids: list[str], vectors: dict[str, np.ndarray], genres: dict[str, set[str]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vibe, plot, genre) similarity for every pair of `ids`.

    vibe = PLOT_WEIGHT x plot + GENRE_WEIGHT x genre (weights in src/config.py).
    """
    matrix = np.stack([vectors[i] for i in ids])
    plot = matrix @ matrix.T
    # Jaccard for every pair at once: films x genres 0/1 matrix, so
    # shared = M @ M.T and combined = |a| + |b| - shared.
    names = sorted({g for i in ids for g in genres.get(i, ())})
    column = {g: c for c, g in enumerate(names)}
    member = np.zeros((len(ids), len(names)), dtype=plot.dtype)
    for row, film_id in enumerate(ids):
        for g in genres.get(film_id, ()):
            member[row, column[g]] = 1
    shared = member @ member.T
    sizes = member.sum(axis=1)
    combined = sizes[:, None] + sizes[None, :] - shared
    genre = np.divide(shared, combined, out=np.zeros_like(shared), where=combined > 0)
    return PLOT_WEIGHT * plot + GENRE_WEIGHT * genre, plot, genre
