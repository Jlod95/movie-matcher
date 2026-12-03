"""Do plot embeddings capture a film's vibe? Prints coverage and neighbours.

First run fetches the 200 plots (cached in data/raw/wikipedia/plots/) and
downloads the embedding model; later runs reuse data/derived/vibe.npz.
Run from the project root:  .venv\\Scripts\\python scripts\\check_vibe.py
"""

import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import GENRE_WEIGHT, PLOT_WEIGHT
from src.vibe import embed_plots, nearest, similarity_matrices
from src.wikidata import fetch_top_films
from src.wikipedia import fetch_plot, title_from_url

films = fetch_top_films(200)
by_id = {f["id"]: f for f in films}
plots = {f["id"]: fetch_plot(title_from_url(f["wikipedia_url"])) for f in films}
snapshot = embed_plots(films)

lengths = [len(p.split()) for p in plots.values() if p]
print(
    f"Films with a plot: {len(lengths)} of {len(films)} ({len(lengths) / len(films):.0%})"
)
print(f"Median plot length: {statistics.median(lengths):.0f} words")


def name(film_id: str) -> str:
    return f"{by_id[film_id]['label']} ({by_id[film_id]['year']})"


ids = snapshot["ids"]
rows, cols = np.triu_indices(len(ids), k=1)


def pair_similarities(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity of every distinct pair (the upper triangle)."""
    return (vectors @ vectors.T)[rows, cols]


print(f"\nPairwise similarity across {len(rows)} pairs:")
print("                 min    p10  median   p90    max")
for label, key in [("raw", "raw_vectors"), ("mean-centred", "vectors")]:
    stats = np.percentile(pair_similarities(snapshot[key]), [0, 10, 50, 90, 100])
    print(f"  {label:<12}" + "".join(f"{v:7.2f}" for v in stats))

print("\nNearest by plot (mean-centred):")
for title in [
    "The Matrix",
    "Forrest Gump",
    "Toy Story",
    "The Godfather",
    "The Shining",
    "The Lion King",
]:
    film = next((f for f in films if f["label"] == title), None)
    if film is None:
        print(f"  {title}: not in the top 200")
        continue
    neighbours = ", ".join(
        f"{by_id[i]['label']} {s:.2f}" for i, s in nearest(film["id"])
    )
    print(f"  {name(film['id'])}: {neighbours}")

genres = {f["id"]: {g["id"] for g in f.get("genres", [])} for f in films}
vibe, plot, genre = similarity_matrices(
    ids, dict(zip(ids, snapshot["vectors"])), genres
)
print(
    f"\nNearest 5 before and after genre (vibe = {PLOT_WEIGHT} x plot"
    f" + {GENRE_WEIGHT} x genre overlap):"
)
for title in ["The Shining", "Toy Story"]:
    film = next((f for f in films if f["label"] == title), None)
    if film is None:
        print(f"  {title}: not in the top 200")
        continue
    row = ids.index(film["id"])
    print(
        f"  {name(film['id'])}  genres: {', '.join(g['name'] for g in film['genres'])}"
    )
    for label, matrix in [("plot only", plot), ("with genre", vibe)]:
        order = [i for i in np.argsort(-matrix[row]) if i != row][:5]
        listed = ", ".join(
            f"{by_id[ids[i]]['label']} {matrix[row, i]:.2f} (g {genre[row, i]:.2f})"
            for i in order
        )
        print(f"    {label:<10}: {listed}")

similarity = pair_similarities(snapshot["vectors"])
order = np.argsort(-similarity)

print("\nMost similar pairs (mean-centred):")
for i in order[:5]:
    print(f"  {similarity[i]:.2f}  {name(ids[rows[i]])} / {name(ids[cols[i]])}")
print("Least similar pairs (mean-centred):")
for i in order[::-1][:5]:
    print(f"  {similarity[i]:.2f}  {name(ids[rows[i]])} / {name(ids[cols[i]])}")
