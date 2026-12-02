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

from src.vibe import embed_plots, nearest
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


print("\nNearest by plot:")
for title in [
    "The Matrix",
    "Forrest Gump",
    "Toy Story",
    "The Godfather",
    "The Shining",
]:
    film = next((f for f in films if f["label"] == title), None)
    if film is None:
        print(f"  {title}: not in the top 200")
        continue
    neighbours = ", ".join(
        f"{by_id[i]['label']} {s:.2f}" for i, s in nearest(film["id"])
    )
    print(f"  {name(film['id'])}: {neighbours}")

ids, vectors = snapshot["ids"], snapshot["vectors"]
similarity = vectors @ vectors.T
rows, cols = np.triu_indices(len(ids), k=1)
order = np.argsort(-similarity[rows, cols])

print("\nMost similar pairs:")
for i in order[:5]:
    a, b = ids[rows[i]], ids[cols[i]]
    print(f"  {similarity[rows[i], cols[i]]:.2f}  {name(a)} / {name(b)}")
print("Least similar pairs:")
for i in order[::-1][:5]:
    a, b = ids[rows[i]], ids[cols[i]]
    print(f"  {similarity[rows[i], cols[i]]:.2f}  {name(a)} / {name(b)}")
