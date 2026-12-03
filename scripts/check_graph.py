"""How well connected is the film graph, and do hub films dominate the chains?

Run from the project root:  .venv\\Scripts\\python scripts\\check_graph.py
Uses the 5,000-film catalogue and its precomputed links (no network). With
12.5 million film pairs, everything is measured on a random sample.
"""

import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app import CATALOGUE_DIR
from src.graph import find_chains, load_graph

SAMPLE = 500

graph = load_graph(CATALOGUE_DIR)
films = graph["films"]

kinds = Counter()
for a, neighbours in graph["links"].items():
    for b, link in neighbours.items():
        if a < b:
            plot, people = link["match"] is not None, link["people"] is not None
            kinds["both" if plot and people else "plot" if plot else "people"] += 1
print(
    f"Usable links (after the series and sequel-like guards): {sum(kinds.values())}"
    f" = {kinds['plot']} plot only + {kinds['people']} people only"
    f" + {kinds['both']} both"
)
degree = sorted(len(n) for n in graph["links"].values())
print(f"Links per film: median {statistics.median(degree)}, max {degree[-1]}")

rng = random.Random(2026)
ids = list(films)
pairs = [tuple(rng.sample(ids, 2)) for _ in range(SAMPLE)]
started = time.monotonic()
best = [(c[0] if (c := find_chains(graph, a, b, k=1)) else None) for a, b in pairs]
elapsed = time.monotonic() - started

tiers = Counter(c["fallbacks"] if c else None for c in best)
print(f"\n{SAMPLE} random pairs (seed 2026), {elapsed / SAMPLE * 1000:.0f} ms each:")
print(f"  chained with plot links only: {tiers[0] / SAMPLE:.1%}")
print(f"  need 1 fallback (people) link: {tiers[1] / SAMPLE:.1%}")
print(f"  need 2 fallback links: {tiers[2] / SAMPLE:.1%}")
print(f"  no chain (or 3+ fallbacks): {tiers[None] / SAMPLE:.1%}")

found = [c for c in best if c]
print(
    f"  median vibe of the best chain: {statistics.median(c['vibe'] for c in found):.2f}"
)

middles = Counter(film_id for chain in found for film_id in chain["films"][1:4])
print(f"\n10 films used most often in the middle of those {len(found)} chains:")
for film_id, count in middles.most_common(10):
    film = films[film_id]
    share = count / len(found)
    print(f"  {count:>3} chains ({share:.0%})  {film['label']} ({film['year']})")
