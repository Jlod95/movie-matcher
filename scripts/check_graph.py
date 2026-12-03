"""How well connected is the film graph, and do hub films dominate the chains?

Run from the project root:  .venv\\Scripts\\python scripts\\check_graph.py
Uses only cached data.
"""

import random
import statistics
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph import build_graph, chain_tier, find_chains
from src.vibe import embed_plots
from src.wikidata import fetch_top_films
from src.wikipedia import fetch_starring, title_from_url

films = fetch_top_films(200)
snapshot = embed_plots(films)
vectors = dict(zip(snapshot["ids"], snapshot["vectors"]))
starring = {f["id"]: fetch_starring(title_from_url(f["wikipedia_url"])) for f in films}
graph = build_graph(films, starring=starring, vectors=vectors)
by_id = {f["id"]: f for f in films}
all_pairs = list(combinations([f["id"] for f in films], 2))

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

tiers = Counter(chain_tier(graph, a, b) for a, b in all_pairs)
n = len(all_pairs)
print(f"\nAll {n} film pairs:")
print(f"  chained with plot links only: {tiers[0] / n:.1%}")
print(f"  need 1 fallback (people) link: {tiers[1] / n:.1%}")
print(f"  need 2 fallback links: {tiers[2] / n:.1%}")
print(f"  no chain (or 3+ fallbacks): {tiers[None] / n:.1%}")

sample = random.Random(2026).sample(all_pairs, 500)
best = [c[0] for a, b in sample if (c := find_chains(graph, a, b, k=1))]
print(f"\n500 random pairs (seed 2026): {len(best)} have a chain")
print(
    f"  median vibe of the best chain: {statistics.median(c['vibe'] for c in best):.2f}"
)

middles = Counter(film_id for chain in best for film_id in chain["films"][1:4])
print(f"\n10 films used most often in the middle of those {len(best)} chains:")
for film_id, count in middles.most_common(10):
    film = by_id[film_id]
    share = count / len(best)
    print(f"  {count:>3} chains ({share:.0%})  {film['label']} ({film['year']})")
