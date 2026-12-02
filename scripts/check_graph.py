"""How well connected is the film graph, and do hubs dominate the chains?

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

from src.graph import build_graph, find_chains, has_chain
from src.vibe import embed_plots
from src.wikidata import fetch_top_films
from src.wikipedia import fetch_starring, title_from_url

films = fetch_top_films(200)
snapshot = embed_plots(films)
vectors = dict(zip(snapshot["ids"], snapshot["vectors"]))
starring = {f["id"]: fetch_starring(title_from_url(f["wikipedia_url"])) for f in films}
graph = build_graph(films, starring=starring, vectors=vectors)
ids = [f["id"] for f in films]
all_pairs = list(combinations(ids, 2))

links = sum(len(nb) for nb in graph["edges"].values()) // 2
usable = sum(len(nb) for nb in graph["usable"].values()) // 2
print(
    f"Links: {links}; usable in chains: {usable} "
    f"(bottom-10% cut at strength {graph['min_strength']:.2f}, plus sequel guard)"
)

reachable = sum(has_chain(graph, a, b) for a, b in all_pairs)
print(
    f"Film pairs with at least one chain: {reachable} of {len(all_pairs)} "
    f"({reachable / len(all_pairs):.1%})"
)

# The 5 people in the most films (same ranking as check_coverage.py).
film_count = Counter()
names = {}
for f in films:
    people = {
        p["id"]: p["name"] for key in ("directors", "cast", "writers") for p in f[key]
    }
    film_count.update(people.keys())
    names.update(people)
top_people = [pid for pid, _ in film_count.most_common(5)]

sample = random.Random(2026).sample(all_pairs, 500)
best = [c[0] for a, b in sample if (c := find_chains(graph, a, b, k=1))]
chain_links = [link for chain in best for link in chain["links"]]

print(f"\n500 random pairs (seed 2026): {len(best)} have a chain")
print(f"Share of their {len(chain_links)} links that go through each frequent person:")
for pid in top_people:
    through = sum(any(p["id"] == pid for p in link["people"]) for link in chain_links)
    print(f"  {names[pid]} ({film_count[pid]} films): {through / len(chain_links):.1%}")
print(
    f"Median vibe score of the best chain: {statistics.median(c['vibe'] for c in best):.2f}"
)

linkers = Counter(
    (p["name"], p["role"]) for link in chain_links for p in link["people"]
)
print("\n10 most common linking people in those chains:")
for (name, role), count in linkers.most_common(10):
    print(f"  {count:>3} links  {name} ({role})")
