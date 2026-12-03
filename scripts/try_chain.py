"""Find the best 5-film chains between two films and show what links them.

Run from the project root:
    .venv\\Scripts\\python scripts\\try_chain.py "Toy Story" "The Godfather"
Uses the 5,000-film catalogue and its precomputed links (no network).
"""

import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app import CATALOGUE_DIR
from src.graph import find_chains, load_graph


def find_film(films: list[dict], name: str) -> dict:
    """Exact title match; if several films share it, the most famous one."""
    matches = [f for f in films if f["label"].casefold() == name.casefold()]
    if matches:
        best = max(matches, key=lambda f: f["sitelinks"])
        if len(matches) > 1:
            others = ", ".join(f"{f['label']} ({f['year']})" for f in matches)
            print(f"{name!r} matches {others}; using {best['year']}.")
        return best
    close = difflib.get_close_matches(name, [f["label"] for f in films], n=5)
    sys.exit(
        f"{name!r} is not in the catalogue. Close matches: {', '.join(close) or 'none'}"
    )


if len(sys.argv) != 3:
    sys.exit('Usage: try_chain.py "<film A>" "<film B>"')

graph = load_graph(CATALOGUE_DIR)
films = list(graph["films"].values())
start, end = find_film(films, sys.argv[1]), find_film(films, sys.argv[2])


def describe(film: dict) -> str:
    stars = graph["starring"].get(film["id"]) or [p["name"] for p in film["cast"]]
    starring = ", ".join(stars[:3]) or "no starring list"
    return f"{film['label']} ({film['year']})  [{starring}]"


def label(link: dict) -> str:
    """'vibe match 0.xx (plot 0.xx, genre 0.xx)', 'shared: names', or both."""
    parts = []
    if link["match"] is not None:
        parts.append(
            f"vibe match {link['match']:.2f} (plot {link['plot_similarity']:.2f},"
            f" genre {link['genre_overlap']:.2f})"
        )
    if link["people"] is not None:
        names = ", ".join(
            f"{p['name']} ({p['role']}, x{p['role_weight']:g})"
            for p in link["people"]["people"]
        )
        parts.append(f"shared: {names}")
    return "; ".join(parts)


chains = find_chains(graph, start["id"], end["id"], k=3)
print(
    f"{start['label']} -> {end['label']}: links are vibe matches (each film in "
    "the other's top 10 by plot + genre), with shared directors, writers or "
    "stars as fallback. 3 chains, no middle film shared."
)
if not chains:
    print("No 5-film chain with at most 2 fallback links.")

for number, chain in enumerate(chains, 1):
    ideal = ", ".join(f"{s:.2f}" for s in chain["ideal_similarity"])
    print(
        f"\nChain {number}: vibe {chain['vibe']:.2f} "
        f"(middle films vs ideal points: {ideal}), "
        f"{chain['fallbacks']} fallback link(s)"
    )
    for i, film_id in enumerate(chain["films"]):
        print(f"  {describe(graph['films'][film_id])}")
        if i < len(chain["links"]):
            print(f"      | {label(chain['links'][i])}")
