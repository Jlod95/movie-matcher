"""How complete is Wikidata's film data? Prints coverage stats for the top films.

Uses the cached data/raw/wikidata/top_films_200.json (fetches it if missing).
Run from the project root:  .venv\\Scripts\\python scripts\\check_coverage.py
"""

import statistics
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.wikidata import fetch_top_films

films = fetch_top_films(200)
n = len(films)


def pct(count: int) -> str:
    return f"{count / n:.0%}"


print(f"Films: {n}")
print(f"  >=1 director: {pct(sum(len(f['directors']) >= 1 for f in films))}")
print(f"  >=5 cast:     {pct(sum(len(f['cast']) >= 5 for f in films))}")
print(f"  >=1 writer:   {pct(sum(len(f['writers']) >= 1 for f in films))}")
print(f"Median cast size: {statistics.median(len(f['cast']) for f in films)}")

# For each person, the films they're credited on (any role, counted once per film).
films_by_person = {}
names = {}
for f in films:
    people = f["directors"] + f["cast"] + f["writers"]
    for person in {p["id"]: p for p in people}.values():
        films_by_person.setdefault(person["id"], set()).add(f["id"])
        names[person["id"]] = person["name"]

linked_pairs = set()
for film_ids in films_by_person.values():
    linked_pairs.update(combinations(sorted(film_ids), 2))
print(
    f"\nFilm pairs sharing >=1 person: {len(linked_pairs)} "
    f"of {n * (n - 1) // 2} ({len(linked_pairs) / (n * (n - 1) / 2):.1%})"
)

print("Most frequent people:")
counts = Counter({pid: len(ids) for pid, ids in films_by_person.items()})
for pid, count in counts.most_common(5):
    print(f"  {names[pid]}: {count} films")

print("\nExamples:")
for f in films[:5]:
    directors = ", ".join(p["name"] for p in f["directors"]) or "-"
    cast = ", ".join(p["name"] for p in f["cast"][:5]) or "-"
    print(f"  {f['label']} ({f['year']})")
    print(f"    Directed by: {directors}")
    print(f"    Cast: {cast}")
