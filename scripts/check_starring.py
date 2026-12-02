"""Does Wikipedia's infobox "Starring" list fill the gap in Wikidata's cast order?

Fetches the starring list for each of the 200 cached Wikidata films (cached in
data/raw/wikipedia/ after the first run) and compares it with the Wikidata cast.
Run from the project root:  .venv\\Scripts\\python scripts\\check_starring.py
"""

import statistics
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.wikidata import fetch_top_films
from src.wikipedia import WikipediaError, fetch_starring


def title_from_url(url: str) -> str:
    return unquote(url.rsplit("/wiki/", 1)[1]).replace("_", " ")


def normalise(name: str) -> str:
    """Case-, accent- and spacing-insensitive form for comparing names."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(plain.casefold().split())


films = fetch_top_films(200)
starring, failed = {}, []
for f in films:
    try:
        starring[f["id"]] = fetch_starring(title_from_url(f["wikipedia_url"]))
    except WikipediaError as e:
        failed.append((f["label"], str(e)[:100]))

n = len(starring)
with_list = [f for f in films if starring.get(f["id"])]
print(f"Films checked: {n} (fetch errors: {len(failed)})")
for label, error in failed:
    print(f"  {label}: {error}")
print(f"Non-empty starring list: {len(with_list) / n:.0%}")
print(
    f"Median list length: {statistics.median(len(starring[f['id']]) for f in with_list)}"
)

first_matches = [
    f
    for f in with_list
    if normalise(starring[f["id"]][0]) in {normalise(p["name"]) for p in f["cast"]}
]
print(
    f"First starring name found in Wikidata cast: "
    f"{len(first_matches) / len(with_list):.0%} of films with a list"
)
for f in with_list:
    if f not in first_matches:
        print(f"  no match: {f['label']}: {starring[f['id']][0]!r}")

marvel = next(f for f in films if any(p["name"] == "Stan Lee" for p in f["cast"]))
gump = next(f for f in films if f["label"] == "Forrest Gump")
examples = [gump, marvel] + [f for f in films if f not in (gump, marvel)][:3]

print("\nExamples:")
for f in examples:
    print(f"  {f['label']} ({f['year']})")
    print(f"    Wikipedia starring: {', '.join(starring.get(f['id'], [])) or '-'}")
    wd_cast = ", ".join(p["name"] for p in f["cast"][:5])
    print(f"    Wikidata cast (first 5 of {len(f['cast'])}): {wd_cast}")
