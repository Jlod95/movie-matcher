"""How well known each film is, 0 (least) to 1 (most), for the chain search.

Popularity = log(sitelinks), scaled to 0-1 across the catalogue: sitelinks
are how many Wikipedia/Wikimedia language editions have a page on the film.
The log keeps a 300-language blockbuster from dwarfing a 60-language classic:
going from 60 to 120 counts as much as from 150 to 300.

Saved per catalogue as popularity.json ({film id: score}, 4 decimals) by
scripts/build_popularity.py (and build_catalogue.py).
"""

import json
import math
from pathlib import Path

FILE_NAME = "popularity.json"


def popularity_scores(films: list[dict]) -> dict[str, float]:
    logs = {f["id"]: math.log(max(f.get("sitelinks") or 1, 1)) for f in films}
    low, high = min(logs.values()), max(logs.values())
    span = high - low or 1.0
    return {film_id: round((x - low) / span, 4) for film_id, x in sorted(logs.items())}


def save_popularity(catalogue: Path) -> dict[str, float]:
    films = json.loads((catalogue / "films.json").read_text(encoding="utf-8"))["films"]
    scores = popularity_scores(films)
    (catalogue / FILE_NAME).write_text(json.dumps(scores, indent=0), encoding="utf-8")
    return scores


def load_popularity(catalogue: Path) -> dict[str, float]:
    """{film id: 0-1}; empty if the catalogue has no popularity.json."""
    try:
        return json.loads((catalogue / FILE_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
