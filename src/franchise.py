"""Which films are sequels or prequels of each other, so a chain never shows
two of them (no Harry Potter film next to another, or to Fantastic Beasts,
anywhere in the chain). Films that merely share a studio, a shared universe
or a character's reboots are not a series: two Pixar films, Iron Man and
Black Panther, or Batman (1989) and Batman Begins may share a chain.

A film's series keys are:
  - its Wikidata series (P179) and media franchise (P8345), e.g. "Harry
    Potter", "Wizarding World" (Harry Potter and Fantastic Beasts) or
    "Despicable Me" (Minions), except groupings that aren't a story series
    (see NOT_SERIES_WORDS): studio catalogues and lists ("list of Pixar
    films", "BBC's 100 Greatest Films of the 21st Century"), shared universes
    and their sagas and phases ("Marvel Cinematic Universe", "The Infinity
    Saga"), and a character's films across reboots ("Batman in film");
  - one key per Wikidata "follows"/"followed by" pair (P155/P156) inside the
    catalogue, e.g. The Rescuers and The Rescuers Down Under. Pairs only, not
    chained: some films use P155 for release order (Best Picture winners);
  - a key per pair where one title is the other plus a sequel marker
    ("Toy Story 3", "Gladiator II", "Hostel: Part II", "Sherlock Holmes: A
    Game of Shadows"), linked to the latest same-titled film released before
    it, unless Wikidata puts the two in different series (a reboot: Spider-Man
    and Spider-Man: Homecoming). Remakes with the same title don't clash.
Two films clash if they share any key. The Wikidata parts are saved per
catalogue as franchises.json ({"franchises": {film id: [ids]}, "follows":
[[a, b], ...], "names": {id: name}}) by scripts/build_franchises.py (and
build_catalogue.py).
"""

import json
import re
from pathlib import Path

from src.daily import normalise, without_article

FILE_NAME = "franchises.json"

# Series and franchise names that group films that aren't sequels/prequels.
NOT_SERIES_WORDS = (
    "list of",
    "feature film",
    "greatest films",
    "universe",
    "saga",
    "phase",
    " in film",
)
NOT_SERIES_NAMES = {"disney renaissance", "family classics", "frontline"}


def is_not_series(name: str) -> bool:
    name = name.casefold()
    return name in NOT_SERIES_NAMES or any(w in name for w in NOT_SERIES_WORDS)


SEQUEL_MARKER = re.compile(r"^(.+?) (?:part )?(?:\d+|ii|iii|iv|v|vi|vii|two|three)$")


def title_stems(label: str) -> set[str]:
    """The film's own title, plus what it's a sequel of if it has a marker:
    'Toy Story 3' -> {'toy story 3', 'toy story'};
    'Sherlock Holmes: A Game of Shadows' -> {..., 'sherlock holmes'}."""
    stems = {without_article(normalise(label))}
    for sep in (":", " – ", " - "):
        if sep in label:
            stems.add(without_article(normalise(label.split(sep)[0])))
    for stem in sorted(stems):  # 'Terminator 2: Judgment Day' -> 'terminator'
        marked = SEQUEL_MARKER.match(stem)
        if marked:
            stems.add(without_article(marked.group(1)))
    return {s for s in stems if s}


def original(candidates: list[dict], year: int | None) -> dict | None:
    """Which same-titled film a sequel follows: the latest one released
    before it (Cinderella II, 2001 -> Cinderella 1950, not the 2015 remake)."""
    earlier = [c for c in candidates if year and c.get("year") and c["year"] < year]
    if earlier:
        return max(earlier, key=lambda c: c["year"])
    return None


def series_keys(
    films: list[dict], wikidata: dict | None = None
) -> dict[str, frozenset]:
    """{film id: its series keys (see the module docstring)}; films with
    none are left out. `wikidata` is franchises.json's content."""
    wikidata = wikidata or {}
    franchises, names = wikidata.get("franchises", {}), wikidata.get("names", {})
    story = {  # Wikidata series (P179)
        f["id"]: {s["id"] for s in f.get("series", []) if not is_not_series(s["name"])}
        for f in films
    }
    keys = {
        f["id"]: story[f["id"]]
        | {
            x
            for x in franchises.get(f["id"], [])
            if not is_not_series(names.get(x, ""))
        }
        for f in films
    }
    for a, b in wikidata.get("follows", []):
        if a in keys and b in keys:
            keys[a].add(f"follows:{a}|{b}")
            keys[b].add(f"follows:{a}|{b}")
    titled = [f for f in films if f["label"] != f["id"]]  # else the bare ID
    by_title: dict[str, list[dict]] = {}
    for f in titled:
        by_title.setdefault(without_article(normalise(f["label"])), []).append(f)
    for f in titled:
        own = without_article(normalise(f["label"]))
        for stem in title_stems(f["label"]) - {own}:
            base = original(by_title.get(stem, []), f.get("year"))
            # Wikidata knows better when it puts the two in different series:
            # Spider-Man (2002) and Spider-Man: Homecoming are a reboot.
            if base and not (
                story[f["id"]]
                and story[base["id"]]
                and story[f["id"]].isdisjoint(story[base["id"]])
            ):
                key = "title:" + "|".join(sorted((f["id"], base["id"])))
                keys[f["id"]].add(key)
                keys[base["id"]].add(key)
    return {f: frozenset(k) for f, k in keys.items() if k}


FRANCHISE_QUERY = """
SELECT ?film ?franchise ?franchiseLabel WHERE {{
  VALUES ?film {{ {film_ids} }}
  ?film wdt:P8345 ?franchise .
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
"""
FOLLOWS_QUERY = """
SELECT ?film ?other WHERE {{
  VALUES ?film {{ {film_ids} }}
  ?film wdt:P155|wdt:P156 ?other .
}}
"""


def fetch_wikidata(film_ids: list[str], batch: int = 500) -> dict:
    """{"franchises": {film id: [franchise ids]}, "follows": [[a, b], ...]
    (both films in `film_ids`), "names": {franchise id: name}}, from the
    Wikidata query service (read only)."""
    from src.wikidata import _qid, _sparql

    wanted = set(film_ids)
    franchises: dict[str, set[str]] = {}
    follows, names = set(), {}
    for i in range(0, len(film_ids), batch):
        values = " ".join(f"wd:{f}" for f in film_ids[i : i + batch])
        for row in _sparql(FRANCHISE_QUERY.format(film_ids=values))["results"][
            "bindings"
        ]:
            film, franchise = (
                _qid(row["film"]["value"]),
                _qid(row["franchise"]["value"]),
            )
            franchises.setdefault(film, set()).add(franchise)
            names[franchise] = row.get("franchiseLabel", {}).get("value", franchise)
        for row in _sparql(FOLLOWS_QUERY.format(film_ids=values))["results"][
            "bindings"
        ]:
            a, b = _qid(row["film"]["value"]), _qid(row["other"]["value"])
            if b in wanted and a != b:
                follows.add(tuple(sorted((a, b))))
    return {
        "franchises": {f: sorted(v) for f, v in sorted(franchises.items())},
        "follows": [list(pair) for pair in sorted(follows)],
        "names": dict(sorted(names.items())),
    }


def save_franchises(catalogue: Path) -> dict:
    films = json.loads((catalogue / "films.json").read_text(encoding="utf-8"))["films"]
    data = fetch_wikidata([f["id"] for f in films])
    (catalogue / FILE_NAME).write_text(
        json.dumps(data, indent=0, ensure_ascii=False), encoding="utf-8"
    )
    return data


def load_franchises(catalogue: Path) -> dict:
    """franchises.json's content; empty if the catalogue has none."""
    try:
        return json.loads((catalogue / FILE_NAME).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
