"""Fetch the most popular films from Wikidata, caching the raw JSON on disk.

Popularity = number of Wikipedia/Wikimedia sitelinks (how many language
editions have an article about the film).
"""

import json
from pathlib import Path

import httpx

SPARQL_URL = "https://query.wikidata.org/sparql"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "wikidata"
USER_AGENT = "movie-matcher/0.1 (https://github.com/Jlod95; portfolio project) httpx"
TIMEOUT = httpx.Timeout(10.0, read=60.0)
DETAILS_BATCH_SIZE = 25

# Names: many items now keep their name only in the language-neutral "mul"
# label (e.g. Christopher Nolan, Forrest Gump), so read "en" and fall back to it.

# Ranking all ~300k films times out on the public endpoint, so only films with
# more sitelinks than this are ranked. For limit=200 the 200th film has ~67.
MIN_SITELINKS = 50

TOP_FILMS_QUERY = """
SELECT ?film ?filmLabel ?article ?sitelinks WHERE {{
  hint:Query hint:optimizer "None" .
  ?film wdt:P31 wd:Q11424 .
  ?film wikibase:sitelinks ?sitelinks .
  FILTER(?sitelinks > {min_sitelinks})
  ?article schema:about ?film ;
           schema:isPartOf <https://en.wikipedia.org/> .
  OPTIONAL {{ ?film rdfs:label ?enLabel . FILTER(LANG(?enLabel) = "en") }}
  OPTIONAL {{ ?film rdfs:label ?mulLabel . FILTER(LANG(?mulLabel) = "mul") }}
  BIND(COALESCE(?enLabel, ?mulLabel) AS ?filmLabel)
}}
ORDER BY DESC(?sitelinks)
LIMIT {limit}
"""

# One row per (film, property, value). Voice actors (P725) count as cast.
# Run in batches: all 200 films at once got cut off mid-response.
# UNION keeps the properties apart so the result doesn't multiply
# directors x cast x writers.
DETAILS_QUERY = """
SELECT ?film ?prop ?value ?valueLabel ?ordinal WHERE {{
  VALUES ?film {{ {film_ids} }}
  {{ ?film wdt:P577 ?value . BIND("date" AS ?prop) }}
  UNION {{ ?film wdt:P57 ?value . BIND("directors" AS ?prop) }}
  UNION {{ ?film wdt:P58 ?value . BIND("writers" AS ?prop) }}
  UNION {{
    ?film p:P161 ?statement .
    ?statement ps:P161 ?value .
    OPTIONAL {{ ?statement pq:P1545 ?ordinal . }}
    BIND("cast" AS ?prop)
  }}
  UNION {{ ?film wdt:P725 ?value . BIND("cast" AS ?prop) }}
  UNION {{ ?film wdt:P136 ?value . BIND("genres" AS ?prop) }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
}}
"""


class WikidataError(RuntimeError):
    """Raised when the Wikidata query service returns something unexpected."""


def fetch_top_films(limit: int = 200) -> list[dict]:
    """Return the `limit` films with the most sitelinks that have an English
    Wikipedia article.

    Each film: {id, label, year, directors, cast, writers, genres, wikipedia_url},
    where people and genres are lists of {id, name}. Reads
    data/raw/wikidata/top_films_{limit}.json if it exists; otherwise runs the
    SPARQL queries and saves the raw responses there first (details batches
    merged into one result).
    """
    cache_file = CACHE_DIR / f"top_films_{limit}.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        return _parse(raw)

    top = _sparql(TOP_FILMS_QUERY.format(limit=limit, min_sitelinks=MIN_SITELINKS))
    film_ids = [
        "wd:" + _qid(row["film"]["value"]) for row in top["results"]["bindings"]
    ]
    details = {"results": {"bindings": []}}
    for i in range(0, len(film_ids), DETAILS_BATCH_SIZE):
        batch = " ".join(film_ids[i : i + DETAILS_BATCH_SIZE])
        result = _sparql(DETAILS_QUERY.format(film_ids=batch))
        details["results"]["bindings"].extend(result["results"]["bindings"])
    raw = {"top_films": top, "details": details}

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)
    return _parse(raw)


def _sparql(query: str) -> dict:
    response = httpx.get(
        SPARQL_URL,
        params={"query": query, "format": "json"},
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
        timeout=TIMEOUT,
    )
    if response.status_code != 200:
        raise WikidataError(
            f"Wikidata query service returned {response.status_code}: "
            f"{response.text[:200]}"
        )
    try:
        return response.json()
    except ValueError as e:  # the service can time out after starting a 200 reply
        raise WikidataError(f"Wikidata returned incomplete JSON: {e}") from e


def _qid(uri: str) -> str:
    """'http://www.wikidata.org/entity/Q83495' -> 'Q83495'"""
    return uri.rsplit("/", 1)[-1]


def _parse(raw: dict) -> list[dict]:
    films = {}
    for row in raw["top_films"]["results"]["bindings"]:
        film_id = _qid(row["film"]["value"])
        films[film_id] = {
            "id": film_id,
            "label": row.get("filmLabel", {}).get("value", film_id),
            "year": None,
            "directors": [],
            "cast": [],
            "writers": [],
            "genres": [],
            "wikipedia_url": row["article"]["value"],
            "sitelinks": int(row["sitelinks"]["value"]),
        }

    cast_order = {}  # (film_id, person_id) -> billing position, if Wikidata has one
    rows = raw["details"]["results"]["bindings"] if raw["details"] else []
    for row in rows:
        film = films[_qid(row["film"]["value"])]
        prop = row["prop"]["value"]
        if prop == "date":
            year = int(row["value"]["value"][:4])
            film["year"] = year if film["year"] is None else min(film["year"], year)
            continue
        person_id = _qid(row["value"]["value"])
        name = row.get("valueLabel", {}).get("value", person_id)
        person = {"id": person_id, "name": name}
        if person not in film[prop]:
            film[prop].append(person)
        if prop == "cast" and "ordinal" in row:
            try:
                cast_order[film["id"], person["id"]] = int(row["ordinal"]["value"])
            except ValueError:
                pass

    # Billed actors first (by position), then the rest in the order received.
    for film in films.values():
        film["cast"].sort(
            key=lambda p: cast_order.get((film["id"], p["id"]), float("inf"))
        )
    return list(films.values())
