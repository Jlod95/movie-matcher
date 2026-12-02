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

# A film's P31 must be one of these. Toy Story, Frozen etc. are tagged only
# "animated film", so plain "film" alone missed every animated feature.
# Chosen by counting which film subclasses popular items (>25 sitelinks) use.
FILM_CLASSES = {
    "Q11424": "film",
    "Q202866": "animated film",
    "Q20650540": "anime film",
    "Q29168811": "animated feature film",
    "Q104840802": "film remake",
    "Q118189123": "animated film reboot",
    "Q127402430": "film in two parts",
}
# ...and must not also be one of these (cartoon shorts are often tagged both
# "animated film" and "short film").
EXCLUDED_CLASSES = {
    "Q24862": "short film",
    "Q17517379": "animated short film",
    "Q506240": "television film",
    "Q98807719": "animated television film",
    "Q1261214": "television special",
    "Q24856": "film series",
    "Q21191270": "television series episode",
    "Q18011172": "film project",
}

# Run once per film class. Checking the excluded classes in here as well took
# it from ~30 s to past the 60 s timeout, so that's a separate query below.
TOP_FILMS_QUERY = """
SELECT DISTINCT ?film ?filmLabel ?article ?sitelinks WHERE {{
  hint:Query hint:optimizer "None" .
  ?film wdt:P31 wd:{film_class} .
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

# Which of the given films are also tagged with an excluded class.
EXCLUDED_QUERY = """
SELECT DISTINCT ?film WHERE {{
  VALUES ?film {{ {film_ids} }}
  VALUES ?excluded {{ {excluded_classes} }}
  ?film wdt:P31 ?excluded .
}}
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
  UNION {{ ?film wdt:P179 ?value . BIND("series" AS ?prop) }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,mul". }}
}}
"""


# Which of the given P179 "series" are real film series: an instance of film
# series (Q24856) or a subclass of it. P179 also holds lists and catalogues
# ("list of Pixar films", "BBC's 100 Greatest Films..."), which aren't.
FILM_SERIES_QUERY = """
SELECT DISTINCT ?series WHERE {{
  VALUES ?series {{ {series_ids} }}
  ?series wdt:P31/wdt:P279* wd:Q24856 .
}}
"""
# Studio catalogues that Wikidata types as "animated film series" but that are
# not series in the sequel sense (Bambi and The Lion King aren't sequels).
NOT_FILM_SERIES = {
    "Q56070713": "Walt Disney Animation Studios feature film",
    "Q26196748": "DreamWorks Animation feature films",
    "Q104830727": "Studio Ghibli Feature Films",
}


class WikidataError(RuntimeError):
    """Raised when the Wikidata query service returns something unexpected."""


def fetch_top_films(limit: int = 200) -> list[dict]:
    """Return the `limit` films with the most sitelinks that have an English
    Wikipedia article.

    Each film: {id, label, year, directors, cast, writers, genres, series,
    wikipedia_url}, where people and genres are lists of {id, name} and series
    (P179) are {id, name, film_series}. Reads
    data/raw/wikidata/top_films_{limit}.json if it exists; otherwise runs the
    SPARQL queries and saves the raw responses there first (details batches
    merged into one result).
    """
    cache_file = CACHE_DIR / f"top_films_{limit}.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        if "film_series" not in raw:  # cache from before the film-series check
            raw["film_series"] = _fetch_film_series(raw["details"])
            _save(cache_file, raw)
        return _parse(raw)

    # Candidates: the top 2 x limit of each class (spare room for exclusions),
    # merged so a film found under two classes appears once.
    rows = {}
    for film_class in FILM_CLASSES:
        result = _sparql(
            TOP_FILMS_QUERY.format(
                film_class=film_class, limit=2 * limit, min_sitelinks=MIN_SITELINKS
            )
        )
        for row in result["results"]["bindings"]:
            rows[_qid(row["film"]["value"])] = row

    excluded = set()
    candidate_ids = [f"wd:{qid}" for qid in rows]
    for i in range(0, len(candidate_ids), 100):
        result = _sparql(
            EXCLUDED_QUERY.format(
                film_ids=" ".join(candidate_ids[i : i + 100]),
                excluded_classes=" ".join(f"wd:{qid}" for qid in EXCLUDED_CLASSES),
            )
        )
        excluded |= {_qid(r["film"]["value"]) for r in result["results"]["bindings"]}

    kept = [row for qid, row in rows.items() if qid not in excluded]
    ranked = sorted(kept, key=lambda r: -int(r["sitelinks"]["value"]))
    top = {"results": {"bindings": ranked[:limit]}}

    film_ids = [
        "wd:" + _qid(row["film"]["value"]) for row in top["results"]["bindings"]
    ]
    details = {"results": {"bindings": []}}
    for i in range(0, len(film_ids), DETAILS_BATCH_SIZE):
        batch = " ".join(film_ids[i : i + DETAILS_BATCH_SIZE])
        result = _sparql(DETAILS_QUERY.format(film_ids=batch))
        details["results"]["bindings"].extend(result["results"]["bindings"])
    raw = {
        "top_films": top,
        "details": details,
        "film_series": _fetch_film_series(details),
    }
    _save(cache_file, raw)
    return _parse(raw)


def _fetch_film_series(details: dict) -> dict:
    """Run FILM_SERIES_QUERY over every series the films belong to."""
    series_ids = sorted(
        {
            "wd:" + _qid(row["value"]["value"])
            for row in details["results"]["bindings"]
            if row["prop"]["value"] == "series"
        }
    )
    if not series_ids:
        return {"results": {"bindings": []}}
    return _sparql(FILM_SERIES_QUERY.format(series_ids=" ".join(series_ids)))


def _save(cache_file: Path, raw: dict) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)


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
            "series": [],
            "wikipedia_url": row["article"]["value"],
            "sitelinks": int(row["sitelinks"]["value"]),
        }

    film_series = {
        _qid(row["series"]["value"])
        for row in raw.get("film_series", {}).get("results", {}).get("bindings", [])
    } - set(NOT_FILM_SERIES)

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
        if prop == "series":
            person["film_series"] = person_id in film_series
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
