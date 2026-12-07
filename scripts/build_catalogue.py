"""Build a bigger film catalogue: Wikidata films, Wikipedia starring lists and
plots, and plot vectors. Resumable: every step's results are cached on disk, so
rerunning after a crash or Ctrl+C skips finished work.

Run from the project root:
    .venv\\Scripts\\python scripts\\build_catalogue.py --limit 5000

Writes data/derived/catalogue_<limit>/ (films.json, vibe.npz, summary.json).
Caches: data/raw/catalogue/ (Wikidata queries, plot vectors) and the shared
data/raw/wikipedia/ cache. Log: data/raw/catalogue_build.log.
Never touches the web app's data (data/derived/films.json and vibe.npz).
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import wikidata
from src.explain import trim_words
from src.franchise import save_franchises
from src.graph import build_links
from src.popularity import save_popularity
from src.vibe import (
    chunk_words,
    fastembed_embedder,
    mean_centre,
    plots_hash,
    save_snapshot,
)
from src.wikipedia import WikipediaError, fetch_plot, fetch_starring, title_from_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "catalogue"
LOG_PATH = PROJECT_ROOT / "data" / "raw" / "catalogue_build.log"
PROGRESS_EVERY = 100
EXCLUDED_BATCH_SIZE = 100
SERIES_BATCH_SIZE = 100
SPARQL_ATTEMPTS = 4

# Films are ranked by sitelinks. Ranking every film in one query times out, so
# candidates are fetched one sitelinks band at a time, highest first, until
# there are enough. (low, high): low <= sitelinks < high; None = no upper bound.
BANDS = [
    (100, None),
    (70, 100),
    (50, 70),
    (40, 50),
    (33, 40),
    (28, 33),
    (24, 28),
    (21, 24),
    (18, 21),
    (16, 18),
    (14, 16),
    (12, 14),
    (10, 12),
]

BAND_QUERY = """
SELECT DISTINCT ?film ?filmLabel ?article ?sitelinks WHERE {{
  hint:Query hint:optimizer "None" .
  ?film wdt:P31 wd:{film_class} .
  ?film wikibase:sitelinks ?sitelinks .
  FILTER(?sitelinks >= {low}{upper})
  ?article schema:about ?film ;
           schema:isPartOf <https://en.wikipedia.org/> .
  OPTIONAL {{ ?film rdfs:label ?enLabel . FILTER(LANG(?enLabel) = "en") }}
  OPTIONAL {{ ?film rdfs:label ?mulLabel . FILTER(LANG(?mulLabel) = "mul") }}
  BIND(COALESCE(?enLabel, ?mulLabel) AS ?filmLabel)
}}
"""

log = logging.getLogger("catalogue")


def setup_logging() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()  # root, so src.polite's retry warnings are logged too
    root.setLevel(logging.INFO)
    to_file = logging.FileHandler(LOG_PATH, encoding="utf-8")
    to_file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    to_screen = logging.StreamHandler(sys.stdout)
    to_screen.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    root.addHandler(to_file)
    root.addHandler(to_screen)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # no line per request


def cached(path: Path, fetch, *args):
    """Load JSON from `path`, or call fetch(*args) and save its result there first."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = fetch(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)  # only complete files ever appear under the real name
    return result


def sparql(query: str, attempts: int = SPARQL_ATTEMPTS) -> list[dict]:
    """Run a query; retry slow-reply timeouts and cut-off responses."""
    for attempt in range(1, attempts + 1):
        try:
            return wikidata._sparql(query)["results"]["bindings"]
        except (wikidata.WikidataError, httpx.TransportError) as error:
            if attempt == attempts:
                raise
            wait = 30 * attempt
            log.warning("Wikidata query failed (%s); retrying in %d s", error, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def qid(row: dict, key: str = "film") -> str:
    return wikidata._qid(row[key]["value"])


def fetch_band(low: int, high: int | None) -> dict:
    rows = {}
    for film_class in wikidata.FILM_CLASSES:
        upper = f" && ?sitelinks < {high}" if high else ""
        query = BAND_QUERY.format(film_class=film_class, low=low, upper=upper)
        for row in sparql(query):
            rows[qid(row)] = row
    ids = list(rows)
    excluded = set()
    for i in range(0, len(ids), EXCLUDED_BATCH_SIZE):
        batch = " ".join(f"wd:{x}" for x in ids[i : i + EXCLUDED_BATCH_SIZE])
        classes = " ".join(f"wd:{x}" for x in wikidata.EXCLUDED_CLASSES)
        query = wikidata.EXCLUDED_QUERY.format(film_ids=batch, excluded_classes=classes)
        excluded |= {qid(row) for row in sparql(query)}
    return {"rows": list(rows.values()), "excluded": sorted(excluded)}


def top_films(limit: int) -> list[dict]:
    """The `limit` films with the most sitelinks, as Wikidata result rows."""
    rows, excluded = {}, set()
    for low, high in BANDS:
        name = f"band_{low}_{high or 'up'}.json"
        band = cached(RAW_DIR / "wikidata" / name, fetch_band, low, high)
        for row in band["rows"]:
            rows.setdefault(qid(row), row)
        excluded |= set(band["excluded"])
        kept = len(rows.keys() - excluded)
        log.info("Wikidata: sitelinks >= %d gives %d films", low, kept)
        if kept >= limit:
            break
    else:
        log.warning("Ran out of sitelinks bands: only %d films", kept)
    ranked = sorted(
        (row for film_id, row in rows.items() if film_id not in excluded),
        key=lambda row: (-int(row["sitelinks"]["value"]), int(qid(row)[1:])),
    )
    return ranked[:limit]


def fetch_batch(template: str, key: str, batch: list[str]) -> dict:
    return {"ids": batch, "rows": batch_rows(template, key, batch)}


def batch_rows(template: str, key: str, batch: list[str]) -> list[dict]:
    """Rows for `batch`. If Wikidata keeps cutting the reply off (a batch with
    huge cast lists can run past its time limit), split the batch in half."""
    query = template.format(**{key: " ".join(f"wd:{x}" for x in batch)})
    if len(batch) == 1:
        return sparql(query)
    try:
        return sparql(query, attempts=2)
    except (wikidata.WikidataError, httpx.TransportError) as error:
        half = len(batch) // 2
        log.warning("Splitting a batch of %d after: %s", len(batch), error)
        return batch_rows(template, key, batch[:half]) + batch_rows(
            template, key, batch[half:]
        )


def batched_query(kind: str, ids: list[str], size: int, template: str, key: str):
    """Run `template` over `ids` in batches, caching each batch (keyed by its ids)."""
    bindings = []
    batches = range(0, len(ids), size)
    for number, start in enumerate(batches, 1):
        batch = ids[start : start + size]
        path = RAW_DIR / "wikidata" / kind / f"{number:04d}.json"
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored["ids"] != batch:  # the film list changed: refetch
                path.unlink()
        result = cached(path, fetch_batch, template, key, batch)
        bindings.extend(result["rows"])
        if number % 20 == 0 or number == len(batches):
            log.info("Wikidata %s: batch %d of %d", kind, number, len(batches))
    return {"results": {"bindings": bindings}}


def wikidata_films(limit: int) -> list[dict]:
    top = top_films(limit)
    ids = [qid(row) for row in top]
    details = batched_query(
        "details", ids, wikidata.DETAILS_BATCH_SIZE, wikidata.DETAILS_QUERY, "film_ids"
    )
    series_ids = sorted(
        {
            qid(row, "value")
            for row in details["results"]["bindings"]
            if row["prop"]["value"] == "series"
        }
    )
    film_series = batched_query(
        "series",
        series_ids,
        SERIES_BATCH_SIZE,
        wikidata.FILM_SERIES_QUERY,
        "series_ids",
    )
    raw = {"top_films": {"results": {"bindings": top}}, "details": details}
    raw["film_series"] = film_series
    return wikidata._parse(raw)


def progress(stage: str, done: int, total: int, started: float) -> None:
    elapsed = time.monotonic() - started
    eta = elapsed / done * (total - done) if done else 0
    log.info(
        "%s: %d / %d films (%.0f%%), %s elapsed, ETA %s",
        stage,
        done,
        total,
        100 * done / total,
        clock(elapsed),
        clock(eta),
    )


def clock(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def wikipedia_text(films: list[dict]) -> tuple[dict, dict]:
    """Starring list and plot for every film (cached per film by src.wikipedia)."""
    starring, plots, started = {}, {}, time.monotonic()
    for n, film in enumerate(films, 1):
        title = title_from_url(film["wikipedia_url"])
        for name, fetch, store, empty in (
            ("starring", fetch_starring, starring, []),
            ("plot", fetch_plot, plots, ""),
        ):
            try:
                store[film["id"]] = fetch(title)
            except (WikipediaError, httpx.HTTPError, KeyError) as error:
                log.warning("No %s for %s (%s): %s", name, film["id"], title, error)
                store[film["id"]] = empty
        if n % PROGRESS_EVERY == 0 or n == len(films):
            progress("Wikipedia", n, len(films), started)
    return starring, plots


def plot_vectors(films: list[dict], plots: dict) -> tuple[list[str], np.ndarray]:
    """Un-centred unit plot vector per film, cached in data/raw/catalogue/vectors/."""
    vector_dir = RAW_DIR / "vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)
    with_plot = [f["id"] for f in films if chunk_words(plots[f["id"]])]
    vectors, embed, started = {}, None, time.monotonic()
    for start in range(0, len(with_plot), PROGRESS_EVERY):
        group = with_plot[start : start + PROGRESS_EVERY]
        todo = []
        for film_id in group:
            path = vector_dir / f"{film_id}.npz"
            key = plots_hash({film_id: plots[film_id]})  # plot text + model settings
            if path.exists():
                with np.load(path) as data:
                    if str(data["hash"]) == key:
                        vectors[film_id] = data["vector"]
                        continue
            todo.append((film_id, key))
        if todo:
            embed = embed or fastembed_embedder()
            chunks, owner = [], []
            for film_id, _ in todo:
                film_chunks = chunk_words(plots[film_id])
                chunks.extend(film_chunks)
                owner.extend([film_id] * len(film_chunks))
            chunk_vectors = np.asarray(embed(chunks), dtype=np.float32)
            owner = np.array(owner)
            for film_id, key in todo:
                vector = chunk_vectors[owner == film_id].mean(axis=0)
                vector /= np.linalg.norm(vector) or 1
                np.savez(vector_dir / f"{film_id}.npz", vector=vector, hash=key)
                vectors[film_id] = vector
        progress("Embedding", start + len(group), len(with_plot), started)
    return with_plot, np.stack([vectors[i] for i in with_plot])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, default=5000, help="number of films")
    limit = parser.parse_args().limit
    out_dir = PROJECT_ROOT / "data" / "derived" / f"catalogue_{limit}"

    setup_logging()
    started = time.monotonic()
    log.info("Building a %d-film catalogue into %s", limit, out_dir)

    films = wikidata_films(limit)
    log.info("Wikidata: %d films with details", len(films))
    starring, plots = wikipedia_text(films)
    ids, raw = plot_vectors(films, plots)
    centred, mean = mean_centre(raw)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_snapshot(
        out_dir / "vibe.npz",
        ids,
        centred,
        None,  # raw vectors stay in the per-film cache; the app doesn't need them
        mean,
        plots_hash({i: plots[i] for i in ids}),
    )
    (out_dir / "films.json").write_text(
        json.dumps({"films": films, "starring": starring}, ensure_ascii=False),
        encoding="utf-8",
    )

    n = len(films)
    summary = {
        "films": n,
        "with_director": sum(bool(f["directors"]) for f in films) / n,
        "with_5_plus_cast": sum(len(f["cast"]) >= 5 for f in films) / n,
        "with_starring_list": sum(bool(starring[f["id"]]) for f in films) / n,
        "with_plot": len(ids) / n,
        "lowest_sitelinks": min(f["sitelinks"] for f in films),
        "seconds": round(time.monotonic() - started),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    build_links(out_dir)  # top-10 vibe neighbours + people links, for the app
    trimmed = {f["id"]: trim_words(plots[f["id"]]) for f in films}  # for /explain
    (out_dir / "plots.json").write_text(
        json.dumps(trimmed, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    save_popularity(out_dir)  # log(sitelinks) 0-1, for the chain search
    save_franchises(out_dir)  # Wikidata media franchises: one film per series
    log.info("Done: %d films in %s", n, out_dir)
    for label, key in [
        ("director", "with_director"),
        ("5+ cast", "with_5_plus_cast"),
        ("starring list", "with_starring_list"),
        ("plot", "with_plot"),
    ]:
        log.info("  with %-14s %5.1f%%", label + ":", 100 * summary[key])
    log.info("  lowest sitelinks: %d", summary["lowest_sitelinks"])
    log.info("  total time: %s", clock(summary["seconds"]))


if __name__ == "__main__":
    main()
