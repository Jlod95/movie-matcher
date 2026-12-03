"""Web app: search films and find chains between them.

Loads data/derived/films.json and data/derived/vibe.npz once at startup and
builds the graph in memory; no network calls.
Run from the project root:  .venv\\Scripts\\uvicorn src.app:app --port 8000
"""

import hashlib
import json
import os
import re
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles

from src.graph import build_graph, find_chains
from src.vibe import SNAPSHOT_PATH, load_snapshot

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILMS_PATH = PROJECT_ROOT / "data" / "derived" / "films.json"
STATIC_DIR = PROJECT_ROOT / "static"
FILM_ID = re.compile(r"Q[1-9]\d*")
MAX_MATCHES = 10

state: dict = {}


def fold(text: str) -> str:
    """Lower-case and strip accents, so 'Amelie' matches 'Amélie'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def load() -> dict:
    data = json.loads(FILMS_PATH.read_text(encoding="utf-8"))
    films, starring = data["films"], data["starring"]
    snapshot = load_snapshot()
    vectors = dict(zip(snapshot["ids"], snapshot["vectors"]))
    digest = hashlib.sha256(FILMS_PATH.read_bytes() + SNAPSHOT_PATH.read_bytes())
    return {
        "graph": build_graph(films, starring=starring, vectors=vectors),
        "starring": starring,
        "folded": {f["id"]: fold(f["label"]) for f in films},
        "hash": digest.hexdigest()[:12],
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.update(load())
    yield
    state.clear()


app = FastAPI(title="Movie Matcher", lifespan=lifespan)


def film_summary(film_id: str) -> dict:
    film = state["graph"]["films"][film_id]
    stars = state["starring"].get(film_id) or [p["name"] for p in film["cast"]]
    return {
        "id": film_id,
        "title": film["label"],
        "year": film["year"],
        "stars": stars[:3],
        "wikipedia_url": film["wikipedia_url"],
    }


def link_evidence(a: str, b: str, link: dict) -> dict:
    films = state["graph"]["films"]
    genres_b = {g["id"] for g in films[b]["genres"]}
    people = link["people"]["people"] if link["people"] else []
    return {
        "plot_match": link["match"],
        "plot_similarity": link["plot_similarity"],
        "genre_overlap": link["genre_overlap"],
        "shared_genres": [g["name"] for g in films[a]["genres"] if g["id"] in genres_b],
        "shared_people": [{"name": p["name"], "role": p["role"]} for p in people],
    }


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "films": len(state["graph"]["films"]),
        "data_hash": state["hash"],
        "commit": os.getenv("GIT_COMMIT", "dev"),
    }


@app.get("/films")
def search_films(q: str = Query(min_length=1, max_length=100)) -> list[dict]:
    """Up to 10 films whose title contains q; titles starting with it first."""
    needle = fold(q.strip())
    if not needle:
        return []
    films = state["graph"]["films"]
    hits = [fid for fid, title in state["folded"].items() if needle in title]
    hits.sort(
        key=lambda fid: (
            not state["folded"][fid].startswith(needle),
            -films[fid].get("sitelinks", 0),
        )
    )
    return [
        {"id": fid, "title": films[fid]["label"], "year": films[fid]["year"]}
        for fid in hits[:MAX_MATCHES]
    ]


def check_id(name: str, film_id: str) -> None:
    if not FILM_ID.fullmatch(film_id):
        raise HTTPException(
            400, f"{name} must be a film ID like Q11621, got {film_id!r}"
        )
    if film_id not in state["graph"]["films"]:
        raise HTTPException(404, f"No film with ID {film_id!r} ({name})")


@app.get("/chain")
def chain(a: str, b: str) -> dict:
    check_id("a", a)
    check_id("b", b)
    if a == b:
        raise HTTPException(400, "a and b must be different films")
    try:
        chains = find_chains(state["graph"], a, b, k=3)
    except ValueError as error:  # e.g. a film with no plot vector
        raise HTTPException(404, str(error)) from error
    links = state["graph"]["links"]
    return {
        "a": film_summary(a),
        "b": film_summary(b),
        "chains": [
            {
                "vibe": c["vibe"],
                "fallbacks": c["fallbacks"],
                "films": [film_summary(f) for f in c["films"]],
                "links": [
                    link_evidence(x, y, links[x][y])
                    for x, y in zip(c["films"], c["films"][1:])
                ],
            }
            for c in chains
        ],
    }


# Last, so the API routes above take priority over static files.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
