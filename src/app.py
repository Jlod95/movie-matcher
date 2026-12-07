"""Web app: search films and find chains between them.

Loads the catalogue in data/derived/catalogue_5000/ (films.json, vibe.npz,
the precomputed links.json and plots.json) once at startup. The only network
calls are /explain's, to the Anthropic API and (on Azure) Table Storage.
Run from the project root:  .venv\\Scripts\\uvicorn src.app:app --port 8000
"""

import hashlib
import itertools
import json
import logging
import os
import re
import unicodedata
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.explain import Explainer, anthropic_llm, default_cache
from src.graph import find_chains, load_graph
from src.preferences import SIDES, Preferences, default_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:  # local runs only: python-dotenv isn't installed in the container
    from dotenv import load_dotenv
except ImportError:
    pass
else:
    load_dotenv(PROJECT_ROOT / ".env")
CATALOGUE_DIR = PROJECT_ROOT / "data" / "derived" / "catalogue_5000"
STATIC_DIR = PROJECT_ROOT / "static"
LOCAL_EXPLAIN_CACHE = PROJECT_ROOT / "data" / "raw" / "explanations.json"
LOCAL_PREFERENCES = PROJECT_ROOT / "data" / "raw" / "preferences.jsonl"
FILM_ID = re.compile(r"Q[1-9]\d*")
MAX_MATCHES = 10
CHAINS_SHOWN = 2  # side by side, for people to pick the better one

state: dict = {}


def fold(text: str) -> str:
    """Lower-case and strip accents, so 'Amelie' matches 'Amélie'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def load() -> dict:
    graph = load_graph(CATALOGUE_DIR)
    digest = hashlib.sha256()
    for name in ("films.json", "vibe.npz", "links.json", "plots.json"):
        digest.update((CATALOGUE_DIR / name).read_bytes())
    plots = json.loads((CATALOGUE_DIR / "plots.json").read_text(encoding="utf-8"))
    # No API key: cached notes only, nothing new is generated.
    llm = anthropic_llm() if os.getenv("ANTHROPIC_API_KEY") else None
    return {
        "graph": graph,
        "plots": plots,
        "explainer": Explainer(default_cache(LOCAL_EXPLAIN_CACHE), llm),
        "preferences": Preferences(default_store(LOCAL_PREFERENCES)),
        "starring": graph["starring"],
        "folded": {fid: fold(f["label"]) for fid, f in graph["films"].items()},
        "hash": digest.hexdigest()[:12],
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for noisy in ("azure", "httpx", "httpx2", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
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
        chains = find_chains(state["graph"], a, b, k=CHAINS_SHOWN)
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


def client_ip(request: Request) -> str:
    """The visitor's IP. Behind Azure's ingress it's the last X-Forwarded-For
    entry (the proxy appends the address it saw); earlier entries are whatever
    the client sent, so they aren't trusted. Used only for the daily limit."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded.strip():
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


@app.get("/explain")
def explain(a: str, b: str, request: Request) -> dict:
    """A short AI note on why films a and b go together, or null."""
    check_id("a", a)
    check_id("b", b)
    if a == b:
        raise HTTPException(400, "a and b must be different films")
    link = state["graph"]["links"][a].get(b)
    if link is None:
        return {"note": None, "cached": False}
    films = state["graph"]["films"]

    def film(film_id: str) -> dict:
        f = films[film_id]
        return {
            "id": film_id,
            "title": f["label"],
            "year": f["year"],
            "plot": state["plots"].get(film_id, ""),
        }

    note, cached = state["explainer"].explain(
        film(a), film(b), link_evidence(a, b, link), client_ip(request)
    )
    return {"note": note, "cached": cached}


def check_pick(body) -> str | None:
    """Why a /prefer body is invalid, or None if it's fine."""
    if not isinstance(body, dict):
        return "body must be a JSON object"
    expected = {"chain_a", "chain_b", "shown_left", "chosen", "visitor_id"}
    if set(body) != expected:
        return f"body must have exactly these keys: {', '.join(sorted(expected))}"
    films, links = state["graph"]["films"], state["graph"]["links"]
    for name in ("chain_a", "chain_b"):
        chain = body[name]
        if not (isinstance(chain, list) and len(chain) == 5):
            return f"{name} must be a list of 5 film IDs"
        if not all(isinstance(f, str) and f in films for f in chain):
            return f"{name} has an unknown film ID"
        if not all(y in links.get(x, {}) for x, y in itertools.pairwise(chain)):
            return f"{name} is not a chain of linked films"
    a, b = body["chain_a"], body["chain_b"]
    if a == b or (a[0], a[-1]) != (b[0], b[-1]):
        return "chain_a and chain_b must be different chains between the same films"
    for name in ("shown_left", "chosen"):
        if body[name] not in SIDES:
            return f'{name} must be "a" or "b"'
    try:
        visitor = uuid.UUID(body["visitor_id"])
    except (TypeError, ValueError, AttributeError):
        return "visitor_id must be a UUID"
    if str(visitor) != body["visitor_id"].lower():
        return "visitor_id must be a UUID"
    return None


@app.post("/prefer")
async def prefer(request: Request) -> dict:
    """Record which of two chains a visitor preferred. Over a daily cap the
    pick is accepted but not stored, so the reply is the same either way."""
    try:
        body = await request.json()
    except ValueError:
        raise HTTPException(400, "body must be JSON") from None
    problem = check_pick(body)
    if problem:
        raise HTTPException(400, problem)
    await run_in_threadpool(
        state["preferences"].record,
        body["chain_a"],
        body["chain_b"],
        body["shown_left"],
        body["chosen"],
        body["visitor_id"].lower(),
        state["hash"],
        os.getenv("GIT_COMMIT", "dev"),
    )
    return {"ok": True}


# Last, so the API routes above take priority over static files.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
