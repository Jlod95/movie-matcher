"""Fetch movie details from TMDB, caching the raw JSON on disk."""

import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

API_URL = "https://api.themoviedb.org/3/movie/{movie_id}"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "movies"


class TMDBError(RuntimeError):
    """Raised when TMDB can't be reached or returns something unexpected."""


def get_movie(movie_id: int) -> dict:
    """Return TMDB details (with credits and keywords) for one movie.

    Reads from data/raw/movies/{movie_id}.json if it exists; otherwise calls
    the API and saves the response there first.
    """
    cache_file = CACHE_DIR / f"{movie_id}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    load_dotenv(PROJECT_ROOT / ".env")
    token = os.getenv("TMDB_READ_TOKEN", "").strip()
    if not token:
        raise TMDBError("TMDB_READ_TOKEN is missing or empty. Add it to .env.")

    response = httpx.get(
        API_URL.format(movie_id=movie_id),
        params={"append_to_response": "credits,keywords"},
        headers={"Authorization": f"Bearer {token}", "accept": "application/json"},
        timeout=10.0,
    )
    if response.status_code != 200:
        raise TMDBError(
            f"TMDB returned {response.status_code} for movie {movie_id}: "
            f"{response.text[:200]}"
        )

    data = response.json()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data
