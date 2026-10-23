"""Smoke test: fetch The Matrix (TMDB id 603) and print a short summary.

Run from the project root:  .venv\\Scripts\\python scripts\\hello_tmdb.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tmdb import get_movie

movie = get_movie(603)

year = (movie.get("release_date") or "")[:4] or "unknown"
crew = movie.get("credits", {}).get("crew", [])
directors = [p["name"] for p in crew if p.get("job") == "Director"]
cast = [p["name"] for p in movie.get("credits", {}).get("cast", [])[:5]]
keywords = [k["name"] for k in movie.get("keywords", {}).get("keywords", [])[:5]]

print(f"Title:    {movie.get('title')}")
print(f"Year:     {year}")
print(f"Director: {', '.join(directors) or 'unknown'}")
print(f"Cast:     {', '.join(cast)}")
print(f"Keywords: {', '.join(keywords)}")
