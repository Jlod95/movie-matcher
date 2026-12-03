"""Write data/derived/films.json: the film list and starring lists the web app needs.

This is the original 200-film snapshot. The app now loads the 5,000-film
catalogue instead (scripts/build_catalogue.py, then scripts/build_links.py).
Run from the project root:  .venv\\Scripts\\python scripts\\build_app_data.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.wikidata import fetch_top_films
from src.wikipedia import fetch_starring, title_from_url

FILMS_PATH = Path(__file__).resolve().parent.parent / "data" / "derived" / "films.json"
films = fetch_top_films(200)
starring = {f["id"]: fetch_starring(title_from_url(f["wikipedia_url"])) for f in films}
FILMS_PATH.write_text(
    json.dumps({"films": films, "starring": starring}, ensure_ascii=False),
    encoding="utf-8",
)
print(f"Wrote {len(films)} films to {FILMS_PATH} ({FILMS_PATH.stat().st_size:,} bytes)")
