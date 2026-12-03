"""Write a catalogue's plots.json: each film's Wikipedia plot, trimmed to 250 words.

The /explain endpoint sends these to the LLM. Uses the cached plots in
data/raw/wikipedia/plots/ (fetches any that are missing).
Run from the project root:
    .venv\\Scripts\\python scripts\\build_plots.py data\\derived\\catalogue_5000
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.explain import trim_words
from src.wikipedia import fetch_plot, title_from_url

if len(sys.argv) != 2:
    sys.exit("Usage: build_plots.py <catalogue folder>")
catalogue = Path(sys.argv[1])
films = json.loads((catalogue / "films.json").read_text(encoding="utf-8"))["films"]
plots = {
    f["id"]: trim_words(fetch_plot(title_from_url(f["wikipedia_url"]))) for f in films
}
path = catalogue / "plots.json"
path.write_text(json.dumps(plots, ensure_ascii=False, sort_keys=True), encoding="utf-8")
empty = sum(not p for p in plots.values())
print(
    f"{len(plots)} plots ({empty} empty) -> {path} ({path.stat().st_size / 1e6:.1f} MB)"
)
