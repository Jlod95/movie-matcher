"""Precompute a catalogue's links (top-10 vibe neighbours + people fallbacks).

Writes links.json beside films.json and vibe.npz, so the app loads the links
at startup instead of building a films x films similarity matrix.
Run from the project root:
    .venv\\Scripts\\python scripts\\build_links.py data\\derived\\catalogue_5000
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.graph import build_links, is_fallback

if len(sys.argv) != 2:
    sys.exit("Usage: build_links.py <catalogue folder>")
catalogue = Path(sys.argv[1])
started = time.monotonic()
graph = build_links(catalogue)
pairs = [link for a, n in graph["links"].items() for b, link in n.items() if a < b]
fallback_only = sum(is_fallback(link) for link in pairs)
size = (catalogue / "links.json").stat().st_size
print(
    f"{len(pairs):,} links ({fallback_only:,} people-only) for "
    f"{len(graph['films']):,} films -> {catalogue / 'links.json'} "
    f"({size / 1e6:.1f} MB) in {time.monotonic() - started:.0f} s"
)
