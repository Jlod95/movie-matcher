"""Write a catalogue's franchises.json: each film's Wikidata media franchise
(P8345) and its "follows"/"followed by" (P155/P156) films, so chains show at
most one film per series or franchise (src/franchise.py).

Run from the project root (reads the public Wikidata query service):
    .venv\\Scripts\\python scripts\\build_franchises.py data\\derived\\catalogue_5000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.franchise import FILE_NAME, save_franchises

if len(sys.argv) != 2:
    sys.exit("Usage: build_franchises.py <catalogue folder>")
catalogue = Path(sys.argv[1])
data = save_franchises(catalogue)
print(
    f"{len(data['franchises'])} films in {len(data['names'])} franchises, "
    f"{len(data['follows'])} follows pairs -> {catalogue / FILE_NAME}"
)
