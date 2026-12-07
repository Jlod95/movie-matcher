"""Write a catalogue's popularity.json: each film's log(sitelinks), scaled 0-1.

Run from the project root:
    .venv\\Scripts\\python scripts\\build_popularity.py data\\derived\\catalogue_5000
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.popularity import FILE_NAME, save_popularity

if len(sys.argv) != 2:
    sys.exit("Usage: build_popularity.py <catalogue folder>")
catalogue = Path(sys.argv[1])
scores = save_popularity(catalogue)
print(
    f"{len(scores)} films -> {catalogue / FILE_NAME}; "
    f"median popularity {statistics.median(scores.values()):.2f}"
)
