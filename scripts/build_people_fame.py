"""Write data/derived/daily/people_sitelinks.json: how well known each person
in the Daily Challenge pool films is, as Wikidata sitelinks (how many
Wikipedia/Wikimedia language editions have a page on them). make_daily.py
only names people in clues above its FAMOUS_SITELINKS threshold.

Run from the project root (reads the public Wikidata query service):
    .venv\\Scripts\\python scripts\\build_people_fame.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.daily import daily_pool
from src.graph import load_graph
from src.wikidata import _qid, _sparql

CATALOGUE = PROJECT_ROOT / "data" / "derived" / "catalogue_5000"
OUT = PROJECT_ROOT / "data" / "derived" / "daily" / "people_sitelinks.json"
QUERY = "SELECT ?p ?n WHERE {{ VALUES ?p {{ {ids} }} ?p wikibase:sitelinks ?n . }}"
BATCH = 200  # IDs go in the URL; 500 is too long

graph = load_graph(CATALOGUE)
films = graph["films"]
people = sorted(
    {
        p["id"]
        for f in daily_pool(graph)
        for role in ("cast", "directors", "writers")
        for p in films[f].get(role, [])
    }
)
sitelinks = {}
for i in range(0, len(people), BATCH):
    ids = " ".join(f"wd:{p}" for p in people[i : i + BATCH])
    for row in _sparql(QUERY.format(ids=ids))["results"]["bindings"]:
        sitelinks[_qid(row["p"]["value"])] = int(row["n"]["value"])
OUT.write_text(json.dumps(dict(sorted(sitelinks.items())), indent=0), encoding="utf-8")
print(f"{len(sitelinks)} of {len(people)} people -> {OUT.relative_to(PROJECT_ROOT)}")
