"""Export every chain pick to CSV, for fitting the matcher's weights later.

Local picks (data/raw/preferences.jsonl):
    .venv\\Scripts\\python scripts/export_preferences.py

Picks on Azure, signed in with your `az login` (your account needs the
"Storage Table Data Reader" role on the storage account; see
docs/deploy-azure.md):
    .venv\\Scripts\\python scripts/export_preferences.py --azure https://<account>.table.core.windows.net/

Writes data/raw/preferences.csv unless --out says otherwise. One row per pick:
chain_a is the search's best chain and chain_b the runner-up (5 film IDs
each, comma-separated), shown_left/chosen are "a" or "b", chosen_position is
"left" or "right".
"""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preferences import FIELDS, FileStore, TableStore

LOCAL_PREFERENCES = PROJECT_ROOT / "data" / "raw" / "preferences.jsonl"  # as src/app.py


def export(store, out_path: Path) -> int:
    """Write all picks in `store` to `out_path`, oldest first. Returns the count."""
    picks = sorted(store.picks(), key=lambda p: p["timestamp"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({field: p.get(field) for field in FIELDS} for p in picks)
    return len(picks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--azure", metavar="ENDPOINT", help="Table Storage endpoint")
    parser.add_argument("--table", default="preferences")
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "data" / "raw" / "preferences.csv"
    )
    args = parser.parse_args()
    if args.azure:
        from azure.identity import AzureCliCredential

        store = TableStore(args.azure, args.table, credential=AzureCliCredential())
    else:
        store = FileStore(LOCAL_PREFERENCES)
    print(f"{export(store, args.out)} picks -> {args.out}")


if __name__ == "__main__":
    main()
