"""Which of two chains people prefer: training data for the matcher's weights.

Each pick records both chains (chain_a is the search's best, chain_b the
runner-up), which one was shown on the left (the page randomises it), which
one was chosen, the scoring config, the data hash and the commit. No IPs and
no personal data: visitor_id is a random UUID the page makes up and keeps.

Picks go to Azure Table Storage (table "preferences", same storage account
and managed identity as the AI notes) or, locally, to a JSON Lines file.
Over PER_VISITOR_DAILY picks for one visitor, or GLOBAL_DAILY for everyone,
a pick is accepted but not stored.
"""

import json
import logging
import os
import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from src import config

log = logging.getLogger(__name__)

PER_VISITOR_DAILY = 50
GLOBAL_DAILY = 2000
SIDES = ("a", "b")
FIELDS = [
    "timestamp",
    "visitor_id",
    "chain_a",
    "chain_b",
    "shown_left",
    "chosen",
    "chosen_position",
    "scoring_version",
    "data_hash",
    "commit",
]

# The weights the chains were scored with, readable in the export.
SCORING_VERSION = (
    f"plot={config.PLOT_WEIGHT};genre={config.GENRE_WEIGHT};"
    f"fallback={config.FALLBACK_PENALTY};popularity={config.POPULARITY_WEIGHT}"
)


class FileStore:
    """Local store: one JSON object per line in data/raw/preferences.jsonl."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()

    def picks(self) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in lines if line.strip()]

    def count_on(self, day: str) -> int:
        return sum(p["timestamp"].startswith(day) for p in self.picks())

    def add(self, pick: dict) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(pick) + "\n")


class TableStore:
    """Azure Table Storage via a managed identity (or, for the export script,
    your az login). Picks: PartitionKey "pick", RowKey = timestamp + random
    suffix. Daily totals: PartitionKey "daily", RowKey = date."""

    def __init__(self, endpoint: str, table: str, credential=None):
        from azure.core.exceptions import ResourceNotFoundError
        from azure.data.tables import TableClient
        from azure.identity import ManagedIdentityCredential

        self.missing = ResourceNotFoundError
        self.client = TableClient(
            endpoint=endpoint,
            table_name=table,
            credential=credential or ManagedIdentityCredential(),
        )

    def picks(self) -> list[dict]:
        rows = self.client.query_entities("PartitionKey eq 'pick'")
        return [{field: row.get(field) for field in FIELDS} for row in rows]

    def count_on(self, day: str) -> int:
        try:
            entity = self.client.get_entity(partition_key="daily", row_key=day)
        except self.missing:
            return 0
        return int(entity["Count"])

    def add(self, pick: dict) -> None:
        row = f"{pick['timestamp']}_{uuid.uuid4().hex[:8]}"
        self.client.create_entity({"PartitionKey": "pick", "RowKey": row, **pick})
        day = pick["timestamp"][:10]
        # One replica at most, and Preferences holds a lock: read-then-write is safe.
        self.client.upsert_entity(
            {"PartitionKey": "daily", "RowKey": day, "Count": self.count_on(day) + 1}
        )


def default_store(local_path: Path):
    """Table Storage on Azure (same endpoint as the AI notes), else a file."""
    endpoint = os.getenv("EXPLAIN_TABLE_ENDPOINT")
    if endpoint:
        return TableStore(endpoint, os.getenv("PREFERENCES_TABLE_NAME", "preferences"))
    return FileStore(local_path)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Preferences:
    """Stores picks, within the per-visitor and global daily caps."""

    def __init__(
        self,
        store,
        per_visitor: int = PER_VISITOR_DAILY,
        global_daily: int = GLOBAL_DAILY,
        clock: Callable[[], str] = now,
    ):
        self.store, self.clock = store, clock
        self.per_visitor, self.global_daily = per_visitor, global_daily
        self.lock = threading.Lock()
        self.visits: dict[str, int] = {}  # visitor_id -> picks today, memory only
        self.visits_day = ""

    def record(
        self,
        chain_a: list[str],
        chain_b: list[str],
        shown_left: str,
        chosen: str,
        visitor_id: str,
        data_hash: str,
        commit: str,
    ) -> bool:
        """True if stored; False if over a cap or storage failed. Never raises."""
        timestamp = self.clock()
        day = timestamp[:10]
        pick = {
            "timestamp": timestamp,
            "visitor_id": visitor_id,
            "chain_a": ",".join(chain_a),
            "chain_b": ",".join(chain_b),
            "shown_left": shown_left,
            "chosen": chosen,
            "chosen_position": "left" if chosen == shown_left else "right",
            "scoring_version": SCORING_VERSION,
            "data_hash": data_hash,
            "commit": commit,
        }
        try:
            with self.lock:
                if day != self.visits_day:
                    self.visits, self.visits_day = {}, day
                self.visits[visitor_id] = self.visits.get(visitor_id, 0) + 1
                if self.visits[visitor_id] > self.per_visitor:
                    return False
                if self.store.count_on(day) >= self.global_daily:
                    return False
                self.store.add(pick)
        except Exception as error:  # noqa: BLE001 - storage trouble: not stored
            log.warning("preference not stored: %s", type(error).__name__)
            return False
        return True
