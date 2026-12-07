"""Chain picks: random order recorded correctly, caps, bad input, export."""

import csv
import importlib.util
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.app import app, state
from src.preferences import SCORING_VERSION, FileStore, Preferences

TOY_STORY, GODFATHER = "Q171048", "Q47703"
VISITOR = str(uuid.uuid4())

spec = importlib.util.spec_from_file_location(
    "export_preferences",
    Path(__file__).resolve().parent.parent / "scripts" / "export_preferences.py",
)
export_preferences = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_preferences)


@pytest.fixture(scope="module")
def app_client():
    with TestClient(app) as test_client:  # loads the catalogue once
        yield test_client


@pytest.fixture(scope="module")
def chains(app_client):
    """The two chains /chain returns for Toy Story -> The Godfather."""
    body = app_client.get("/chain", params={"a": TOY_STORY, "b": GODFATHER}).json()
    assert len(body["chains"]) == 2
    return [[f["id"] for f in c["films"]] for c in body["chains"]]


@pytest.fixture
def client(app_client, tmp_path):
    """The app with an empty local store (caps: 3 a visitor, 5 a day)."""
    store = FileStore(tmp_path / "preferences.jsonl")
    state["preferences"] = Preferences(store, per_visitor=3, global_daily=5)
    app_client.store = store
    return app_client


def pick(chains, shown_left="a", chosen="b", visitor=VISITOR, **changes):
    return {
        "chain_a": chains[0],
        "chain_b": chains[1],
        "shown_left": shown_left,
        "chosen": chosen,
        "visitor_id": visitor,
        **changes,
    }


@pytest.mark.parametrize(
    ("shown_left", "chosen", "position"),
    [("a", "a", "left"), ("a", "b", "right"), ("b", "a", "right"), ("b", "b", "left")],
)
def test_random_order_is_recorded(client, chains, shown_left, chosen, position):
    response = client.post("/prefer", json=pick(chains, shown_left, chosen))
    assert response.status_code == 200 and response.json() == {"ok": True}

    [row] = client.store.picks()
    assert row["chain_a"] == ",".join(chains[0])  # a is always the best chain
    assert row["chain_b"] == ",".join(chains[1])
    assert (row["shown_left"], row["chosen"]) == (shown_left, chosen)
    assert row["chosen_position"] == position
    assert row["visitor_id"] == VISITOR
    assert row["scoring_version"] == SCORING_VERSION
    assert row["data_hash"] == state["hash"]
    assert row["timestamp"].endswith("+00:00")


def test_per_visitor_cap_accepts_but_does_not_store(client, chains):
    for _ in range(4):
        assert client.post("/prefer", json=pick(chains)).json() == {"ok": True}
    assert len(client.store.picks()) == 3

    other = str(uuid.uuid4())
    client.post("/prefer", json=pick(chains, visitor=other))
    assert len(client.store.picks()) == 4


def test_global_cap_accepts_but_does_not_store(client, chains):
    for _ in range(7):
        response = client.post("/prefer", json=pick(chains, visitor=str(uuid.uuid4())))
        assert response.status_code == 200
    assert len(client.store.picks()) == 5


def test_caps_reset_the_next_day(tmp_path):
    day = ["2026-12-07T10:00:00+00:00"]
    prefs = Preferences(
        FileStore(tmp_path / "p.jsonl"),
        per_visitor=1,
        global_daily=1,
        clock=lambda: day[0],
    )
    args = (["Q1"] * 5, ["Q2"] * 5, "a", "a", VISITOR, "hash", "dev")
    assert prefs.record(*args) and not prefs.record(*args)
    day[0] = "2026-12-08T09:00:00+00:00"
    assert prefs.record(*args)


def test_storage_failure_is_not_an_error(client, chains):
    class Broken:
        def count_on(self, day):
            raise OSError("table unreachable")

    state["preferences"] = Preferences(Broken())
    assert client.post("/prefer", json=pick(chains)).json() == {"ok": True}


@pytest.mark.parametrize(
    "changes",
    [
        {"chosen": "left"},
        {"shown_left": None},
        {"visitor_id": "not-a-uuid"},
        {"visitor_id": "192.168.0.1"},
        {"visitor_id": 42},
        {"chain_a": ["Q1", "Q2"]},
        {"chain_a": "Q171048"},
        {"chain_a": [TOY_STORY, "Q1", "Q2", "Q3", GODFATHER]},
        {"chain_a": [TOY_STORY, GODFATHER, TOY_STORY, GODFATHER, TOY_STORY]},
        {"extra": "field"},
    ],
)
def test_bad_input_is_400(client, chains, changes):
    response = client.post("/prefer", json=pick(chains, **changes))
    assert response.status_code == 400
    assert not client.store.picks()


def test_same_chain_twice_or_other_ends_is_400(client, chains):
    same = pick(chains, chain_b=chains[0])
    assert client.post("/prefer", json=same).status_code == 400
    reversed_ = pick(chains, chain_b=chains[1][::-1])
    assert client.post("/prefer", json=reversed_).status_code == 400


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b'"text"'])
def test_non_object_body_is_400(client, body):
    response = client.post(
        "/prefer", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 400


def test_export_writes_every_pick(client, chains, tmp_path):
    client.post("/prefer", json=pick(chains, "b", "a"))
    client.post("/prefer", json=pick(chains, "a", "a", visitor=str(uuid.uuid4())))
    out = tmp_path / "out" / "picks.csv"

    assert export_preferences.export(client.store, out) == 2
    with out.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == export_preferences.FIELDS
    assert [(r["shown_left"], r["chosen"], r["chosen_position"]) for r in rows] == [
        ("b", "a", "right"),
        ("a", "a", "left"),
    ]
    assert rows[0]["chain_a"].split(",") == chains[0]


def test_export_of_empty_store(tmp_path):
    out = tmp_path / "picks.csv"
    assert export_preferences.export(FileStore(tmp_path / "none.jsonl"), out) == 0
    assert out.read_text(encoding="utf-8").strip() == ",".join(
        export_preferences.FIELDS
    )
