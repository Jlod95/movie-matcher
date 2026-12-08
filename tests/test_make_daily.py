"""Daily Challenge build rules: which clues are rejected, which links can be
clued, who is well known enough to name."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import make_daily as md

HIDDEN = ["Heat", "Collateral", "Thief"]
FINE = "Both were directed by Michael Mann."


def problems(clue, unknown=()):
    return md.clue_problems(
        [clue, FINE, FINE, FINE], HIDDEN, [list(unknown), [], [], []]
    )


@pytest.mark.parametrize(
    "clue",
    [
        "Both are fantasy films.",
        "Both are animated musical films",
        "both were crime films.",
    ],
)
def test_genre_only_clues_are_too_vague(clue):
    assert problems(clue) == {0: "was only a genre, too vague"}


def test_a_genre_with_more_is_fine():
    assert problems("Both are fantasy films about a cursed princess.") == {}


def test_naming_someone_little_known_is_rejected():
    clue = "Both feature Frank Welker in the cast."
    assert problems(clue, unknown=["Frank Welker"]) == {
        0: "named someone players won't know"
    }
    assert problems(clue) == {}  # fine if he were well known


def test_naming_a_hidden_film_is_rejected():
    assert problems("Like Collateral, both follow a hitman.") == {
        0: "named a hidden film"
    }


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(md, "people_sitelinks", lambda: {"famous": 90, "obscure": 20})

    def film(film_id, *people):
        return {"id": film_id, "cast": [{"id": p, "name": p.title()} for p in people]}

    films = {
        "a": film("a", "famous", "obscure"),
        "b": film("b", "famous", "obscure"),
        "c": film("c", "obscure"),
    }
    return {"films": films}


def evidence_with(people):
    return {
        "plot_match": None,
        "plot_similarity": None,
        "genre_overlap": 0.0,
        "shared_genres": [],
        "shared_people": [{"name": n, "role": "cast"} for n in people],
    }


def test_only_well_known_people_are_kept(graph, monkeypatch):
    monkeypatch.setattr(
        md, "link_evidence", lambda g, a, b: evidence_with(["Famous", "Obscure"])
    )
    ev = md.evidence(graph, "a", "b")
    assert [p["name"] for p in ev["shared_people"]] == ["Famous"]
    assert ev["unknown_people"] == ["Obscure"]


def test_a_people_link_needs_someone_well_known(graph, monkeypatch):
    people_only = {"match": None}
    monkeypatch.setattr(md, "link_evidence", lambda g, a, b: evidence_with(["Obscure"]))
    assert not md.clueable(graph, "a", "c", people_only)
    assert md.clueable(graph, "a", "c", {"match": 0.4})  # a plot link is fine
    monkeypatch.setattr(md, "link_evidence", lambda g, a, b: evidence_with(["Famous"]))
    assert md.clueable(graph, "a", "b", people_only)


def test_no_puzzle_has_two_films_with_the_same_title():
    from src.daily import load_puzzles, normalise

    graph = md.load_graph(md.CATALOGUE)
    for puzzle in load_puzzles(md.OUT)["puzzles"]:
        titles = [normalise(graph["films"][f]["label"]) for f in puzzle["films"]]
        assert len(set(titles)) == 5, puzzle["number"]
