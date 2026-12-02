"""Tiny hand-made world of 9 films with 3-D "plot vectors".

    S -p1- A -p2- B -p3- C -p4- E     smooth: A, B, C near the 25/50/75% points
    S -q1- X -q2- Y -q3- Z -q4- E     jumpy: X, Y, Z nowhere near them
    U shares nobody                   unreachable

S = x-axis, E = y-axis. A, B, C sit above or below the S-E plane by turns
(z = +1.2, -1.2, +1.2), which keeps every consecutive pair's similarity under
the 0.6 sequel-like cut while staying close to the ideal points.
Every person is in exactly 2 films and is a bit part, so every link has the
same strength and none falls below the bottom-10% cut.
"""

import math

import numpy as np
import pytest

from src import graph as graph_module
from src.graph import build_graph, find_chains, has_chain, person_weights, role_weight


def film(film_id, cast, series=(), directors=()):
    def people(ids):
        return [{"id": pid, "name": f"Person {pid}"} for pid in ids]

    return {
        "id": film_id,
        "label": f"Film {film_id}",
        "directors": people(directors),
        "writers": [],
        "cast": people(cast),
        "series": [{"id": s, "name": f"Series {s}"} for s in series],
    }


def unit(*xyz):
    v = np.array(xyz, dtype=float)
    return v / np.linalg.norm(v)


PEOPLE = {
    "S": ["p1", "q1"],
    "A": ["p1", "p2"],
    "B": ["p2", "p3"],
    "C": ["p3", "p4"],
    "E": ["p4", "q4"],
    "X": ["q1", "q2"],
    "Y": ["q2", "q3"],
    "Z": ["q3", "q4"],
    "U": ["loner"],
}
VECTORS = {
    "S": unit(1, 0, 0),
    "A": unit(0.75, 0.25, 1.2),
    "B": unit(0.5, 0.5, -1.2),
    "C": unit(0.25, 0.75, 1.2),
    "E": unit(0, 1, 0),
    "X": unit(0, 0, 1),
    "Y": unit(-1, 0, 0),
    "Z": unit(0, 0, -1),
    "U": unit(0, -1, 0),
}
SMOOTH = ["S", "A", "B", "C", "E"]
JUMPY = ["S", "X", "Y", "Z", "E"]


def make_films(series=None):
    series = series or {}
    return [film(fid, people, series.get(fid, ())) for fid, people in PEOPLE.items()]


@pytest.fixture
def graph():
    return build_graph(make_films(), vectors=VECTORS)


def test_weights_come_from_the_data():
    weights = person_weights(make_films())
    assert weights["p1"] == pytest.approx(math.log(9 / 2))
    assert weights["loner"] == pytest.approx(math.log(9))


def test_chain_has_five_distinct_films(graph):
    for chain in find_chains(graph, "S", "E"):
        assert len(chain["films"]) == 5
        assert len(set(chain["films"])) == 5
        assert chain["films"][0] == "S" and chain["films"][-1] == "E"


def test_every_link_is_real(graph):
    for chain in find_chains(graph, "S", "E"):
        films = chain["films"]
        for a, b, link in zip(films, films[1:], chain["links"]):
            assert link is graph["edges"][a][b]
            assert link["people"]  # at least one shared person


def test_smooth_route_beats_jumpy_route(graph):
    chains = find_chains(graph, "S", "E")

    assert [c["films"] for c in chains] == [SMOOTH, JUMPY]
    assert chains[0]["vibe"] == pytest.approx(np.mean(chains[0]["ideal_similarity"]))
    assert chains[0]["vibe"] > 0.5
    assert chains[1]["vibe"] < 0


def test_series_guard_blocks_same_series_neighbours():
    # A and B are in the same film series, so the smooth route's A -> B is banned.
    films = make_films(series={"A": ["toys"], "B": ["toys"]})
    graph = build_graph(films, vectors=VECTORS)

    assert [c["films"] for c in find_chains(graph, "S", "E")] == [JUMPY]


def test_same_series_is_fine_when_not_consecutive():
    films = make_films(series={"A": ["toys"], "C": ["toys"]})
    graph = build_graph(films, vectors=VECTORS)

    assert find_chains(graph, "S", "E")[0]["films"] == SMOOTH


def test_non_film_series_does_not_block():
    films = make_films(series={"A": ["catalogue"], "B": ["catalogue"]})
    for f in films:
        for s in f["series"]:
            s["film_series"] = False  # e.g. "list of Pixar films"
    graph = build_graph(films, vectors=VECTORS)

    assert find_chains(graph, "S", "E")[0]["films"] == SMOOTH


def test_vibe_guard_blocks_sequel_like_plots():
    # B's plot almost identical to A's: similarity > 0.6, so A -> B is banned.
    vectors = {**VECTORS, "B": unit(0.75, 0.3, 1.2)}
    assert float(vectors["A"] @ vectors["B"]) > graph_module.SEQUEL_VIBE
    graph = build_graph(make_films(), vectors=vectors)

    assert [c["films"] for c in find_chains(graph, "S", "E")] == [JUMPY]


def test_shared_star_beats_shared_bit_part():
    films = [
        film("P", ["star"]),
        film("Q", ["star"]),
        film("R", ["extra"]),
        film("T", ["extra"]),
    ]
    starring = {"P": ["Person star"], "Q": ["Person star"]}
    graph = build_graph(films, starring=starring)

    star_link = graph["edges"]["P"]["Q"]
    bit_link = graph["edges"]["R"]["T"]
    assert star_link["strength"] > bit_link["strength"]
    idf = math.log(4 / 2)
    assert star_link["strength"] == pytest.approx(idf * 1.0)
    assert bit_link["strength"] == pytest.approx(idf * 0.15)


def test_role_weights():
    assert role_weight({"director"}, False, False) == 1.0
    assert role_weight({"cast", "writer"}, False, False) == 1.0
    assert role_weight({"cast"}, True, True) == 1.0
    assert role_weight({"cast"}, True, False) == 0.5
    assert role_weight({"cast"}, False, False) == 0.15


def test_unreachable_pair_returns_empty(graph):
    assert find_chains(graph, "S", "U") == []
    assert not has_chain(graph, "S", "U")
    assert has_chain(graph, "S", "E")


def test_start_equals_end_raises(graph):
    with pytest.raises(ValueError, match="different"):
        find_chains(graph, "S", "S")


def test_unknown_film_raises(graph):
    with pytest.raises(ValueError, match="Unknown film"):
        find_chains(graph, "S", "nope")
