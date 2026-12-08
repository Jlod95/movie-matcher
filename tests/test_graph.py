"""Tiny hand-made world of films with 3-D "plot vectors".

    S ~~ A ~~ B ~~ C ~~ E    plot route  (~~ = plot link, given by hand)
    S -- X -- Y -- Z -- E    people route (-- = a shared star)
    U links to nothing

S = x-axis, E = y-axis. A, B, C and X, Y, Z all sit close to the 25/50/75%
points between S and E, alternating above and below the S-E plane so no
consecutive pair is more similar than the 0.6 sequel-like cap. X, Y, Z sit
slightly closer, so the people route has the *better* vibe score: it should
still lose, because plot links come first.

Plot links are set by hand (plot_neighbours is replaced) so each test controls
exactly which pairs count as plot matches. Films have no genres unless a test
gives them some.
"""

import math

import numpy as np
import pytest

from src import graph as graph_module
from src.config import GENRE_WEIGHT, PLOT_WEIGHT
from src.franchise import is_not_series, series_keys, title_stems
from src.graph import (
    build_graph,
    chain_tier,
    find_chains,
    person_weights,
    plot_neighbours,
    role_weight,
)
from src.popularity import popularity_scores
from src.vibe import similarity_matrices


def film(film_id, cast, series=(), genres=()):
    return {
        "id": film_id,
        "label": f"Film {film_id}",
        "directors": [],
        "writers": [],
        "cast": [{"id": pid, "name": f"Person {pid}"} for pid in cast],
        "series": [{"id": s, "name": f"Series {s}"} for s in series],
        "genres": [{"id": g, "name": g} for g in genres],
    }


def unit(*xyz):
    v = np.array(xyz, dtype=float)
    return v / np.linalg.norm(v)


PEOPLE = {
    "S": ["q1"],
    "X": ["q1", "q2"],
    "Y": ["q2", "q3"],
    "Z": ["q3", "q4"],
    "E": ["q4"],
    "A": [],
    "B": [],
    "C": [],
    "U": ["loner"],
}
VECTORS = {
    "S": unit(1, 0, 0),
    "A": unit(0.75, 0.25, 1.2),
    "B": unit(0.5, 0.5, -1.2),
    "C": unit(0.25, 0.75, 1.2),
    "E": unit(0, 1, 0),
    "X": unit(0.75, 0.25, 1.1),
    "Y": unit(0.5, 0.5, -1.1),
    "Z": unit(0.25, 0.75, 1.1),
    "U": unit(0, -1, 0),
}
PLOT_ROUTE = ["S", "A", "B", "C", "E"]
PEOPLE_ROUTE = ["S", "X", "Y", "Z", "E"]
ALL_PLOT = [("S", "A"), ("A", "B"), ("B", "C"), ("C", "E")]


def hand_plot_links(pairs):
    """Stand-in for plot_neighbours: exactly these pairs are plot matches."""

    def fake(ids, similarity, k):
        neighbours = {fid: set() for fid in ids}
        for a, b in pairs:
            neighbours[a].add(b)
            neighbours[b].add(a)
        return neighbours

    return fake


def make_graph(monkeypatch, plot_pairs, people=None, series=None, vectors=None):
    """Everyone stars in their films, so any shared person makes a people link."""
    monkeypatch.setattr(graph_module, "plot_neighbours", hand_plot_links(plot_pairs))
    people = people or PEOPLE
    series = series or {}
    films = [film(fid, cast, series.get(fid, ())) for fid, cast in people.items()]
    starring = {fid: [f"Person {pid}" for pid in cast] for fid, cast in people.items()}
    return build_graph(films, starring=starring, vectors=vectors or VECTORS)


def walk_score(route):
    s, e = VECTORS["S"], VECTORS["E"]
    points = [(1 - t) * s + t * e for t in (0.25, 0.5, 0.75)]
    middles = [VECTORS[f] for f in route[1:4]]
    return np.mean([v @ p / np.linalg.norm(p) for v, p in zip(middles, points)])


@pytest.fixture
def graph(monkeypatch):
    return make_graph(monkeypatch, ALL_PLOT)


def test_chain_has_five_distinct_films(graph):
    for chain in find_chains(graph, "S", "E"):
        assert len(chain["films"]) == 5
        assert len(set(chain["films"])) == 5
        assert chain["films"][0] == "S" and chain["films"][-1] == "E"


def test_every_link_is_real(graph):
    for chain in find_chains(graph, "S", "E"):
        films = chain["films"]
        for a, b, link in zip(films, films[1:], chain["links"]):
            assert link is graph["links"][a][b]
            assert link["match"] is not None or link["people"] is not None


def test_vibe_only_chain_beats_fallback_chain_with_similar_vibe(monkeypatch):
    # The people route on its own is a valid chain (all 4 steps are fallbacks)...
    people_only = make_graph(monkeypatch, [])
    alone = find_chains(people_only, "S", "E", max_fallbacks=4)
    assert alone[0]["films"] == PEOPLE_ROUTE and alone[0]["fallbacks"] == 4
    # ...and scores slightly better on vibe than the plot route.
    assert walk_score(PEOPLE_ROUTE) > walk_score(PLOT_ROUTE)

    graph = make_graph(monkeypatch, ALL_PLOT)
    chains = find_chains(graph, "S", "E", k=50, max_fallbacks=4)
    assert [c["films"] for c in chains] == [PLOT_ROUTE]
    assert chains[0]["fallbacks"] == 0


def test_fallback_used_only_when_no_vibe_chain(monkeypatch):
    # C and E are no longer a plot match, but share a star.
    people = {**PEOPLE, "C": ["c_e_star"], "E": ["q4", "c_e_star"]}
    graph = make_graph(monkeypatch, ALL_PLOT[:3], people=people)

    chains = find_chains(graph, "S", "E")
    assert chains[0]["films"] == PLOT_ROUTE
    assert chains[0]["fallbacks"] == 1
    assert chain_tier(graph, "S", "E") == 1

    # Restore the plot match: back to 0 fallbacks, and C-E shows both reasons.
    graph = make_graph(monkeypatch, ALL_PLOT, people=people)
    chains = find_chains(graph, "S", "E")
    assert chains[0]["fallbacks"] == 0
    c_to_e = chains[0]["links"][-1]
    assert c_to_e["match"] is not None and c_to_e["people"] is not None


def test_more_than_two_fallbacks_not_allowed(monkeypatch):
    graph = make_graph(monkeypatch, [])  # people route only: 4 fallbacks

    assert find_chains(graph, "S", "E") == []
    assert chain_tier(graph, "S", "E") is None


def test_series_guard_blocks_plot_links(monkeypatch):
    graph = make_graph(monkeypatch, ALL_PLOT, series={"A": ["toys"], "B": ["toys"]})

    assert "B" not in graph["links"]["A"]
    assert find_chains(graph, "S", "E") == []  # people route needs 4 fallbacks


def test_sequel_like_plots_are_blocked(monkeypatch):
    vectors = {**VECTORS, "B": unit(0.75, 0.3, 1.2)}  # almost A's plot
    assert float(vectors["A"] @ vectors["B"]) > graph_module.SEQUEL_VIBE
    graph = make_graph(monkeypatch, ALL_PLOT, vectors=vectors)

    assert "B" not in graph["links"]["A"]


def test_bit_part_only_people_link_is_not_a_link(monkeypatch):
    monkeypatch.setattr(graph_module, "plot_neighbours", hand_plot_links([]))
    films = [film("P", ["extra"]), film("Q", ["extra"])]
    graph = build_graph(films, vectors={"P": unit(1, 0, 0), "Q": unit(0, 1, 0)})

    assert "Q" in graph["edges"]["P"]  # they do share someone...
    assert "Q" not in graph["links"]["P"]  # ...but only an extra


def test_plot_neighbours_links_either_direction():
    vectors = {
        "a": unit(1, 0, 0),
        "b": unit(1, 0.1, 0),
        "c": unit(1, 0.3, 0),
        "far": unit(0, 1, 0),  # closest to c, but c has b nearer
    }
    ids = list(vectors)
    vibe, _, _ = similarity_matrices(ids, vectors, {})
    neighbours = plot_neighbours(ids, vibe, k=1)

    assert neighbours["a"] == {"b"}  # a's top 1 is b, and b's is a
    assert neighbours["b"] == {"a", "c"}  # c's top 1 is b
    assert neighbours["c"] == {"b", "far"}  # far's top 1 is c, so c links back
    assert neighbours["far"] == {"c"}


def test_shared_star_beats_shared_bit_part():
    films = [
        film("P", ["star"]),
        film("Q", ["star"]),
        film("R", ["extra"]),
        film("T", ["extra"]),
    ]
    graph = build_graph(films, starring={"P": ["Person star"], "Q": ["Person star"]})

    idf = math.log(4 / 2)
    assert graph["edges"]["P"]["Q"]["strength"] == pytest.approx(idf * 1.0)
    assert graph["edges"]["R"]["T"]["strength"] == pytest.approx(idf * 0.15)


def test_role_weights():
    assert role_weight({"director"}, False, False) == 1.0
    assert role_weight({"cast"}, True, True) == 1.0
    assert role_weight({"cast"}, True, False) == 0.5
    assert role_weight({"cast"}, False, False) == 0.15


def test_weights_come_from_the_data():
    weights = person_weights([film(fid, cast) for fid, cast in PEOPLE.items()])
    assert weights["q1"] == pytest.approx(math.log(9 / 2))


def test_unreachable_pair_returns_empty(graph):
    assert find_chains(graph, "S", "U") == []
    assert chain_tier(graph, "S", "U") is None


def test_start_equals_end_raises(graph):
    with pytest.raises(ValueError, match="different"):
        find_chains(graph, "S", "S")


def test_unknown_film_raises(graph):
    with pytest.raises(ValueError, match="Unknown film"):
        find_chains(graph, "S", "nope")


def test_genre_changes_ranking_only_modestly():
    # Neighbours of X with known plot cosines: P 0.5, Q 0.3, R 0.1.
    vectors = {
        "X": unit(1, 0, 0),
        "P": unit(0.5, math.sqrt(0.75), 0),
        "Q": unit(0.3, 0, math.sqrt(0.91)),
        "R": unit(0.1, -math.sqrt(0.99), 0),
    }
    ids = list(vectors)
    no_genres = similarity_matrices(ids, vectors, {})[0][0]
    genres = {"X": {"drama"}, "Q": {"drama"}, "R": {"drama"}}  # P shares none
    with_genres = similarity_matrices(ids, vectors, genres)[0][0]

    def ranking(row):
        return sorted(ids[1:], key=lambda f: -row[ids.index(f)])

    assert ranking(no_genres) == ["P", "Q", "R"]
    # A full genre match lifts Q (0.3 plot) just past P (0.5 plot)...
    assert ranking(with_genres) == ["Q", "P", "R"]
    assert with_genres[2] == pytest.approx(PLOT_WEIGHT * 0.3 + GENRE_WEIGHT)
    # ...but can't rescue R (0.1 plot): genre is worth at most 0.2.
    assert with_genres[3] < with_genres[1]


def test_three_chains_share_no_middle_film(monkeypatch):
    # Three parallel routes S-Ai-Bi-Ci-E, fully cross-linked (any A to any B,
    # any B to any C), so 27 chains exist and most share middle films.
    # Route 1 sits nearest the ideal points, so its films appear in many of the
    # next-best chains too.
    people, vectors, pairs = {"S": [], "E": []}, dict(VECTORS), []
    for i in (1, 2, 3):
        lift = 0.1 * i
        vectors[f"A{i}"] = unit(0.75, 0.25, 1.2 + lift)
        vectors[f"B{i}"] = unit(0.5, 0.5, -1.2 - lift)
        vectors[f"C{i}"] = unit(0.25, 0.75, 1.2 + lift)
        people.update({f"A{i}": [], f"B{i}": [], f"C{i}": []})
        pairs += [("S", f"A{i}"), (f"C{i}", "E")]
        for j in (1, 2, 3):
            pairs += [(f"A{i}", f"B{j}"), (f"B{i}", f"C{j}")]
    graph = make_graph(monkeypatch, pairs, people=people, vectors=vectors)

    chains = find_chains(graph, "S", "E", k=3)

    assert len(chains) == 3
    middles = [set(c["films"][1:4]) for c in chains]
    assert not (middles[0] & middles[1] or middles[0] & middles[2])
    assert not middles[1] & middles[2]
    assert chains[0]["films"] == find_chains(graph, "S", "E", k=1)[0]["films"]
    assert chains[0]["films"] == ["S", "A1", "B1", "C1", "E"]


# --- Popularity: well-known middle films are favoured ---

TWIN_VECTORS = {**VECTORS, "A2": VECTORS["A"]}  # A2 is A's double: same vibe
TWIN_PEOPLE = {**PEOPLE, "A2": []}
TWIN_PLOT = [*ALL_PLOT, ("S", "A2"), ("A2", "B")]


def twin_graph(monkeypatch, popularity):
    graph = make_graph(monkeypatch, TWIN_PLOT, people=TWIN_PEOPLE, vectors=TWIN_VECTORS)
    graph["popularity"] = popularity
    return graph


@pytest.mark.parametrize(("a", "a2", "winner"), [(0.2, 0.9, "A2"), (0.9, 0.2, "A")])
def test_with_equal_vibe_the_more_popular_film_wins(monkeypatch, a, a2, winner):
    graph = twin_graph(monkeypatch, {"A": a, "A2": a2, "B": 0.5, "C": 0.5})
    chain = find_chains(graph, "S", "E", k=1, popularity_weight=0.2)[0]
    assert chain["films"][1] == winner


def test_obscure_film_still_wins_when_it_is_the_only_route(monkeypatch):
    graph = make_graph(monkeypatch, ALL_PLOT)
    graph["popularity"] = {"A": 0.0, "B": 0.0, "C": 0.0, "X": 1.0, "Y": 1.0, "Z": 1.0}
    chain = find_chains(graph, "S", "E", k=1, popularity_weight=0.5)[0]
    assert chain["films"] == PLOT_ROUTE  # the famous X-Y-Z route needs 4 fallbacks


def test_endpoints_are_never_penalised(monkeypatch):
    graph = make_graph(monkeypatch, ALL_PLOT)
    closeness = graph_module._closeness_to_ideal(graph, "S", "E")
    obscurity = np.zeros(len(graph["index"]))

    def cost(ends_obscurity):
        o = obscurity.copy()
        for end in ("S", "E"):
            o[graph["index"][end]] = ends_obscurity
        found = graph_module._cheapest_chain(graph, "S", "E", closeness, set(), 2, o)
        return found[0]

    assert cost(0.0) == cost(5.0)


def test_popularity_is_log_sitelinks_scaled_0_to_1():
    films = [
        {"id": "a", "sitelinks": 1},
        {"id": "b", "sitelinks": 10},
        {"id": "c", "sitelinks": 100},
    ]
    assert popularity_scores(films) == {"a": 0.0, "b": 0.5, "c": 1.0}


# --- One film per series or franchise ---


def series_graph(monkeypatch, series=None, franchises=None):
    """The twin world, with A (well known) preferred over its double A2."""
    monkeypatch.setattr(graph_module, "plot_neighbours", hand_plot_links(TWIN_PLOT))
    series = series or {}
    films = [film(f, cast, series.get(f, ())) for f, cast in TWIN_PEOPLE.items()]
    starring = {f: [f"Person {p}" for p in cast] for f, cast in TWIN_PEOPLE.items()}
    graph = build_graph(
        films, starring=starring, vectors=TWIN_VECTORS, franchises=franchises
    )
    graph["popularity"] = {"A": 0.9, "A2": 0.2, "B": 0.5, "C": 0.5}
    return graph


def first_film(graph):
    return find_chains(graph, "S", "E", k=1, popularity_weight=0.2)[0]["films"][1]


def test_without_a_shared_series_the_well_known_film_wins(monkeypatch):
    assert first_film(series_graph(monkeypatch)) == "A"


def test_no_two_middle_films_share_a_series(monkeypatch):
    # A and C aren't neighbours, so the link guard alone wouldn't stop them.
    graph = series_graph(monkeypatch, series={"A": ["hp"], "C": ["hp"]})
    assert first_film(graph) == "A2"


def test_no_middle_film_shares_a_series_with_an_end(monkeypatch):
    graph = series_graph(monkeypatch, series={"A": ["hp"], "E": ["hp"]})
    assert first_film(graph) == "A2"


def test_a_shared_franchise_counts_like_a_series(monkeypatch):
    graph = series_graph(
        monkeypatch, franchises={"franchises": {"A": ["ww"], "C": ["ww"]}}
    )
    assert first_film(graph) == "A2"


def test_studio_catalogues_are_not_series(monkeypatch):  # two Pixar films are fine
    graph = series_graph(
        monkeypatch, series={"A": ["list of Pixar films"], "C": ["list of Pixar films"]}
    )
    assert first_film(graph) == "A"


@pytest.mark.parametrize(
    ("name", "catalogue"),
    [
        ("list of Pixar films", True),
        ("Walt Disney Animation Studios feature film", True),
        ("BBC's 100 Greatest Films of the 21st Century", True),
        ("Disney Renaissance", True),
        ("Marvel Cinematic Universe", True),
        ("The Infinity Saga", True),
        ("Marvel Cinematic Universe Phase Three", True),
        ("Spider-Man in film", False),
        ("Harry Potter", False),
        ("Wizarding World", False),
        ("Kung Fu Panda", False),
        ("Toy Story", False),
    ],
)
def test_is_not_series(name, catalogue):
    assert is_not_series(name) is catalogue


def test_sequel_titles_clash_but_remakes_do_not():
    def film_named(film_id, label, year):
        return {"id": film_id, "label": label, "year": year, "series": []}

    keys = series_keys(
        [
            film_named("t1", "Toy Story", 1995),
            film_named("t3", "Toy Story 3", 2010),
            film_named("a1", "Alice in Wonderland", 1951),
            film_named("a2", "Alice in Wonderland", 2010),
            film_named("c1", "Cinderella", 1950),
            film_named("c2", "Cinderella II: Dreams Come True", 2001),
            film_named("c3", "Cinderella", 2015),
        ]
    )
    assert keys["t1"] & keys["t3"]
    assert not keys.get("a1", set()) & keys.get("a2", set())
    assert keys["c1"] & keys["c2"]  # the sequel follows the 1950 film...
    assert not keys.get("c2", set()) & keys.get("c3", set())  # ...not the remake


def test_a_wikidata_follows_pair_counts_like_a_series(monkeypatch):
    graph = series_graph(monkeypatch, franchises={"follows": [["A", "C"]]})
    assert first_film(graph) == "A2"


@pytest.mark.parametrize(
    ("label", "stem"),
    [
        ("Toy Story 3", "toy story"),
        ("Gladiator II", "gladiator"),
        ("Hostel: Part II", "hostel"),
        ("Sherlock Holmes: A Game of Shadows", "sherlock holmes"),
        ("Terminator 2: Judgment Day", "terminator"),
        ("The Rescuers", "rescuers"),
    ],
)
def test_title_stems_find_what_a_sequel_follows(label, stem):
    assert stem in title_stems(label)


def test_title_stems_leave_unrelated_titles_apart():
    assert not title_stems("American Psycho") & title_stems("Psycho")
    assert not title_stems("Seven Samurai") & title_stems("Seven")
    assert not title_stems("Apollo 13") & title_stems("Gravity")


def test_title_rule_trusts_wikidata_on_reboots():
    raimi = [{"id": "raimi", "name": "Spider-Man trilogy"}]
    mcu = [{"id": "mcu-sm", "name": "Spider-Man"}]
    keys = series_keys(
        [
            {"id": "s1", "label": "Spider-Man", "year": 2002, "series": raimi},
            {
                "id": "s2",
                "label": "Spider-Man: Homecoming",
                "year": 2017,
                "series": mcu,
            },
        ]
    )
    assert not keys["s1"] & keys["s2"]
