"""Link films by plot (first) or shared people (fallback), and find 5-film chains.

Plot links: two films link if either is in the other's top `vibe_k` (default
10) by vibe similarity = PLOT_WEIGHT x centred plot similarity + GENRE_WEIGHT x
genre overlap (Jaccard on Wikidata genres). The weights live in src/config.py
and are placeholders until human picks tune them.

People links, the fallback: two films share someone meaningful, i.e. at least
one shared person has role weight >= 0.5 (director, writer, or starring in at
least one of the two films). Each shared person contributes IDF x role weight
to the link's strength, and bit parts still show as extra evidence.
  - IDF = log(N / films they appear in): someone in 2 of 200 films
    (log 100 = 4.6) says far more than someone in 20 (log 10 = 2.3).
  - Role weight: director or writer of either film 1.0; in both films'
    Wikipedia "Starring" lists 1.0; starring in one only 0.5; otherwise 0.15.
A pair can be both a plot link and a people link.

Guards, applied to every link: no two linked films may be sequel-like, i.e.
in the same film series (Wikidata P179) or with plots more similar than 0.6.

Chains: start -> 3 middle films -> end, all distinct, every step a link.
A "fallback" is a step that is a people link only. Chains with 0 fallbacks
are preferred; only if none exist are chains with 1 allowed, then 2. Within
that tier, chains are ranked by vibe score: how close each middle film is to
its ideal point 25%, 50% and 75% of the way from start to end (plot and genre,
same weights). The top 3 share no middle film.
"""

import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import combinations, pairwise

import numpy as np

from src.config import GENRE_WEIGHT, PLOT_WEIGHT
from src.vibe import genre_overlap, similarity_matrices

ROLES = {"directors": "director", "writers": "writer", "cast": "cast"}
MEANINGFUL_ROLE_WEIGHT = 0.5  # a people link needs someone at least this central
IDEAL_POSITIONS = (0.25, 0.5, 0.75)
SEQUEL_VIBE = 0.6  # consecutive films with plots this similar count as sequels
VIBE_K = 10
MAX_FALLBACKS = 2

ROLE_WEIGHT_CREW = 1.0  # director or writer of either film
ROLE_WEIGHT_STAR_BOTH = 1.0
ROLE_WEIGHT_STAR_ONE = 0.5
ROLE_WEIGHT_OTHER_CAST = 0.15


def normalise_name(name: str) -> str:
    """Case-, accent- and spacing-insensitive form for matching names."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(plain.casefold().split())


def role_weight(roles: set[str], stars_in_a: bool, stars_in_b: bool) -> float:
    """How central a shared person was; `roles` covers both films."""
    if roles & {"director", "writer"}:
        return ROLE_WEIGHT_CREW
    if stars_in_a and stars_in_b:
        return ROLE_WEIGHT_STAR_BOTH
    if stars_in_a or stars_in_b:
        return ROLE_WEIGHT_STAR_ONE
    return ROLE_WEIGHT_OTHER_CAST


def is_meaningful(edge: dict) -> bool:
    """A people link counts only if someone central to it is shared, not just extras."""
    return any(p["role_weight"] >= MEANINGFUL_ROLE_WEIGHT for p in edge["people"])


def _people(film: dict) -> dict[str, dict]:
    """person id -> {name, roles} for one film; each person once, however many roles."""
    people = {}
    for key, role in ROLES.items():
        for person in film[key]:
            entry = people.setdefault(
                person["id"], {"name": person["name"], "roles": set()}
            )
            entry["roles"].add(role)
    return people


def person_weights(films: list[dict]) -> dict[str, float]:
    """IDF weight per person: log(N / number of films they appear in)."""
    n = len(films)
    film_counts = Counter(pid for film in films for pid in _people(film))
    return {pid: math.log(n / count) for pid, count in film_counts.items()}


def people_edges(
    films: list[dict], starring: dict[str, list[str]] | None = None
) -> dict[str, dict[str, dict]]:
    """edges[a][b] = {"people": [...], "strength"} for every pair sharing anyone.

    Each person: {id, name, role, weight (IDF), role_weight, contribution},
    strongest first. edges[a][b] and edges[b][a] are the same object. A
    person's role lists every role they had in either film.
    """
    weights = person_weights(films)
    people = {film["id"]: _people(film) for film in films}
    stars = {
        film_id: {normalise_name(name) for name in names}
        for film_id, names in (starring or {}).items()
    }

    films_by_person = defaultdict(list)
    for film_id, film_people in people.items():
        for pid in film_people:
            films_by_person[pid].append(film_id)

    edges = {film["id"]: {} for film in films}
    for pid, film_ids in films_by_person.items():
        for a, b in combinations(film_ids, 2):
            if b not in edges[a]:
                edges[a][b] = edges[b][a] = {"people": [], "strength": 0.0}
            edge = edges[a][b]
            name = people[a][pid]["name"]
            roles = people[a][pid]["roles"] | people[b][pid]["roles"]
            key = normalise_name(name)
            rw = role_weight(roles, key in stars.get(a, ()), key in stars.get(b, ()))
            edge["people"].append(
                {
                    "id": pid,
                    "name": name,
                    "role": ", ".join(sorted(roles)),
                    "weight": weights[pid],
                    "role_weight": rw,
                    "contribution": weights[pid] * rw,
                }
            )
            edge["strength"] += weights[pid] * rw

    for neighbours in edges.values():
        for edge in neighbours.values():
            edge["people"].sort(key=lambda p: -p["contribution"])
    return edges


def plot_neighbours(
    ids: list[str], similarity: np.ndarray, k: int
) -> dict[str, set[str]]:
    """a -> films plot-linked to a: b is in a's top k, or a is in b's top k.

    `similarity` is the vibe similarity matrix for `ids` (plot + genre).
    """
    neighbours = {i: set() for i in ids}
    if len(ids) < 2 or k <= 0:
        return neighbours
    similarity = similarity.copy()
    np.fill_diagonal(similarity, -np.inf)
    for row, a in enumerate(ids):
        for col in np.argsort(-similarity[row])[:k]:
            b = ids[col]
            neighbours[a].add(b)
            neighbours[b].add(a)
    return neighbours


def build_graph(
    films: list[dict],
    starring: dict[str, list[str]] | None = None,
    vectors: dict[str, np.ndarray] | None = None,
    vibe_k: int = VIBE_K,
) -> dict:
    """Return {"films", "edges", "links", "vectors", "genres", "similarity"}.

    `starring` maps film id -> Wikipedia "Starring" names (for role weights);
    `vectors` maps film id -> mean-centred unit plot vector. Genres come from
    each film's "genres" list.
    edges: every pair sharing anyone (see people_edges), guards not applied.
    links[a][b]: the usable links, {"match", "plot_similarity",
    "genre_overlap", "people"}. match is the vibe similarity if the pair is a
    plot-neighbour link, else None; people is the edge if it's a meaningful
    people link, else None. Sequel-like pairs are left out.
    similarity: {"index": {id: row}, "vibe", "plot", "genre"} matrices.
    """
    vectors = vectors or {}
    genres = {f["id"]: {g["id"] for g in f.get("genres", [])} for f in films}
    ids = [f["id"] for f in films if f["id"] in vectors]
    if ids:
        vibe_m, plot_m, genre_m = similarity_matrices(ids, vectors, genres)
    else:
        vibe_m = plot_m = genre_m = np.zeros((0, 0))
    index = {film_id: row for row, film_id in enumerate(ids)}
    edges = people_edges(films, starring)
    plot = plot_neighbours(ids, vibe_m, vibe_k)

    # Only true film series count; a series without the flag is treated as one.
    series = {
        f["id"]: {s["id"] for s in f.get("series", []) if s.get("film_series", True)}
        for f in films
    }

    def lookup(matrix: np.ndarray, a: str, b: str) -> float | None:
        if a in index and b in index:
            return float(matrix[index[a], index[b]])
        return None

    def sequel_like(a: str, b: str) -> bool:
        # Plot only: genre overlap says nothing about being a sequel.
        sim = lookup(plot_m, a, b)
        return bool(series[a] & series[b]) or (sim is not None and sim > SEQUEL_VIBE)

    links = {f["id"]: {} for f in films}
    for a, a_links in links.items():
        candidates = plot.get(a, set()) | {
            b for b, edge in edges[a].items() if is_meaningful(edge)
        }
        for b in candidates:
            if b in a_links or sequel_like(a, b):
                continue
            edge = edges[a].get(b)
            a_links[b] = links[b][a] = {
                "match": lookup(vibe_m, a, b) if b in plot.get(a, ()) else None,
                "plot_similarity": lookup(plot_m, a, b),
                "genre_overlap": genre_overlap(genres[a], genres[b]),
                "people": edge if edge and is_meaningful(edge) else None,
            }
    return {
        "films": {film["id"]: film for film in films},
        "edges": edges,
        "links": links,
        "vectors": vectors,
        "genres": genres,
        "similarity": {
            "index": index,
            "vibe": vibe_m,
            "plot": plot_m,
            "genre": genre_m,
        },
    }


def is_fallback(link: dict) -> bool:
    """A step held up only by shared people, not by a plot match."""
    return link["match"] is None


def _check_ends(graph: dict, start_id: str, end_id: str) -> None:
    for film_id in (start_id, end_id):
        if film_id not in graph["links"]:
            raise ValueError(f"Unknown film id: {film_id!r}")
    if start_id == end_id:
        raise ValueError("Start and end must be different films.")


def _paths(
    graph: dict, start_id: str, end_id: str, max_fallbacks: int
) -> Iterator[tuple[int, tuple[str, ...]]]:
    """Every chain start -> a -> b -> c -> end, as (fallback count, path)."""
    links = graph["links"]
    for a, sa in links[start_id].items():
        if a == end_id:
            continue
        fb_a = is_fallback(sa)
        for c, ce in links[end_id].items():
            if c in (start_id, a):
                continue
            fb_ac = fb_a + is_fallback(ce)
            if fb_ac > max_fallbacks:
                continue
            for b in (links[a].keys() & links[c].keys()) - {start_id, end_id}:
                fb = fb_ac + is_fallback(links[a][b]) + is_fallback(links[b][c])
                if fb <= max_fallbacks:
                    yield fb, (start_id, a, b, c, end_id)


def chain_tier(
    graph: dict, start_id: str, end_id: str, max_fallbacks: int = MAX_FALLBACKS
) -> int | None:
    """Fewest fallback links any chain needs (0, 1 or 2), or None if no chain."""
    _check_ends(graph, start_id, end_id)
    best = None
    for fb, _ in _paths(graph, start_id, end_id, max_fallbacks):
        if fb == 0:
            return 0
        best = fb if best is None else min(best, fb)
    return best


def _closeness_to_ideal(graph: dict, start_id: str, end_id: str) -> list[dict]:
    """For t = 25%, 50%, 75%: film id -> how close it is to the ideal point.

    Plot part: cosine to the point t of the way from start to end. Genre part:
    the ideal film shares genres with start and end in proportion, so it's
    (1 - t) x overlap with start + t x overlap with end. Combined with the
    same weights as link similarity.
    """
    vectors, genres = graph["vectors"], graph["genres"]
    s, e = vectors[start_id], vectors[end_id]
    ids = list(graph["similarity"]["index"])
    matrix = np.stack([vectors[i] for i in ids])
    with_start = np.array([genre_overlap(genres[i], genres[start_id]) for i in ids])
    with_end = np.array([genre_overlap(genres[i], genres[end_id]) for i in ids])

    closeness = []
    for t in IDEAL_POSITIONS:
        point = (1 - t) * s + t * e
        norm = np.linalg.norm(point)
        plot = matrix @ point / norm if norm > 0 else np.zeros(len(ids))
        genre = (1 - t) * with_start + t * with_end
        closeness.append(
            dict(zip(ids, (PLOT_WEIGHT * plot + GENRE_WEIGHT * genre).tolist()))
        )
    return closeness


def find_chains(
    graph: dict,
    start_id: str,
    end_id: str,
    k: int = 3,
    max_fallbacks: int = MAX_FALLBACKS,
) -> list[dict]:
    """Up to `k` chains from the lowest fallback tier that has any.

    Picked greedily by vibe score: the best chain, then the best that shares
    no middle film with any already picked, and so on.
    Each chain: {"films": [5 ids], "links": [4 links], "fallbacks": int,
    "ideal_similarity": [3 scores], "step_similarity": [4 vibe similarities],
    "vibe": float}.
    """
    _check_ends(graph, start_id, end_id)
    index = graph["similarity"]["index"]
    for film_id in (start_id, end_id):
        if film_id not in index:
            raise ValueError(f"No plot vector for film {film_id!r}")
    near_25, near_50, near_75 = _closeness_to_ideal(graph, start_id, end_id)

    tiers = defaultdict(list)
    for fb, path in _paths(graph, start_id, end_id, max_fallbacks):
        _, a, b, c, _ = path
        if a in index and b in index and c in index:
            vibe = (near_25[a] + near_50[b] + near_75[c]) / 3
            tiers[fb].append((vibe, path))
    if not tiers:
        return []

    fallbacks = min(tiers)
    picked, used = [], set()
    for vibe, path in sorted(tiers[fallbacks], key=lambda c: -c[0]):
        middles = set(path[1:4])
        if middles & used:
            continue
        picked.append((vibe, path))
        used |= middles
        if len(picked) == k:
            break

    vibe_m = graph["similarity"]["vibe"]
    return [
        {
            "films": list(path),
            "links": [graph["links"][x][y] for x, y in pairwise(path)],
            "fallbacks": fallbacks,
            "ideal_similarity": [near_25[path[1]], near_50[path[2]], near_75[path[3]]],
            "step_similarity": [
                float(vibe_m[index[x], index[y]]) for x, y in pairwise(path)
            ],
            "vibe": vibe,
        }
        for vibe, path in picked
    ]
