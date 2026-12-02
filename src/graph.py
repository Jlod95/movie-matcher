"""Link films that share people, and find 5-film chains between two films.

Links: two films are linked if they share at least one person (director,
writer or cast, voice roles included). Each shared person contributes
IDF x role weight, and a link's strength is the sum of those contributions.
  - IDF = log(N / films they appear in): someone in 2 of 200 films
    (log 100 = 4.6) says far more than someone in 20 (log 10 = 2.3).
  - Role weight: how central they were. Director or writer of either film 1.0;
    in both films' Wikipedia "Starring" lists 1.0; starring in one only 0.5;
    otherwise (bit parts in both) 0.15.

Chains: start -> 3 middle films -> end, all distinct, every step a link. A
chain is usable only if
  - no link is in the bottom 10% of all link strengths, and
  - no two consecutive films are sequel-like: in the same film series
    (Wikidata P179), or with plots more similar than 0.6 (centred cosine).
Usable chains are ranked by vibe score: how close each middle film's plot
vector is to its ideal point 25%, 50% and 75% of the way from start to end.
"""

import heapq
import math
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations, pairwise

import numpy as np

ROLES = {"directors": "director", "writers": "writer", "cast": "cast"}
WEAK_LINK_PERCENTILE = 10
IDEAL_POSITIONS = (0.25, 0.5, 0.75)
SEQUEL_VIBE = 0.6  # consecutive films with plots this similar count as sequels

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


def build_graph(
    films: list[dict],
    starring: dict[str, list[str]] | None = None,
    vectors: dict[str, np.ndarray] | None = None,
) -> dict:
    """Return {"films", "edges", "min_strength", "usable", "vectors"}.

    `starring` maps film id -> Wikipedia "Starring" names (for role weights);
    `vectors` maps film id -> mean-centred unit plot vector (for vibe).

    edges[a][b] is {"people": [{id, name, role, weight, role_weight,
    contribution}], "strength": float}, people strongest first; edges[a][b]
    and edges[b][a] are the same object. A person's role lists every role they
    had in either film, e.g. "director, writer"; weight is their IDF.
    min_strength is the 10th percentile of link strengths; usable[a] is the set
    of neighbours a chain may step to from a (strong enough, not sequel-like).
    """
    weights = person_weights(films)
    people = {film["id"]: _people(film) for film in films}
    starring = starring or {}
    stars = {
        film_id: {normalise_name(name) for name in names}
        for film_id, names in starring.items()
    }
    vectors = vectors or {}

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

    # Each link once (a < b) for the percentile.
    strengths = [
        e["strength"] for a, nb in edges.items() for b, e in nb.items() if a < b
    ]
    min_strength = (
        float(np.percentile(strengths, WEAK_LINK_PERCENTILE)) if strengths else 0.0
    )
    # Only true film series count; a series without the flag is treated as one.
    series = {
        f["id"]: {s["id"] for s in f.get("series", []) if s.get("film_series", True)}
        for f in films
    }

    def sequel_like(a: str, b: str) -> bool:
        if series[a] & series[b]:
            return True
        if a in vectors and b in vectors:
            return float(vectors[a] @ vectors[b]) > SEQUEL_VIBE
        return False

    # Strictly below the 10th percentile is dropped: many links tie at exactly
    # one shared person, and dropping all ties could remove far more than 10%.
    usable = {
        a: {
            b
            for b, edge in neighbours.items()
            if edge["strength"] >= min_strength and not sequel_like(a, b)
        }
        for a, neighbours in edges.items()
    }
    return {
        "films": {film["id"]: film for film in films},
        "edges": edges,
        "min_strength": min_strength,
        "usable": usable,
        "vectors": vectors,
    }


def _check_ends(graph: dict, start_id: str, end_id: str) -> None:
    for film_id in (start_id, end_id):
        if film_id not in graph["edges"]:
            raise ValueError(f"Unknown film id: {film_id!r}")
    if start_id == end_id:
        raise ValueError("Start and end must be different films.")


def has_chain(graph: dict, start_id: str, end_id: str) -> bool:
    """True if at least one usable chain exists (faster than find_chains)."""
    _check_ends(graph, start_id, end_id)
    usable = graph["usable"]
    for a in usable[start_id] - {end_id}:
        for c in usable[end_id] - {start_id, a}:
            if (usable[a] & usable[c]) - {start_id, end_id}:
                return True
    return False


def find_chains(graph: dict, start_id: str, end_id: str, k: int = 3) -> list[dict]:
    """Top `k` usable chains start -> a -> b -> c -> end, best vibe score first.

    Uses the graph's plot vectors (mean-centred, unit length). The vibe score
    is the average cosine of a, b, c to the points 25%, 50%, 75% of the way
    from start to end. Each chain: {"films": [5 ids], "links": [4 edges],
    "ideal_similarity": [3 cosines], "step_similarity": [4 cosines],
    "vibe": float, "weakest": float}.
    """
    _check_ends(graph, start_id, end_id)
    usable, vectors = graph["usable"], graph["vectors"]
    for film_id in (start_id, end_id):
        if film_id not in vectors:
            raise ValueError(f"No plot vector for film {film_id!r}")
    s, e = vectors[start_id], vectors[end_id]

    # Cosine of every film to each ideal point, computed once per (start, end).
    ids = [i for i in graph["films"] if i in vectors]
    matrix = np.stack([vectors[i] for i in ids])
    to_ideal = []
    for t in IDEAL_POSITIONS:
        point = (1 - t) * s + t * e
        norm = np.linalg.norm(point)
        cosines = matrix @ point / norm if norm > 0 else np.zeros(len(ids))
        to_ideal.append(dict(zip(ids, cosines.tolist())))
    near_25, near_50, near_75 = to_ideal

    def candidates():
        for a in usable[start_id] - {end_id}:
            if a not in vectors:
                continue
            for c in usable[end_id] - {start_id, a}:
                if c not in vectors:
                    continue
                middle = (usable[a] & usable[c]) - {start_id, end_id}
                # Only the best k middles for this (a, c) can make the top k.
                for b in heapq.nlargest(
                    k, (b for b in middle if b in vectors), key=near_50.get
                ):
                    vibe = (near_25[a] + near_50[b] + near_75[c]) / 3
                    yield vibe, (start_id, a, b, c, end_id)

    chains = []
    for vibe, path in heapq.nlargest(k, candidates(), key=lambda c: c[0]):
        links = [graph["edges"][x][y] for x, y in pairwise(path)]
        chains.append(
            {
                "films": list(path),
                "links": links,
                "ideal_similarity": [
                    near_25[path[1]],
                    near_50[path[2]],
                    near_75[path[3]],
                ],
                "step_similarity": [
                    float(vectors[x] @ vectors[y]) for x, y in pairwise(path)
                ],
                "vibe": vibe,
                "weakest": min(link["strength"] for link in links),
            }
        )
    return chains
