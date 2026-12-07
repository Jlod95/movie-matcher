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

Chains: start -> 3 middle films -> end, all distinct, every step a link,
and at most one film per series or franchise: no middle film may share a
series or franchise (src/franchise.py) with any other film in the chain,
ends included.
A "fallback" is a step that is a people link only. Chains are found by a
shortest-path search over (film, step) states: moving to the film at step i
costs how far it is from its ideal point i/4 of the way from start to end
(plot and genre, same weights), plus POPULARITY_WEIGHT x (1 - popularity) so
well-known films are favoured (src/popularity.py; ends are never penalised),
plus FALLBACK_PENALTY per fallback link. The
penalty outweighs any distance, so chains with 0 fallbacks are preferred;
only if none exist are chains with 1 allowed, then 2 (MAX_FALLBACKS). The top
3 share no middle film.

Building the links needs every pair's similarity, so it's done once per
catalogue (build_links -> links.json); the app only loads the result.
"""

import hashlib
import heapq
import json
import math
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

from src.config import (
    FALLBACK_PENALTY,
    GENRE_WEIGHT,
    PLOT_WEIGHT,
    POPULARITY_WEIGHT,
)
from src.franchise import load_franchises, series_keys
from src.popularity import load_popularity, popularity_scores
from src.vibe import genre_overlap, load_snapshot, similarity_matrices

ROLES = {"directors": "director", "writers": "writer", "cast": "cast"}
MEANINGFUL_ROLE_WEIGHT = 0.5  # a people link needs someone at least this central
IDEAL_POSITIONS = (0.25, 0.5, 0.75)
SEQUEL_VIBE = 0.6  # consecutive films with plots this similar count as sequels
VIBE_K = 10
MAX_EXPANSIONS = 4  # per (film, step) state in the chain search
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
            edge["people"].sort(key=lambda p: (-p["contribution"], p["id"]))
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
    franchises: dict | None = None,
) -> dict:
    """Return {"films", "edges", "links", "vectors", "genres", "index",
    "matrix", "similarity", "popularity", "series_keys"}.

    `starring` maps film id -> Wikipedia "Starring" names (for role weights);
    `vectors` maps film id -> mean-centred unit plot vector. Genres come from
    each film's "genres" list.
    edges: every pair sharing anyone (see people_edges), guards not applied.
    links[a][b]: the usable links, {"match", "plot_similarity",
    "genre_overlap", "people"}. match is the vibe similarity if the pair is a
    plot-neighbour link, else None; people is the edge if it's a meaningful
    people link, else None. Sequel-like pairs are left out.
    index/matrix: row of each film's plot vector (films with a plot only).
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
        "popularity": popularity_scores(films) if films else {},
        "series_keys": series_keys(films, franchises),
        "edges": edges,
        "links": links,
        "vectors": vectors,
        "genres": genres,
        "index": index,
        "matrix": np.stack([vectors[i] for i in ids]) if ids else np.zeros((0, 0)),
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


def _closeness_to_ideal(graph: dict, start_id: str, end_id: str) -> np.ndarray:
    """Row t (25%, 50%, 75%): how close each film is to the ideal point t of
    the way from start to end, one column per film in graph["index"] order.

    Plot part: cosine to the point t of the way from start to end. Genre part:
    the ideal film shares genres with start and end in proportion, so it's
    (1 - t) x overlap with start + t x overlap with end. Combined with the
    same weights as link similarity.
    """
    index, matrix, genres = graph["index"], graph["matrix"], graph["genres"]
    s, e = matrix[index[start_id]], matrix[index[end_id]]
    with_start = np.array([genre_overlap(genres[i], genres[start_id]) for i in index])
    with_end = np.array([genre_overlap(genres[i], genres[end_id]) for i in index])

    rows = []
    for t in IDEAL_POSITIONS:
        point = (1 - t) * s + t * e
        norm = np.linalg.norm(point)
        plot = matrix @ point / norm if norm > 0 else np.zeros(len(index))
        rows.append(
            PLOT_WEIGHT * plot + GENRE_WEIGHT * ((1 - t) * with_start + t * with_end)
        )
    return np.array(rows)


def _cheapest_chain(
    graph: dict,
    start_id: str,
    end_id: str,
    closeness: np.ndarray,
    banned: set[str],
    max_fallbacks: int,
    obscurity: np.ndarray,
) -> tuple[float, int, tuple[str, ...]] | None:
    """Shortest path over (film, step) states, Dijkstra-style.

    Moving to a middle film at step i costs 1 - its closeness to the ideal
    point i/4 of the way along, plus its obscurity cost (POPULARITY_WEIGHT x
    (1 - popularity), per graph["index"] row), plus FALLBACK_PENALTY if the
    step is a fallback link. Labels carry their path so films can't repeat
    and no two share a series (`keys`, film id -> series/franchise ids). A
    state is expanded at most MAX_EXPANSIONS times: the path into it decides
    which later films clash, so the next-best paths are kept as spares.
    Returns (cost, fallbacks, path) or None.
    """
    links, index = graph["links"], graph["index"]
    keys = graph.get("series_keys", {})
    none: frozenset = frozenset()
    end_keys = keys.get(end_id, none)
    to_end = links[end_id].keys()
    heap = [(0.0, 0, (start_id,))]
    expanded = Counter()
    while heap:
        cost, fallbacks, path = heapq.heappop(heap)
        here, step = path[-1], len(path) - 1
        if step == 4:
            return cost, fallbacks, path
        if expanded[here, step] == MAX_EXPANSIONS:
            continue
        expanded[here, step] += 1
        taken = end_keys.union(*(keys.get(f, none) for f in path))

        if step == 3:
            options = (end_id,)
        elif step == 2:  # the step-3 film must link to the end
            options = links[here].keys() & to_end
        else:
            options = links[here].keys()
        for nxt in options:
            if step < 3 and (
                nxt in (start_id, end_id)
                or nxt in banned
                or nxt in path
                or nxt not in index
                or not taken.isdisjoint(keys.get(nxt, none))
            ):
                continue
            fallback = is_fallback(links[here][nxt])
            if fallbacks + fallback > max_fallbacks:
                continue
            if step == 3:  # the end film: never penalised
                distance = 0.0
            else:
                row = index[nxt]
                distance = max(1.0 - closeness[step, row], 0.0) + obscurity[row]
            heapq.heappush(
                heap,
                (
                    cost + distance + FALLBACK_PENALTY * fallback,
                    fallbacks + fallback,
                    (*path, nxt),
                ),
            )
    return None


def find_chains(
    graph: dict,
    start_id: str,
    end_id: str,
    k: int = 3,
    max_fallbacks: int = MAX_FALLBACKS,
    popularity_weight: float = POPULARITY_WEIGHT,
) -> list[dict]:
    """Up to `k` chains from the lowest fallback tier that has any.

    popularity_weight: cost per middle film of POPULARITY_WEIGHT x
    (1 - popularity); films without a score count as popularity 0.

    The cheapest chain first, then the cheapest that shares no middle film
    with any already picked (its middle films are banned and the search
    rerun), and so on. FALLBACK_PENALTY outweighs any vibe distance, so the
    cheapest chain always has the fewest fallbacks; later picks must match it.
    Each chain: {"films": [5 ids], "links": [4 links], "fallbacks": int,
    "ideal_similarity": [3 scores], "step_similarity": [4 vibe similarities],
    "vibe": float}.
    """
    _check_ends(graph, start_id, end_id)
    index = graph["index"]
    for film_id in (start_id, end_id):
        if film_id not in index:
            raise ValueError(f"No plot vector for film {film_id!r}")
    closeness = _closeness_to_ideal(graph, start_id, end_id)
    popularity = graph.get("popularity", {})
    obscurity = popularity_weight * (
        1.0 - np.array([popularity.get(film_id, 0.0) for film_id in index])
    )

    picked, banned = [], set()
    while len(picked) < k:
        found = _cheapest_chain(
            graph, start_id, end_id, closeness, banned, max_fallbacks, obscurity
        )
        if found is None or (picked and found[1] != picked[0][1]):
            break
        picked.append(found)
        banned |= set(found[2][1:4])

    chains = []
    for _, fallbacks, path in picked:
        ideal = [float(closeness[i, index[f]]) for i, f in enumerate(path[1:4])]
        links = [graph["links"][x][y] for x, y in pairwise(path)]
        chains.append(
            {
                "films": list(path),
                "links": links,
                "fallbacks": fallbacks,
                "ideal_similarity": ideal,
                "step_similarity": [
                    PLOT_WEIGHT * (link["plot_similarity"] or 0.0)
                    + GENRE_WEIGHT * link["genre_overlap"]
                    for link in links
                ],
                "vibe": sum(ideal) / 3,
            }
        )
    return chains


def link_evidence(graph: dict, a: str, b: str) -> dict:
    """What links films a and b, for people to read: the scores, the shared
    genres (a's names) and the shared people with their roles."""
    films, link = graph["films"], graph["links"][a][b]
    genres_b = {g["id"] for g in films[b]["genres"]}
    people = link["people"]["people"] if link["people"] else []
    return {
        "plot_match": link["match"],
        "plot_similarity": link["plot_similarity"],
        "genre_overlap": link["genre_overlap"],
        "shared_genres": [g["name"] for g in films[a]["genres"] if g["id"] in genres_b],
        "shared_people": [{"name": p["name"], "role": p["role"]} for p in people],
    }


def chain_tier(
    graph: dict, start_id: str, end_id: str, max_fallbacks: int = MAX_FALLBACKS
) -> int | None:
    """Fewest fallback links any chain needs (0, 1 or 2), or None if no chain."""
    chains = find_chains(graph, start_id, end_id, k=1, max_fallbacks=max_fallbacks)
    return chains[0]["fallbacks"] if chains else None


# --- Precomputed links: built once from a catalogue, loaded by the app ---

LINKS_FORMAT = 1


def source_hash(catalogue: Path) -> str:
    """SHA-256 of the catalogue's films.json and vibe.npz."""
    digest = hashlib.sha256()
    for name in ("films.json", "vibe.npz"):
        digest.update((catalogue / name).read_bytes())
    return digest.hexdigest()


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def save_links(graph: dict, path: Path, source: str) -> None:
    """Write graph["links"] compactly: one row per pair,
    [a, b, match, plot_similarity, genre_overlap, people or null], where
    people is [[name, role, role_weight], ...], strongest first."""
    rows = []
    for a, neighbours in graph["links"].items():
        for b, link in neighbours.items():
            if a < b:
                people = link["people"]
                rows.append(
                    [
                        a,
                        b,
                        _round(link["match"]),
                        _round(link["plot_similarity"]),
                        _round(link["genre_overlap"]),
                        people
                        and [
                            [p["name"], p["role"], p["role_weight"]]
                            for p in people["people"]
                        ],
                    ]
                )
    payload = {
        "format": LINKS_FORMAT,
        "vibe_k": VIBE_K,
        "source_hash": source,
        "links": sorted(rows, key=lambda row: (row[0], row[1])),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def build_links(catalogue: Path) -> dict:
    """Build the graph for a catalogue folder and save links.json beside it."""
    data = json.loads((catalogue / "films.json").read_text(encoding="utf-8"))
    snapshot = load_snapshot(catalogue / "vibe.npz")
    vectors = dict(zip(snapshot["ids"], snapshot["vectors"]))
    graph = build_graph(data["films"], starring=data["starring"], vectors=vectors)
    save_links(graph, catalogue / "links.json", source_hash(catalogue))
    return graph


def load_graph(catalogue: Path) -> dict:
    """Load a catalogue and its precomputed links.json: no similarity matrices.

    Returns {"films", "starring", "links", "genres", "index", "matrix",
    "popularity", "series_keys"}, enough for find_chains. Fails if links.json was built from different data.
    """
    data = json.loads((catalogue / "films.json").read_text(encoding="utf-8"))
    stored = json.loads((catalogue / "links.json").read_text(encoding="utf-8"))
    if stored["format"] != LINKS_FORMAT or stored["source_hash"] != source_hash(
        catalogue
    ):
        raise ValueError(f"{catalogue / 'links.json'} is stale: rerun build_links.py")
    snapshot = load_snapshot(catalogue / "vibe.npz")

    films = data["films"]
    links = {f["id"]: {} for f in films}
    for a, b, match, plot, genre, people in stored["links"]:
        links[a][b] = links[b][a] = {
            "match": match,
            "plot_similarity": plot,
            "genre_overlap": genre,
            "people": people
            and {
                "people": [
                    {"name": n, "role": r, "role_weight": w} for n, r, w in people
                ]
            },
        }
    return {
        "films": {f["id"]: f for f in films},
        "starring": data["starring"],
        "links": links,
        "genres": {f["id"]: {g["id"] for g in f.get("genres", [])} for f in films},
        "index": {film_id: row for row, film_id in enumerate(snapshot["ids"])},
        "matrix": snapshot["vectors"],
        "popularity": load_popularity(catalogue),
        "series_keys": series_keys(films, load_franchises(catalogue)),
    }
