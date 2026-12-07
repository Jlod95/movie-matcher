"""Daily Challenge: guess the three hidden films in a five-film chain.

Puzzles are built ahead of time by scripts/make_daily.py from the POOL_SIZE
best-known films (most Wikipedia sitelinks) and saved, with their clues, to
data/derived/daily/puzzles.json. The live site only reads that file: no LLM
calls. This module holds what both sides need: the pool, the title-leak check
for clues, the plain fallback clue, guess checking and the London date.
"""

import json
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

POOL_SIZE = 500
GUESSES_PER_SLOT = 3
LONDON = ZoneInfo("Europe/London")
ARTICLES = ("the ", "a ", "an ")


def london_today() -> date:
    return datetime.now(LONDON).date()


def daily_pool(graph: dict, size: int = POOL_SIZE) -> list[str]:
    """The `size` films with the most Wikipedia sitelinks. Each needs a plot
    vector and a real English title (Wikidata gives the bare ID otherwise)."""
    films = graph["films"]
    ranked = sorted(
        (f for f in films if f in graph["index"] and films[f]["label"] != f),
        key=lambda f: (-films[f].get("sitelinks", 0), f),
    )
    return ranked[:size]


def normalise(text: str) -> str:
    """Lower case, no accents, '&' as 'and', punctuation as spaces."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()
    plain = plain.replace("&", " and ")
    return " ".join(re.sub(r"[^0-9a-z]+", " ", plain).split())


def _without_article(text: str) -> str:
    for article in ARTICLES:
        if text.startswith(article) and len(text) > len(article) + 3:
            return text[len(article) :]
    return text


def title_forms(title: str) -> set[str]:
    """Ways a clue could give a title away: the whole title, without a
    leading article, and the part before a colon ("Star Wars" in
    "Star Wars: Episode IV - A New Hope")."""
    forms = set()
    for part in (title, title.split(":")[0]):
        whole = normalise(part)
        if len(whole) >= 2:
            forms |= {whole, _without_article(whole)}
    return forms


def leaks(clue: str, titles: list[str]) -> bool:
    """True if `clue` contains any of `titles` as whole words, ignoring case,
    accents and punctuation."""
    text = f" {normalise(clue)} "
    return any(f" {form} " in text for title in titles for form in title_forms(title))


def check_guess(guess: str, answer_id: str, answer_title: str) -> bool:
    """A guess is right if it's the answer's film ID, or its title ignoring
    case, accents, punctuation, a leading "The/A/An" and a "(1995)" year."""
    guess = guess.strip()
    if guess == answer_id:
        return True
    guess = re.sub(r"\s*\(\d{4}\)\s*$", "", guess)
    return _without_article(normalise(guess)) == _without_article(
        normalise(answer_title)
    ) and bool(normalise(guess))


def genre_word(name: str) -> str:
    """'crime film' -> 'crime'."""
    return name.removesuffix(" film")


def fallback_clue(evidence: dict, neighbour: str, hidden_titles: list[str]) -> str:
    """A plain clue from the link's facts, for when the LLM's clue is unusable.
    `neighbour` is a visible film's title or "the previous film"/"the next film"."""
    people, genres = evidence["shared_people"], evidence["shared_genres"]
    options = []
    if people:
        person = people[0]
        roles = person["role"].split(", ")
        if "director" in roles:
            options.append(f"Shares its director, {person['name']}, with {neighbour}.")
        elif "writer" in roles:
            options.append(f"Shares a writer, {person['name']}, with {neighbour}.")
        else:
            options.append(f"Shares a star, {person['name']}, with {neighbour}.")
    if genres:
        options.append(f"Like {neighbour}, it's a {genre_word(genres[0])} film.")
    options.append(f"Linked to {neighbour} by story and feel.")
    for clue in options:
        if not leaks(clue, hidden_titles):
            return clue
    return options[-1]


def load_puzzles(path: Path) -> dict:
    """{"puzzles": [...], ...} from puzzles.json, or no puzzles if it's missing."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"puzzles": []}


def puzzle_for(puzzles: dict, day: date) -> dict | None:
    """The puzzle scheduled for `day`, or None."""
    wanted = day.isoformat()
    return next((p for p in puzzles["puzzles"] if p["date"] == wanted), None)
