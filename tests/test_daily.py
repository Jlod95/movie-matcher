"""Daily Challenge: clue leak checks, puzzle by date, guess checking, API."""

from datetime import date

import pytest
from fastapi.testclient import TestClient

from src import app as app_module
from src import daily
from src.app import DAILY_PUZZLES, app, state
from src.daily import check_guess, fallback_clue, leaks, load_puzzles, puzzle_for

# --- Title leakage ---


@pytest.mark.parametrize(
    "clue",
    [
        "A hitman befriends a girl, much like Léon: The Professional.",
        "Think LEON THE PROFESSIONAL.",
        "Its hero shares a name with leon, the professional hitman.",  # "Léon"
        "Another trip to Middle-earth, like the Lord of the Rings.",  # before the colon
        "A godfather saga.",  # without "The"
    ],
)
def test_leaks_catches_titles_ignoring_case_accents_punctuation(clue):
    titles = [
        "Léon: The Professional",
        "The Lord of the Rings: The Return of the King",
        "The Godfather",
    ]
    assert leaks(clue, titles)


@pytest.mark.parametrize(
    "clue",
    [
        "Shares a star with the next film.",
        "A theatre of war.",  # "Heat" isn't a whole word here
        "Leonardo stars in both.",  # "Leon" isn't a whole word here
    ],
)
def test_leaks_ignores_partial_words(clue):
    assert not leaks(clue, ["Heat", "Léon: The Professional"])


def test_fallback_clue_never_names_a_hidden_film():
    evidence = {
        "shared_genres": ["crime film"],
        "shared_people": [{"name": "Heat Miser", "role": "cast"}],
    }
    clue = fallback_clue(evidence, ["Heat"])
    assert not leaks(clue, ["Heat"])
    assert clue == "Both are crime films."


def test_fallback_clue_prefers_a_shared_director():
    evidence = {
        "shared_genres": ["crime film"],
        "shared_people": [{"name": "Michael Mann", "role": "director, writer"}],
    }
    assert fallback_clue(evidence, ["Heat"]) == "Both were directed by Michael Mann."


def test_saved_puzzles_never_name_a_hidden_film():
    puzzles = load_puzzles(DAILY_PUZZLES)["puzzles"]
    assert len(puzzles) >= 30
    with TestClient(app):
        films = state["graph"]["films"]
        for puzzle in puzzles:
            hidden = [films[f]["label"] for f in puzzle["films"][1:4]]
            assert len(puzzle["links"]) == 4, puzzle["number"]
            for link in puzzle["links"]:
                assert link["clue"].strip(), puzzle["number"]
                assert not leaks(link["clue"], hidden), (puzzle["number"], link)


def test_saved_puzzles_repeat_no_film_within_30_days():
    puzzles = load_puzzles(DAILY_PUZZLES)["puzzles"]
    for i, puzzle in enumerate(puzzles):
        earlier = {f for p in puzzles[max(0, i - 30) : i] for f in p["films"]}
        assert not earlier & set(puzzle["films"]), puzzle["number"]
        assert len(set(puzzle["films"])) == 5


# --- Puzzle by date ---

PUZZLES = {
    "puzzles": [
        {"number": 1, "date": "2026-12-07", "films": ["Q1", "Q2", "Q3", "Q4", "Q5"]},
        {"number": 2, "date": "2026-12-08", "films": ["Q6", "Q7", "Q8", "Q9", "Q10"]},
    ]
}


def test_puzzle_of_the_day_changes_by_date():
    assert puzzle_for(PUZZLES, date(2026, 12, 7))["number"] == 1
    assert puzzle_for(PUZZLES, date(2026, 12, 8))["number"] == 2
    assert puzzle_for(PUZZLES, date(2026, 12, 9)) is None
    assert puzzle_for(PUZZLES, date(2026, 12, 6)) is None


def test_london_date_is_used(monkeypatch):
    class Clock:
        @staticmethod
        def now(tz):
            from datetime import datetime

            # 23:30 UTC on 30 June is already 1 July in London (BST, UTC+1).
            return datetime(
                2026, 6, 30, 23, 30, tzinfo=daily.ZoneInfo("UTC")
            ).astimezone(tz)

    monkeypatch.setattr(daily, "datetime", Clock)
    assert daily.london_today() == date(2026, 7, 1)


# --- Guess checking ---


@pytest.mark.parametrize(
    "guess",
    [
        "Amélie",
        "AMELIE",
        "amelie",
        "  Amélie (2001) ",
        "Q484048",
    ],
)
def test_guess_ignores_case_and_accents(guess):
    assert check_guess(guess, "Q484048", "Amélie")


@pytest.mark.parametrize(
    "guess", ["godfather", "The Godfather", "the godfather (1972)", "THE GODFATHER"]
)
def test_guess_ignores_leading_article(guess):
    assert check_guess(guess, "Q47703", "The Godfather")


@pytest.mark.parametrize(
    "guess", ["The Godfather Part II", "Godfather 2", "Q47704", "", "   ", "The"]
)
def test_wrong_guesses(guess):
    assert not check_guess(guess, "Q47703", "The Godfather")


# --- API ---


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def first_day(monkeypatch):
    """Pretend it's the first puzzle's day."""
    first = state["daily"]["puzzles"][0]
    monkeypatch.setattr(
        app_module, "london_today", lambda: date.fromisoformat(first["date"])
    )
    return first


def test_puzzle_endpoint_hides_the_answers(client, first_day):
    body = client.get("/daily/puzzle").json()
    assert body["number"] == first_day["number"]
    assert body["start"]["id"] == first_day["films"][0]
    assert body["end"]["id"] == first_day["films"][4]
    assert len(body["links"]) == 4
    assert all(isinstance(clue, str) and clue for clue in body["links"])
    text = str(body)
    for hidden in first_day["films"][1:4]:
        assert hidden not in text


def test_no_puzzle_is_404(client, monkeypatch):
    monkeypatch.setattr(app_module, "london_today", lambda: date(2000, 1, 1))
    assert client.get("/daily/puzzle").status_code == 404


def guess(client, number, slot, text, attempt=1):
    return client.post(
        "/daily/guess",
        json={"number": number, "slot": slot, "guess": text, "attempt": attempt},
    )


def test_right_guess_by_title_or_id(client, first_day):
    answer = first_day["films"][2]
    title = state["graph"]["films"][answer]["label"]
    body = guess(client, first_day["number"], 1, title.upper()).json()
    assert body["correct"] and body["answer"]["id"] == answer
    assert guess(client, first_day["number"], 1, answer).json()["correct"]


def test_picking_a_same_titled_film_is_right(client, first_day, monkeypatch):
    # E.g. the answer is The Lion King (2019) and the player picks the 1994 one.
    answer = first_day["films"][2]
    films = state["graph"]["films"]
    twin = {**films[answer], "id": "Q999999999", "year": 1901}
    monkeypatch.setitem(films, twin["id"], twin)
    body = guess(client, first_day["number"], 1, twin["id"]).json()
    assert body["correct"] and body["answer"]["id"] == answer


def test_picking_a_different_film_is_wrong(client, first_day):
    other = first_day["films"][0]  # the start film: a different title
    assert not guess(client, first_day["number"], 1, other).json()["correct"]


def test_wrong_guess_reveals_only_on_the_last_attempt(client, first_day):
    n = first_day["number"]
    assert guess(client, n, 0, "Not A Real Film", 1).json() == {
        "correct": False,
        "answer": None,
    }
    last = guess(client, n, 0, "Not A Real Film", 3).json()
    assert not last["correct"] and last["answer"]["id"] == first_day["films"][1]


def test_future_puzzle_cant_be_guessed(client, first_day):
    assert guess(client, first_day["number"] + 1, 0, "x").status_code == 400


@pytest.mark.parametrize(
    "body",
    [
        {"number": 1, "slot": 3, "guess": "x", "attempt": 1},
        {"number": 1, "slot": 0, "guess": "x", "attempt": 4},
        {"number": 1, "slot": 0, "guess": "", "attempt": 1},
        {"number": "1", "slot": 0, "guess": "x", "attempt": 1},
        {"number": 1, "slot": True, "guess": "x", "attempt": 1},
        {"number": 1, "slot": 0, "guess": "x"},
        [1, 2],
    ],
)
def test_bad_guess_input_is_400(client, first_day, body):
    assert client.post("/daily/guess", json=body).status_code == 400


def test_daily_search_only_finds_pool_films(client):
    films = state["graph"]["films"]
    obscure = next(f for f in films if f not in state["daily_pool"])
    q = films[obscure]["label"]
    everything = client.get("/films", params={"q": q}).json()
    pool_only = client.get("/films", params={"q": q, "daily": "true"}).json()
    assert obscure in {f["id"] for f in everything}
    assert obscure not in {f["id"] for f in pool_only}
    assert all(f["id"] in state["daily_pool"] for f in pool_only)


def test_daily_page_is_served(client):
    response = client.get("/daily")
    assert response.status_code == 200 and "Daily Challenge" in response.text
