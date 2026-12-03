"""API tests against the 5,000-film catalogue (data/derived/catalogue_5000/); no network."""

import pytest
from fastapi.testclient import TestClient

from src.app import app

TOY_STORY = "Q171048"
GODFATHER = "Q47703"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:  # runs startup, so the graph is loaded
        yield test_client


def test_health(client, monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc1234")
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["films"] == 5000
    assert len(body["data_hash"]) == 12
    assert body["commit"] == "abc1234"


def test_health_commit_defaults_to_dev(client, monkeypatch):
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    assert client.get("/health").json()["commit"] == "dev"


def test_films_search_ignores_case_and_accents(client):
    matches = client.get("/films", params={"q": "TOY STÖRY"}).json()

    assert 1 <= len(matches) <= 10
    assert matches[0] == {"id": TOY_STORY, "title": "Toy Story", "year": 1995}
    assert all("toy story" in m["title"].lower() for m in matches)


def test_films_returns_at_most_ten(client):
    assert len(client.get("/films", params={"q": "e"}).json()) == 10


def test_chain_happy_path(client):
    response = client.get("/chain", params={"a": TOY_STORY, "b": GODFATHER})
    assert response.status_code == 200
    body = response.json()

    assert body["a"]["title"] == "Toy Story" and body["b"]["title"] == "The Godfather"
    assert len(body["chains"]) == 3
    middles = []
    for chain in body["chains"]:
        films = chain["films"]
        assert len(films) == 5 and len(chain["links"]) == 4
        assert films[0]["id"] == TOY_STORY and films[-1]["id"] == GODFATHER
        for film in films:
            assert film["title"] and film["year"]
            assert len(film["stars"]) <= 3
            assert film["wikipedia_url"].startswith("https://en.wikipedia.org/wiki/")
        for link in chain["links"]:
            assert link["plot_match"] is not None or link["shared_people"]
            assert 0 <= link["genre_overlap"] <= 1
        middles.append({f["id"] for f in films[1:4]})
    assert not (
        middles[0] & middles[1] or middles[0] & middles[2] or middles[1] & middles[2]
    )


def test_unknown_id_is_404(client):
    response = client.get("/chain", params={"a": TOY_STORY, "b": "Q1"})
    assert response.status_code == 404
    assert "Q1" in response.json()["detail"]


def test_malformed_id_is_400(client):
    response = client.get("/chain", params={"a": "toy story", "b": GODFATHER})
    assert response.status_code == 400


def test_same_film_twice_is_400(client):
    response = client.get("/chain", params={"a": TOY_STORY, "b": TOY_STORY})
    assert response.status_code == 400
    assert "different" in response.json()["detail"]
