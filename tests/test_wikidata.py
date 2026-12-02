import shutil
from pathlib import Path

import httpx
import pytest

from src import wikidata

FIXTURE = Path(__file__).parent / "fixtures" / "wikidata_top_films_2.json"


@pytest.fixture
def no_network(monkeypatch):
    """Make any real HTTP call fail the test."""

    def fail(*args, **kwargs):
        raise AssertionError("fetch_top_films tried to call the network")

    monkeypatch.setattr(wikidata.httpx, "get", fail)


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """Point the cache at a temp folder holding the fixture as top_films_2.json."""
    monkeypatch.setattr(wikidata, "CACHE_DIR", tmp_path)
    shutil.copy(FIXTURE, tmp_path / "top_films_2.json")


def test_uses_cache_without_network(cached, no_network):
    films = wikidata.fetch_top_films(limit=2)

    assert [f["label"] for f in films] == ["The Matrix", "Inception"]
    assert films[0]["year"] == 1999
    assert films[0]["wikipedia_url"] == "https://en.wikipedia.org/wiki/The_Matrix"


def test_film_with_two_directors_keeps_both(cached, no_network):
    matrix = wikidata.fetch_top_films(limit=2)[0]

    assert matrix["directors"] == [
        {"id": "Q9545711", "name": "Lana Wachowski"},
        {"id": "Q1225141", "name": "Lilly Wachowski"},
    ]


def test_non_200_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(wikidata, "CACHE_DIR", tmp_path)  # empty, so no cache hit

    def fake_get(url, **kwargs):
        return httpx.Response(
            503, text="Service Unavailable", request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(wikidata.httpx, "get", fake_get)

    with pytest.raises(wikidata.WikidataError, match="503"):
        wikidata.fetch_top_films(limit=2)
    assert not (tmp_path / "top_films_2.json").exists()


def test_series_flagged_only_if_real_film_series():
    def row(film, prop, value, label):
        return {
            "film": {"value": f"http://www.wikidata.org/entity/{film}"},
            "prop": {"value": prop},
            "value": {"value": f"http://www.wikidata.org/entity/{value}"},
            "valueLabel": {"value": label},
        }

    raw = {
        "top_films": {
            "results": {
                "bindings": [
                    {
                        "film": {"value": "http://www.wikidata.org/entity/Q1"},
                        "filmLabel": {"value": "Toy Story"},
                        "article": {"value": "https://en.wikipedia.org/wiki/Toy_Story"},
                        "sitelinks": {"value": "116"},
                    }
                ]
            }
        },
        "details": {
            "results": {
                "bindings": [
                    row("Q1", "series", "Q2316015", "Toy Story"),
                    row("Q1", "series", "Q2732470", "list of Pixar films"),
                    row("Q1", "series", "Q56070713", "Walt Disney Animation Studios"),
                ]
            }
        },
        # The query said Toy Story and the Disney catalogue are film series...
        "film_series": {
            "results": {
                "bindings": [
                    {"series": {"value": "http://www.wikidata.org/entity/Q2316015"}},
                    {"series": {"value": "http://www.wikidata.org/entity/Q56070713"}},
                ]
            }
        },
    }

    series = {s["name"]: s["film_series"] for s in wikidata._parse(raw)[0]["series"]}

    # ...but the studio catalogue is overridden by NOT_FILM_SERIES.
    assert series == {
        "Toy Story": True,
        "list of Pixar films": False,
        "Walt Disney Animation Studios": False,
    }
