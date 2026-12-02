import shutil
from pathlib import Path
from urllib.parse import quote

import httpx
import pytest

from src import wikipedia

FIXTURE = Path(__file__).parent / "fixtures" / "wikipedia_forrest_gump.json"


@pytest.fixture
def no_network(monkeypatch):
    """Make any real HTTP call fail the test."""

    def fail(*args, **kwargs):
        raise AssertionError("fetch_starring tried to call the network")

    monkeypatch.setattr(wikipedia.httpx, "get", fail)


def test_uses_cache_without_network(tmp_path, monkeypatch, no_network):
    monkeypatch.setattr(wikipedia, "CACHE_DIR", tmp_path)
    shutil.copy(FIXTURE, tmp_path / f"{quote('Forrest Gump', safe='')}.json")

    assert wikipedia.fetch_starring("Forrest Gump") == [
        "Tom Hanks",
        "Robin Wright",
        "Gary Sinise",
        "Mykelti Williamson",
        "Sally Field",
    ]


def test_non_200_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(wikipedia, "CACHE_DIR", tmp_path)

    def fake_get(url, **kwargs):
        return httpx.Response(
            503, text="Service Unavailable", request=httpx.Request("GET", url)
        )

    monkeypatch.setattr(wikipedia.httpx, "get", fake_get)

    with pytest.raises(wikipedia.WikipediaError, match="503"):
        wikipedia.fetch_starring("Forrest Gump")


@pytest.mark.parametrize(
    "starring, expected",
    [
        (
            "{{ubl|[[Keanu Reeves]]|[[Laurence Fishburne]]}}",
            ["Keanu Reeves", "Laurence Fishburne"],
        ),
        (
            "[[Tom Hanks]]<br>[[Tim Allen]]<br />Don Rickles",
            ["Tom Hanks", "Tim Allen", "Don Rickles"],
        ),
        (
            "{{unbulleted list|[[Chris Evans (actor)|Chris Evans]]|{{nowrap|Scarlett Johansson}}}}",
            ["Chris Evans", "Scarlett Johansson"],
        ),
        ("[[Marlon Brando]]<ref>{{cite web|title=x}}</ref>", ["Marlon Brando"]),
    ],
)
def test_parses_starring_formats(starring, expected):
    wikitext = (
        f"{{{{Infobox film\n| name = X\n| starring = {starring}\n| music = Y\n}}}}"
    )
    assert wikipedia.parse_starring(wikitext) == expected


def test_no_starring_field_returns_empty():
    assert wikipedia.parse_starring("{{Infobox film\n| name = X\n}}") == []
