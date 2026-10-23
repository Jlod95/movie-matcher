import json
import shutil
from pathlib import Path

import pytest

from src import tmdb

FIXTURE = Path(__file__).parent / "fixtures" / "603.json"


@pytest.fixture
def no_network(monkeypatch):
    """Make any real HTTP call fail the test."""

    def fail(*args, **kwargs):
        raise AssertionError("get_movie tried to call the network")

    monkeypatch.setattr(tmdb.httpx, "get", fail)


def test_uses_cache_without_network(tmp_path, monkeypatch, no_network):
    monkeypatch.setattr(tmdb, "CACHE_DIR", tmp_path)
    shutil.copy(FIXTURE, tmp_path / "603.json")

    movie = tmdb.get_movie(603)

    assert movie == json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert movie["title"] == "The Matrix"


def test_missing_token_raises(tmp_path, monkeypatch, no_network):
    monkeypatch.setattr(tmdb, "CACHE_DIR", tmp_path)  # empty, so no cache hit
    monkeypatch.setattr(tmdb, "load_dotenv", lambda *a, **k: None)  # ignore real .env
    monkeypatch.delenv("TMDB_READ_TOKEN", raising=False)

    with pytest.raises(tmdb.TMDBError, match="TMDB_READ_TOKEN"):
        tmdb.get_movie(603)
