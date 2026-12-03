import pytest

from src import polite


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Retries and rate limits in src.polite don't actually sleep in tests."""
    monkeypatch.setattr(polite, "_sleep", lambda seconds: None)
