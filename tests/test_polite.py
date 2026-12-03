import httpx
import pytest

from src import polite


def respond(*statuses):
    """Fake httpx.get that returns these statuses in turn, recording each call."""
    calls = []

    def fake_get(url, **kwargs):
        calls.append(kwargs)
        status = statuses[len(calls) - 1]
        return httpx.Response(status, request=httpx.Request("GET", url))

    return fake_get, calls


def test_retries_on_429_and_5xx_then_succeeds(monkeypatch):
    fake_get, calls = respond(429, 503, 200)
    monkeypatch.setattr(polite.httpx, "get", fake_get)
    waits = []
    monkeypatch.setattr(polite, "_sleep", waits.append)

    response = polite.get("https://example.org/x", timeout=httpx.Timeout(1.0))

    assert response.status_code == 200
    assert len(calls) == 3
    assert waits == [2.0, 4.0]  # backoff doubles
    assert calls[0]["headers"]["User-Agent"].startswith("movie-matcher/")


def test_gives_up_after_max_retries(monkeypatch):
    fake_get, calls = respond(*[503] * (polite.MAX_RETRIES + 1))
    monkeypatch.setattr(polite.httpx, "get", fake_get)

    response = polite.get("https://example.org/x", timeout=httpx.Timeout(1.0))

    assert response.status_code == 503
    assert len(calls) == polite.MAX_RETRIES + 1


def test_does_not_retry_404(monkeypatch):
    fake_get, calls = respond(404)
    monkeypatch.setattr(polite.httpx, "get", fake_get)

    assert (
        polite.get("https://example.org/x", timeout=httpx.Timeout(1.0)).status_code
        == 404
    )
    assert len(calls) == 1


def test_waits_between_requests_to_the_same_host(monkeypatch):
    fake_get, _ = respond(200, 200)
    monkeypatch.setattr(polite.httpx, "get", fake_get)
    monkeypatch.setattr(polite, "_last_request", {})
    monkeypatch.setattr(polite, "_clock", lambda: 100.0)  # time stands still
    waits = []
    monkeypatch.setattr(polite, "_sleep", waits.append)

    for _ in range(2):
        polite.get(
            "https://example.org/x", timeout=httpx.Timeout(1.0), min_interval=0.5
        )

    assert waits == [pytest.approx(0.5)]
