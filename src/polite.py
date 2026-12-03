"""Polite HTTP GET for Wikidata and Wikipedia.

One descriptive User-Agent, a minimum gap between requests to the same host,
and retries with exponential backoff on 429, 5xx and network errors
(honouring Retry-After when the server sends one).
"""

import logging
import time
from urllib.parse import urlsplit

import httpx

USER_AGENT = (
    "movie-matcher/0.2 (https://github.com/Jlod95/movie-matcher; portfolio project "
    f"linking films by plot and people) httpx/{httpx.__version__}"
)
MAX_RETRIES = 4
BACKOFF_SECONDS = 2.0  # waits 2, 4, 8, 16 s between attempts
MAX_WAIT_SECONDS = 120.0
RETRY_STATUSES = {429, 500, 502, 503, 504}

log = logging.getLogger(__name__)
_sleep = time.sleep  # tests replace this so retries don't actually wait
_clock = time.monotonic
_last_request: dict[str, float] = {}


def get(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: httpx.Timeout,
    min_interval: float = 0.0,
) -> httpx.Response:
    """GET `url`, at most one request per `min_interval` seconds to its host.

    Returns the last response (which may still be an error status after all
    retries); re-raises the network error if every attempt failed that way.
    """
    host = urlsplit(url).netloc
    headers = {"User-Agent": USER_AGENT, **(headers or {})}
    for attempt in range(MAX_RETRIES + 1):
        gap = _last_request.get(host, float("-inf")) + min_interval - _clock()
        if gap > 0:
            _sleep(gap)
        _last_request[host] = _clock()

        retry_after = None
        try:
            response = httpx.get(url, params=params, headers=headers, timeout=timeout)
        except httpx.TransportError as error:
            if attempt == MAX_RETRIES:
                raise
            reason = f"{type(error).__name__}"
        else:
            if response.status_code not in RETRY_STATUSES or attempt == MAX_RETRIES:
                return response
            retry_after = response.headers.get("Retry-After", "")
            reason = f"HTTP {response.status_code}"

        wait = BACKOFF_SECONDS * 2**attempt
        if retry_after and retry_after.isdigit():
            wait = max(wait, float(retry_after))
        wait = min(wait, MAX_WAIT_SECONDS)
        log.warning("%s from %s; retry %d in %.0f s", reason, host, attempt + 1, wait)
        _sleep(wait)
    raise AssertionError("unreachable")
