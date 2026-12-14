"""Shared HTTP retry helper using tenacity for transient API errors and rate limits."""

import httpx
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_EXP_WAIT = wait_exponential_jitter(initial=2.0, max=60.0, jitter=1.0)


MAX_RETRY_AFTER_SECONDS = 120.0


def is_retryable_http_error(exc: BaseException) -> bool:
    """Return True for network/timeout errors and transient 429/5xx HTTP responses.

    Fails fast on daily quota exhaustion (429 with Retry-After > 120s) instead of
    silently sleeping for hours.
    """
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code == 429:
            raw_after = exc.response.headers.get("Retry-After")
            if raw_after is not None:
                try:
                    if float(raw_after) > MAX_RETRY_AFTER_SECONDS:
                        return False
                except ValueError:
                    pass
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


def _wait_respecting_retry_after(retry_state: RetryCallState) -> float:
    """Honour HTTP Retry-After header when present on 429/503, else exponential backoff."""
    fallback = _EXP_WAIT(retry_state)
    outcome = retry_state.outcome
    if outcome and outcome.failed:
        exc = outcome.exception()
        if isinstance(exc, httpx.HTTPStatusError):
            raw_after = exc.response.headers.get("Retry-After")
            if raw_after is not None:
                try:
                    return max(float(raw_after) + 0.5, fallback)
                except ValueError:
                    pass
    return fallback


@retry(
    retry=retry_if_exception(is_retryable_http_error),
    wait=_wait_respecting_retry_after,
    stop=stop_after_attempt(7),
    reraise=True,
)
def get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, str | int] | None = None,
) -> httpx.Response:
    """Execute a GET request, raising on HTTP errors and retrying transient failures."""
    response = client.get(url, headers=headers, params=params)
    response.raise_for_status()
    return response
