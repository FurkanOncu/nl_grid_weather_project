"""Shared HTTP retry helper using tenacity for transient API errors and rate limits."""

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def is_retryable_http_error(exc: BaseException) -> bool:
    """Return True for network/timeout errors and transient 429/5xx HTTP responses."""
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS_CODES
    return False


@retry(
    retry=retry_if_exception(is_retryable_http_error),
    wait=wait_exponential_jitter(initial=1.0, max=30.0, jitter=1.0),
    stop=stop_after_attempt(5),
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
