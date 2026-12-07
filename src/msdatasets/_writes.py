"""Helpers shared by the requests that change a server dataset."""

from __future__ import annotations

import httpx

from msdatasets.client import error_detail
from msdatasets.config import get_api_key
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    UploadError,
)

# Opening, aborting and reading are quick; transfers and the commit (which
# hashes and indexes every file on the server) are not, so they don't time
# out once connected.
TIMEOUT = httpx.Timeout(60.0, connect=10.0)
NO_TIMEOUT = httpx.Timeout(None, connect=10.0)


def check(
    resp: httpx.Response,
    name: str,
    action: str,
    error: type[UploadError] = UploadError,
) -> None:
    """Raise the right error for a failed response; return if it succeeded.

    A refusal other than 401 or 404 raises *error*.
    """
    if resp.status_code == 401:
        raise AuthenticationError(
            f"The server rejected the API key (revoked, expired or wrong) "
            f"while trying to {action} {name}."
        )
    detail = error_detail(resp) or f"HTTP {resp.status_code}"
    if resp.status_code == 404:
        raise DatasetNotFoundError(f"{detail}: {name}")
    if resp.status_code >= 400:
        raise error(f"Could not {action} {name}: {detail}")


def require_key(api_key: str | None) -> str:
    """The admin API key (*api_key* or ``MS_API_KEY``), or
    `AuthenticationError` if there is none."""
    key = get_api_key(api_key)
    if key is None:
        raise AuthenticationError(
            "No API key: pass api_key= or set MS_API_KEY. Admin keys are "
            "minted by the server's operator."
        )
    return key
