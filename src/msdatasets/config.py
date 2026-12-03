"""Configuration: paths, URLs, and environment variables."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

log = logging.getLogger("msdatasets")

_DEFAULT_API_URL = "https://datasets.lab.gy"

#: Path prefix every server route is mounted under.
API_V1 = "/api/v1"

# Mirrors the server's slug rules (``server/slugs.py``).  Both halves start
# with a letter or digit, so a valid name can never escape the cache root.
_NAMESPACE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_DATASET = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def get_api_url() -> str:
    """Return the server's base URL (scheme and host, no API prefix).

    Resolution: ``MS_API_URL`` env var, or the default production URL.
    Paths the server hands back (``extract_url``, ``download_url``) are
    rooted here, already including `API_V1`.
    """
    url = os.environ.get("MS_API_URL", _DEFAULT_API_URL).rstrip("/")
    log.debug("API URL: %s", url)
    return url


def get_api_key(api_key: str | None = None) -> str | None:
    """Return the admin API key for writes: *api_key*, else ``MS_API_KEY``.

    ``None`` if neither is set.  The key is never logged.
    """
    return api_key or os.environ.get("MS_API_KEY") or None


def api_endpoint(path: str) -> str:
    """Return the absolute URL of the versioned API route *path*.

    *path* starts with ``/`` and excludes the version prefix, e.g.
    ``/tasks/abc/stream``.
    """
    return f"{get_api_url()}{API_V1}{path}"


def parse_dataset_name(name: str) -> tuple[str, str]:
    """Split a ``namespace/slug`` dataset name into its two halves.

    Raises `ValueError` if *name* isn't a valid ``namespace/slug``.
    """
    namespace, sep, slug = name.partition("/")
    if not sep or not _NAMESPACE.fullmatch(namespace) or not _DATASET.fullmatch(slug):
        raise ValueError(
            f"Invalid dataset name {name!r}: expected 'namespace/slug', "
            "e.g. 'my-lab/my-dataset'"
        )
    return namespace, slug


def get_cache_dir() -> Path:
    """Return the root cache directory for downloaded datasets.

    Resolution order:
    1. ``MS_DATASETS_CACHE`` env var
    2. ``MS_HOME`` env var + ``/datasets``
    3. ``~/.ms/datasets``
    """
    if env := os.environ.get("MS_DATASETS_CACHE"):
        log.debug("Cache dir from MS_DATASETS_CACHE: %s", env)
        return Path(env)
    if env := os.environ.get("MS_HOME"):
        path = Path(env) / "datasets"
        log.debug("Cache dir from MS_HOME: %s", path)
        return path
    path = Path.home() / ".ms" / "datasets"
    log.debug("Cache dir (default): %s", path)
    return path


def get_dataset_dir(full_name: str, revision: str) -> Path:
    """Return the cache directory for one revision of a dataset.

    Laid out as ``{cache}/{namespace}/{slug}/{revision}`` so that a new
    commit to ``main`` never reuses files from an older revision.
    """
    namespace, slug = parse_dataset_name(full_name)
    if not _REVISION.fullmatch(revision):
        raise ValueError(f"Invalid revision {revision!r}")
    return get_cache_dir() / namespace / slug / revision
