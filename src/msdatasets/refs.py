"""Tags (refs) on the revisions of a server dataset.

A ref names a revision: ``main`` follows the latest commit, and tags, such
as ``v1.0``, never move.  Any ref can be downloaded with
``revision="v1.0"``.

* `list_refs` reads ``GET /api/v1/datasets/{namespace}/{slug}/refs``;
* `tag_revision` tags a revision with ``PUT .../refs/{tag}``;
* `delete_tag` deletes a tag (the revision stays) with
  ``DELETE .../refs/{tag}``.

Tagging and deleting need an admin API key (``api_key=`` or
``MS_API_KEY``), like uploads.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import quote

import httpx

from msdatasets._sync import run_sync
from msdatasets._writes import TIMEOUT, check, require_key
from msdatasets.config import api_endpoint, parse_dataset_name
from msdatasets.exceptions import TagError
from msdatasets.models import Ref

log = logging.getLogger("msdatasets")

MAIN = "main"

# What the server accepts as a tag name (``REF_PATTERN``, at most 128
# characters), less what it reads as a revision hash (``REV_PATTERN``).
_TAG_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_REV_PATTERN = re.compile(r"[0-9a-f]{12}")


def check_tag_name(tag: str) -> None:
    """Raise ``ValueError`` if the server would refuse *tag* as a tag name."""
    if tag == MAIN:
        raise ValueError("main isn't a tag: it moves only by commits")
    if not _TAG_PATTERN.fullmatch(tag):
        raise ValueError(
            f"Invalid tag name {tag!r}: use 1 to 128 letters, digits, '.', '_' or '-'"
        )
    if _REV_PATTERN.fullmatch(tag):
        raise ValueError(f"Invalid tag name {tag!r}: it would read as a revision hash")


def _refs_url(name: str) -> str:
    namespace, slug = parse_dataset_name(name)
    return api_endpoint(f"/datasets/{quote(namespace)}/{quote(slug)}/refs")


async def _get_refs(client: httpx.AsyncClient, name: str) -> list[Ref]:
    resp = await client.get(_refs_url(name))
    check(resp, name, "list the refs of")
    return [Ref.model_validate(r) for r in resp.json()]


async def _put_tag(
    client: httpx.AsyncClient, name: str, tag: str, revision: str, key: str
) -> Ref:
    resp = await client.put(
        f"{_refs_url(name)}/{quote(tag, safe='')}",
        json={"revision": revision},
        headers={"Authorization": f"Bearer {key}"},
    )
    check(resp, name, f"tag {revision} as {tag} in", TagError)
    ref = Ref.model_validate(resp.json())
    log.info("Tagged %s@%s as %s", name, ref.revision, ref.name)
    return ref


async def async_list_refs(
    name: str, *, client: httpx.AsyncClient | None = None
) -> list[Ref]:
    """Async `list_refs`.  *client* is used for the request."""
    parse_dataset_name(name)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=TIMEOUT)
    try:
        return await _get_refs(http, name)
    finally:
        if owns_client:
            await http.aclose()


def list_refs(name: str) -> list[Ref]:
    """The refs of the server dataset *name*: ``main`` and its tags.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug``.

    Returns a `Ref` (a name and the ``rev`` it names) per ref, by name.

    Raises
    ------
    DatasetNotFoundError
        The dataset doesn't exist.
    ValueError
        *name* isn't ``namespace/slug``.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_list_refs` there.
    """
    return run_sync(async_list_refs(name), "async_list_refs")


async def async_tag_revision(
    name: str,
    tag: str,
    revision: str = MAIN,
    *,
    api_key: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> Ref:
    """Async `tag_revision`.  *client* is used for the request."""
    parse_dataset_name(name)
    check_tag_name(tag)
    key = require_key(api_key)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=TIMEOUT)
    try:
        return await _put_tag(http, name, tag, revision, key)
    finally:
        if owns_client:
            await http.aclose()


def tag_revision(
    name: str,
    tag: str,
    revision: str = MAIN,
    *,
    api_key: str | None = None,
) -> Ref:
    """Tag a revision of the server dataset *name*, e.g. as ``v1.0``.

    Tags never move.  Tagging the revision a tag already names does
    nothing.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug``.
    tag:
        The tag: 1 to 128 letters, digits, ``.``, ``_`` or ``-``; not
        ``main``, and not 12 hex digits (that reads as a revision hash).
    revision:
        The revision to tag: a ``rev``, or a ref such as ``main`` (the
        default: the latest commit) or another tag.
    api_key:
        An admin API key (``msd_…``); defaults to ``MS_API_KEY``.

    Returns the tag's `Ref`, with the ``rev`` it names.

    Raises
    ------
    AuthenticationError
        No key, or the server rejected it.
    DatasetNotFoundError
        The dataset or the revision doesn't exist.
    TagError
        The tag already names another revision (the message names it).
    ValueError
        *tag* isn't a valid tag name, or *name* isn't ``namespace/slug``.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_tag_revision` there.
    """
    return run_sync(
        async_tag_revision(name, tag, revision, api_key=api_key),
        "async_tag_revision",
    )


async def async_delete_tag(
    name: str,
    tag: str,
    *,
    api_key: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> None:
    """Async `delete_tag`.  *client* is used for the request."""
    parse_dataset_name(name)
    if tag == MAIN:
        raise ValueError("main can't be deleted")
    key = require_key(api_key)
    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=TIMEOUT)
    try:
        resp = await http.delete(
            f"{_refs_url(name)}/{quote(tag, safe='')}",
            headers={"Authorization": f"Bearer {key}"},
        )
        check(resp, name, f"delete tag {tag} of", TagError)
        log.info("Deleted tag %s of %s", tag, name)
    finally:
        if owns_client:
            await http.aclose()


def delete_tag(name: str, tag: str, *, api_key: str | None = None) -> None:
    """Delete the tag *tag* of the server dataset *name*.

    The revision it named stays, and can still be downloaded by its
    ``rev`` or another ref.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug``.
    tag:
        The tag to delete; not ``main``.
    api_key:
        An admin API key (``msd_…``); defaults to ``MS_API_KEY``.

    Raises
    ------
    AuthenticationError
        No key, or the server rejected it.
    DatasetNotFoundError
        The dataset or the tag doesn't exist.
    ValueError
        *tag* is ``main``, or *name* isn't ``namespace/slug``.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_delete_tag` there.
    """
    run_sync(async_delete_tag(name, tag, api_key=api_key), "async_delete_tag")
