"""Upload MSZX files to a server dataset as a new revision.

Follows the server's upload-session flow:

1. check the dataset exists (``GET /api/v1/datasets/{namespace}/{slug}``),
   creating it empty with ``POST /api/v1/datasets/`` if ``create=True``;
2. hash each file locally (SHA-256 and size);
3. ``POST /api/v1/datasets/{namespace}/{slug}/uploads`` declares them and
   opens a session;
4. the files go to the session's ``transfer_url`` through
   ``mstransfer.client``;
5. ``POST .../uploads/{upload_id}/commit`` verifies, indexes and commits
   them (retried on network errors: it is idempotent).

If anything fails, or the upload is interrupted, before the commit
succeeds, the session is aborted (``DELETE .../uploads/{upload_id}``).

With ``tag=``, the new revision is then tagged
(``PUT /api/v1/datasets/{namespace}/{slug}/refs/{tag}``); the tag is
checked to be free before anything is uploaded.

`update_dataset` changes an existing dataset's name, description or card
(``PATCH /api/v1/datasets/{namespace}/{slug}``).

Writes need an admin API key (``api_key=`` or ``MS_API_KEY``), sent as
``Authorization: Bearer msd_…``.  The key never appears in logs or error
messages.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
from mstransfer.client import async_send_batch
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TransferSpeedColumn,
)

from msdatasets._sync import run_sync
from msdatasets._writes import NO_TIMEOUT as _NO_TIMEOUT
from msdatasets._writes import TIMEOUT as _TIMEOUT
from msdatasets._writes import check as _check
from msdatasets._writes import require_key as _require_key
from msdatasets.config import (
    api_endpoint,
    get_api_url,
    parse_dataset_name,
)
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    TagError,
    UploadError,
)
from msdatasets.models import (
    DatasetCreateRequest,
    DatasetInfo,
    DatasetUpdateRequest,
    Revision,
    UploadFileDeclaration,
    UploadSession,
    UploadSessionRequest,
)
from msdatasets.refs import _get_refs, _put_tag, check_tag_name

log = logging.getLogger("msdatasets")

DEFAULT_SPLIT = "train"

#: A file to upload: a path, or ``(path, split)`` / ``(path, split, config)``.
UploadEntry = str | Path | tuple[str | Path, str] | tuple[str | Path, str, str | None]

_CHUNK = 1 << 20
_COMMIT_ATTEMPTS = 3


@dataclass(frozen=True)
class UploadFile:
    """A file to upload, with the split and config it goes in.

    ``sha256`` and ``size`` are set by :meth:`hashed`.
    """

    path: Path
    split: str = DEFAULT_SPLIT
    config: str | None = None
    sha256: str = ""
    size: int = 0

    @classmethod
    def from_entry(
        cls, entry: UploadEntry, split: str = DEFAULT_SPLIT, config: str | None = None
    ) -> UploadFile:
        """The file for one entry: a path (in *split* and *config*), or a
        ``(path, split)`` / ``(path, split, config)`` tuple."""
        if isinstance(entry, tuple):
            file_config = entry[2] if len(entry) > 2 else config
            return cls(Path(entry[0]), entry[1], file_config)
        return cls(Path(entry), split, config)

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[UploadEntry],
        split: str = DEFAULT_SPLIT,
        config: str | None = None,
    ) -> list[UploadFile]:
        """The files for *entries*, checking they exist, are ``.mszx`` and
        have distinct names (the server keeps a session's files by name).

        Raises ``ValueError`` otherwise.
        """
        if not entries:
            raise ValueError("No files to upload")
        files: list[UploadFile] = []
        seen: dict[str, Path] = {}
        for entry in entries:
            file = cls.from_entry(entry, split, config)
            path = file.path
            if not path.is_file():
                raise ValueError(f"Not a file: {path}")
            if path.suffix != ".mszx":
                raise ValueError(f"Only .mszx files can be uploaded: {path}")
            key = path.name.casefold()
            if key in seen:
                raise ValueError(
                    f"Two files are named {path.name}: {seen[key]} and {path}"
                )
            seen[key] = path
            files.append(file)
        return files

    def hashed(self, on_progress: Callable[[int], None] | None = None) -> UploadFile:
        """This file with its SHA-256 and size, read from disk.

        *on_progress* is called with each chunk's length.
        """
        digest = hashlib.sha256()
        size = 0
        with self.path.open("rb") as f:
            while chunk := f.read(_CHUNK):
                digest.update(chunk)
                size += len(chunk)
                if on_progress is not None:
                    on_progress(len(chunk))
        return replace(self, sha256=digest.hexdigest(), size=size)

    def declaration(self) -> UploadFileDeclaration:
        """How the upload session request declares this file."""
        return UploadFileDeclaration(
            path=self.path.name,
            split=self.split,
            config=self.config,
            sha256=self.sha256,
            size=self.size,
        )


class _RichUploadProgress:
    """Hashing and upload bars on a rich `Progress`; also mstransfer's
    `BatchProgressCallback` for the uploads."""

    def __init__(self, progress: Progress) -> None:
        self._progress = progress
        self._uploads: dict[int, tuple[TaskID, str]] = {}

    def hashing(self, path: Path) -> Callable[[int], None]:
        task = self._progress.add_task(f"hash {path.name}", total=path.stat().st_size)
        return lambda n: self._progress.update(task, advance=n)

    def file_started(
        self, index: int, file_path: Path, total_bytes: int | None
    ) -> None:
        task = self._progress.add_task(f"upload {file_path.name}", total=total_bytes)
        self._uploads[index] = (task, file_path.name)

    def file_progress(self, index: int, delta: int) -> None:
        if index in self._uploads:
            self._progress.update(self._uploads[index][0], advance=delta)

    def file_done(self, index: int, result: Any) -> None:
        pass

    def file_error(self, index: int, exc: Exception) -> None:
        if index in self._uploads:
            task, name = self._uploads[index]
            self._progress.update(task, description=f"[red]upload {name} (error)")


async def _abort(client: httpx.AsyncClient, url: str, headers: dict[str, str]) -> None:
    """Abort a session, best effort."""
    try:
        resp = await client.delete(url, headers=headers)
        log.info("Aborted upload session: HTTP %d", resp.status_code)
    except httpx.HTTPError as exc:
        log.warning("Could not abort upload session %s: %s", url, exc)


async def _ensure_dataset(
    client: httpx.AsyncClient,
    name: str,
    headers: dict[str, str],
    create: DatasetCreateRequest | None,
) -> None:
    """Check the dataset *name* exists; if it doesn't, create it from
    *create*, or raise `DatasetNotFoundError` if *create* is None."""
    namespace, slug = parse_dataset_name(name)
    resp = await client.get(api_endpoint(f"/datasets/{quote(namespace)}/{quote(slug)}"))
    if resp.status_code != 404:
        _check(resp, name, "look up")
        return
    if create is None:
        raise DatasetNotFoundError(
            f"Dataset {name} doesn't exist. Pass create=True (--create on the "
            f"command line) to create it."
        )
    resp = await client.post(
        api_endpoint("/datasets/"),
        json=create.model_dump(exclude_none=True),
        headers=headers,
    )
    if resp.status_code == 409:
        log.info("Dataset %s was created concurrently", name)
        return
    if resp.status_code == 404:
        raise DatasetNotFoundError(
            f"Namespace {namespace} doesn't exist, so {name} can't be created. "
            f"Namespaces are created by the server's operator."
        )
    _check(resp, name, "create")
    log.info("Created dataset %s", name)


async def _commit(
    client: httpx.AsyncClient, url: str, headers: dict[str, str]
) -> httpx.Response:
    """POST the commit, retrying on network errors (it is idempotent)."""
    for attempt in range(1, _COMMIT_ATTEMPTS + 1):
        try:
            return await client.post(url, headers=headers, timeout=_NO_TIMEOUT)
        except httpx.TransportError as exc:
            if attempt == _COMMIT_ATTEMPTS:
                raise UploadError(f"Commit failed: {exc}") from exc
            log.warning("Commit attempt %d failed (%s); retrying", attempt, exc)
            await asyncio.sleep(attempt)
    raise AssertionError("unreachable")  # pragma: no cover


async def async_upload_dataset(
    name: str,
    files: Sequence[UploadEntry],
    *,
    message: str = "",
    split: str = DEFAULT_SPLIT,
    config: str | None = None,
    api_key: str | None = None,
    max_workers: int = 4,
    create: bool = False,
    dataset_name: str | None = None,
    description: str | None = None,
    card_md: str | None = None,
    tag: str | None = None,
    progress: _RichUploadProgress | None = None,
    client: httpx.AsyncClient | None = None,
) -> Revision:
    """Async `upload_dataset`.  *client* is used for every request, the
    file transfers included."""
    namespace, slug = parse_dataset_name(name)
    if tag is not None:
        check_tag_name(tag)
    key = _require_key(api_key)
    entries = UploadFile.from_entries(files, split, config)
    headers = {"Authorization": f"Bearer {key}"}
    base = api_endpoint(f"/datasets/{quote(namespace)}/{quote(slug)}")

    new_dataset = (
        DatasetCreateRequest(
            namespace=namespace,
            slug=slug,
            name=dataset_name,
            description=description,
            card_md=card_md,
        )
        if create
        else None
    )

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=_TIMEOUT)
    try:
        await _ensure_dataset(http, name, headers, new_dataset)
        if tag is not None:
            # Tags never move, so a taken tag would fail after the commit.
            taken = {r.name: r.revision for r in await _get_refs(http, name)}
            if tag in taken:
                raise TagError(
                    f"Tag {tag} already names revision {taken[tag]} of {name}: "
                    f"pick another tag, or delete it first."
                )

        hashed = []
        for file in entries:
            on_progress = progress.hashing(file.path) if progress is not None else None
            hashed.append(await asyncio.to_thread(file.hashed, on_progress))

        resp = await http.post(
            f"{base}/uploads",
            json=UploadSessionRequest(
                message=message, files=[f.declaration() for f in hashed]
            ).model_dump(exclude_none=True),
            headers=headers,
        )
        _check(resp, name, "open an upload session for")
        session = UploadSession.model_validate(resp.json())
        session_url = f"{base}/uploads/{quote(session.upload_id)}"
        log.info("Opened upload session %s", session.upload_id)

        committed = False
        try:
            results = await async_send_batch(
                [f.path for f in hashed],
                f"{get_api_url()}{session.transfer_url}",
                parallel=max_workers,
                progress=progress,
                api_key=key,
                client=http,
                timeout=_NO_TIMEOUT,
            )
            failed = [r for r in results if r.error is not None]
            for result in failed:
                error = result.error
                if (
                    isinstance(error, httpx.HTTPStatusError)
                    and error.response.status_code == 401
                ):
                    raise AuthenticationError(
                        f"The server rejected the API key while uploading "
                        f"{result.filename}."
                    )
            if failed:
                names = ", ".join(r.filename for r in failed)
                raise UploadError(f"Failed to upload {names}") from failed[0].error

            resp = await _commit(http, f"{session_url}/commit", headers)
            _check(resp, name, "commit to")
            committed = True
        finally:
            if not committed:
                await asyncio.shield(_abort(http, session_url, headers))

        rev = resp.json()["revision"]
        log.info("Committed %s@%s", name, rev)
        if tag is not None:
            try:
                await _put_tag(http, name, tag, rev, key)
            except (TagError, DatasetNotFoundError, httpx.HTTPError) as exc:
                raise TagError(
                    f"Committed {name}@{rev}, but could not tag it {tag}: {exc}"
                ) from exc
        resp = await http.get(f"{base}/revisions/{quote(rev)}")
        _check(resp, name, "read the new revision of")
        return Revision.model_validate(resp.json())
    finally:
        if owns_client:
            await http.aclose()


def upload_dataset(
    name: str,
    files: Sequence[UploadEntry],
    *,
    message: str = "",
    split: str = DEFAULT_SPLIT,
    config: str | None = None,
    api_key: str | None = None,
    max_workers: int = 4,
    create: bool = False,
    dataset_name: str | None = None,
    description: str | None = None,
    card_md: str | None = None,
    tag: str | None = None,
    show_progress: bool = False,
) -> Revision:
    """Upload MSZX files to the server dataset *name* as a new revision.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug``.  The dataset must exist unless
        *create* is set.
    files:
        ``.mszx`` files: paths, or ``(path, split)`` / ``(path, split,
        config)`` tuples.  Names must be distinct.  The revision is
        ``main``'s files plus these, each replacing a file of the same name
        in the same split and config.
    message:
        The revision's commit message.
    split, config:
        Split and config of files given as plain paths.
    api_key:
        An admin API key (``msd_…``); defaults to ``MS_API_KEY``.  Keys
        are minted by the server's operator.
    max_workers:
        Number of parallel uploads.
    create:
        Create the dataset, with no files, if it doesn't exist.  Its
        namespace must exist: namespaces are created by the server's
        operator.  Off by default, so a mistyped name can't create a stray
        dataset.
    dataset_name, description, card_md:
        Display name, description and Markdown card of a dataset created
        by *create*; ignored if the dataset exists.
    tag:
        Tag the new revision, e.g. ``v1.0``, so it can be downloaded with
        ``revision="v1.0"``.  Checked to be a valid name not already used
        before anything is uploaded.
    show_progress:
        Show hashing and upload progress bars.

    Returns the committed `Revision` (with *tag* in its ``refs``).

    Raises
    ------
    AuthenticationError
        No key, or the server rejected it.  Raised before any file data is
        sent.
    DatasetNotFoundError
        The dataset doesn't exist (and *create* isn't set), or its
        namespace doesn't.  Raised before any file is hashed or sent.
    UploadError
        A transfer failed or the server refused the commit, e.g. because a
        file changed after it was hashed (the message names the file).
    TagError
        *tag* already names a revision (raised before any file is hashed
        or sent), or tagging the committed revision failed (the message
        names the revision, which stays committed).
    ValueError
        A file is missing, not ``.mszx``, or two share a name, or *tag*
        isn't a valid tag name.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_upload_dataset` there.
    """
    progress_bar: Progress | None = None
    callbacks: _RichUploadProgress | None = None
    if show_progress:
        progress_bar = Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
        )
        callbacks = _RichUploadProgress(progress_bar)
    with progress_bar if progress_bar is not None else nullcontext():
        return run_sync(
            async_upload_dataset(
                name,
                files,
                message=message,
                split=split,
                config=config,
                api_key=api_key,
                max_workers=max_workers,
                create=create,
                dataset_name=dataset_name,
                description=description,
                card_md=card_md,
                tag=tag,
                progress=callbacks,
            ),
            "async_upload_dataset",
        )


async def async_update_dataset(
    name: str,
    *,
    dataset_name: str | None = None,
    description: str | None = None,
    card_md: str | None = None,
    api_key: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> DatasetInfo:
    """Async `update_dataset`.  *client* is used for the request."""
    namespace, slug = parse_dataset_name(name)
    changes = DatasetUpdateRequest(
        name=dataset_name, description=description, card_md=card_md
    ).model_dump(exclude_none=True)
    if not changes:
        raise ValueError(
            "Nothing to update: give a name, a description or a card "
            "(dataset_name=, description=, card_md=)."
        )
    key = _require_key(api_key)

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=_TIMEOUT)
    try:
        resp = await http.patch(
            api_endpoint(f"/datasets/{quote(namespace)}/{quote(slug)}"),
            json=changes,
            headers={"Authorization": f"Bearer {key}"},
        )
        _check(resp, name, "update")
        log.info("Updated %s: %s", name, ", ".join(changes))
        return DatasetInfo.model_validate(resp.json())
    finally:
        if owns_client:
            await http.aclose()


def update_dataset(
    name: str,
    *,
    dataset_name: str | None = None,
    description: str | None = None,
    card_md: str | None = None,
    api_key: str | None = None,
) -> DatasetInfo:
    """Change the display name, description or card of the server dataset
    *name*.

    Only the fields given are sent; the others keep their values.  A new
    card replaces the dataset's license and tags, which the server reads
    from its YAML front matter.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug``.  The namespace and slug can't be
        changed.
    dataset_name, description, card_md:
        The new display name, description and Markdown card.  At least one
        must be given.
    api_key:
        An admin API key (``msd_…``); defaults to ``MS_API_KEY``.

    Returns the updated dataset as a `DatasetInfo`.

    Raises
    ------
    AuthenticationError
        No key, or the server rejected it.
    DatasetNotFoundError
        The dataset doesn't exist.
    UploadError
        The server refused the change, e.g. a card whose front matter has
        an unknown license or tag value (the message names the field).
    ValueError
        No field to change was given, or *name* isn't ``namespace/slug``.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_update_dataset` there.
    """
    return run_sync(
        async_update_dataset(
            name,
            dataset_name=dataset_name,
            description=description,
            card_md=card_md,
            api_key=api_key,
        ),
        "async_update_dataset",
    )
