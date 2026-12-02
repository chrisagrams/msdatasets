"""Upload MSZX files to a server dataset as a new revision.

Follows the server's upload-session flow:

1. hash each file locally (SHA-256 and size);
2. ``POST /api/v1/datasets/{namespace}/{slug}/uploads`` declares them and
   opens a session;
3. the files go to the session's ``transfer_url`` through
   ``mstransfer.client``;
4. ``POST .../uploads/{upload_id}/commit`` verifies, indexes and commits
   them (retried on network errors: it is idempotent).

If anything fails, or the upload is interrupted, before the commit
succeeds, the session is aborted (``DELETE .../uploads/{upload_id}``).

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
from dataclasses import dataclass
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

from msdatasets.config import (
    api_endpoint,
    get_api_key,
    get_api_url,
    parse_dataset_name,
)
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    UploadError,
)
from msdatasets.models import Revision, UploadSession

log = logging.getLogger("msdatasets")

DEFAULT_SPLIT = "train"

#: A file to upload: a path, or ``(path, split)`` / ``(path, split, config)``.
UploadEntry = str | Path | tuple[str | Path, str] | tuple[str | Path, str, str | None]

_CHUNK = 1 << 20
_COMMIT_ATTEMPTS = 3
# Opening, aborting and reading are quick; transfers and the commit (which
# hashes and indexes every file on the server) are not, so they don't time
# out once connected.
_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
_NO_TIMEOUT = httpx.Timeout(None, connect=10.0)


@dataclass(frozen=True)
class _File:
    path: Path
    split: str
    config: str | None
    sha256: str = ""
    size: int = 0

    def declaration(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "path": self.path.name,
            "split": self.split,
            "sha256": self.sha256,
            "size": self.size,
        }
        if self.config is not None:
            body["config"] = self.config
        return body


def _normalize(
    entries: Sequence[UploadEntry], split: str, config: str | None
) -> list[_File]:
    """Turn *entries* into files, checking they exist, are ``.mszx`` and
    have distinct names (the server keeps a session's files by name)."""
    if not entries:
        raise ValueError("No files to upload")
    files: list[_File] = []
    seen: dict[str, Path] = {}
    for entry in entries:
        if isinstance(entry, tuple):
            path, file_split = Path(entry[0]), entry[1]
            file_config = entry[2] if len(entry) > 2 else config
        else:
            path, file_split, file_config = Path(entry), split, config
        if not path.is_file():
            raise ValueError(f"Not a file: {path}")
        if path.suffix != ".mszx":
            raise ValueError(f"Only .mszx files can be uploaded: {path}")
        key = path.name.casefold()
        if key in seen:
            raise ValueError(f"Two files are named {path.name}: {seen[key]} and {path}")
        seen[key] = path
        files.append(_File(path, file_split, file_config))
    return files


def _hash(file: _File, on_progress: Callable[[int], None] | None = None) -> _File:
    digest = hashlib.sha256()
    size = 0
    with file.path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
            if on_progress is not None:
                on_progress(len(chunk))
    return _File(file.path, file.split, file.config, digest.hexdigest(), size)


def _detail(resp: httpx.Response) -> str:
    """The server's explanation of an error response."""
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):  # FastAPI validation errors
        return "; ".join(
            str(e.get("msg", e)) if isinstance(e, dict) else str(e) for e in detail
        )
    return f"HTTP {resp.status_code}"


def _check(resp: httpx.Response, name: str, action: str) -> None:
    """Raise the right error for a failed response; return if it succeeded."""
    if resp.status_code == 401:
        raise AuthenticationError(
            f"The server rejected the API key (revoked, expired or wrong) "
            f"while trying to {action} {name}."
        )
    if resp.status_code == 404:
        raise DatasetNotFoundError(f"{_detail(resp)}: {name}")
    if resp.status_code >= 400:
        raise UploadError(f"Could not {action} {name}: {_detail(resp)}")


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
    progress: _RichUploadProgress | None = None,
    client: httpx.AsyncClient | None = None,
) -> Revision:
    """Async `upload_dataset`.  *client* is used for every request, the
    file transfers included."""
    namespace, slug = parse_dataset_name(name)
    key = get_api_key(api_key)
    if key is None:
        raise AuthenticationError(
            "No API key: pass api_key= or set MS_API_KEY. Admin keys are "
            "minted by the server's operator."
        )
    entries = _normalize(files, split, config)
    headers = {"Authorization": f"Bearer {key}"}
    base = api_endpoint(f"/datasets/{quote(namespace)}/{quote(slug)}")

    hashed = []
    for file in entries:
        on_progress = progress.hashing(file.path) if progress is not None else None
        hashed.append(await asyncio.to_thread(_hash, file, on_progress))

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=_TIMEOUT)
    try:
        resp = await http.post(
            f"{base}/uploads",
            json={"message": message, "files": [f.declaration() for f in hashed]},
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
    show_progress: bool = False,
) -> Revision:
    """Upload MSZX files to the server dataset *name* as a new revision.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug``.  The dataset must exist.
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
    show_progress:
        Show hashing and upload progress bars.

    Returns the committed `Revision`.

    Raises
    ------
    AuthenticationError
        No key, or the server rejected it.  Raised before any file data is
        sent.
    DatasetNotFoundError
        The dataset doesn't exist.
    UploadError
        A transfer failed or the server refused the commit, e.g. because a
        file changed after it was hashed (the message names the file).
    ValueError
        A file is missing, not ``.mszx``, or two share a name.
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
        return asyncio.run(
            async_upload_dataset(
                name,
                files,
                message=message,
                split=split,
                config=config,
                api_key=api_key,
                max_workers=max_workers,
                progress=callbacks,
            )
        )
