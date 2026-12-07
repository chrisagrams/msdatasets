"""Core download logic for fetching datasets from the server."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from mscompress.datasets.torch import MSCompressDataset

import httpx
from mstransfer.client import (
    DownloadRequest,
    async_download_batch,
    async_download_file,
)
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from msdatasets.client import (
    ensure_all_extracted,
    ensure_extracted,
    fetch_manifest,
    trigger_repo_import,
)
from msdatasets.config import get_api_url, get_dataset_dir
from msdatasets.exceptions import DownloadError
from msdatasets.models import (
    Dataset,
    DatasetPart,
    Manifest,
    RepoImportEvent,
    RepoImportStatus,
    RepoSource,
)
from msdatasets.utils import run_sync

StoreFormat = Literal["mszx", "msz", "mzml"]

_STORE_FORMAT_EXT: dict[StoreFormat, str] = {
    "mszx": ".mszx",
    "msz": ".msz",
    "mzml": ".mzML",
}


def _target_filename(src_filename: str, store_as: StoreFormat) -> str:
    """Return the on-disk filename for *src_filename* after format conversion."""
    return str(Path(src_filename).with_suffix(_STORE_FORMAT_EXT[store_as]))


_STATUS_LABELS: dict[RepoImportStatus, str] = {
    RepoImportStatus.PENDING: "Pending",
    RepoImportStatus.DOWNLOADING: "Downloading",
    RepoImportStatus.CONVERTING: "Converting to MSZX",
    RepoImportStatus.INDEXING: "Indexing",
    RepoImportStatus.COMPLETE: "Complete",
}

log = logging.getLogger("msdatasets")

_REPO_PATTERN = re.compile(
    r"^(?P<source>pride|massive)/(?P<accession>[^\[\]/]+)(?:\[(?P<files>[^\]]+)\])?$"
)

_HF_PATTERN = re.compile(
    r"^hf/(?P<owner>[^/\[\]]+)/(?P<repo>[^/\[\]]+)(?:\[(?P<files>[^\]]+)\])?$"
)


def _parse_repo_spec(
    dataset_id: str,
) -> tuple[RepoSource, str, list[str] | None] | None:
    """Parse a ``{source}/{accession}[files]`` spec.

    Returns ``(source, accession, filenames)`` if *dataset_id* matches the
    repository pattern, otherwise ``None``.
    """
    match = _REPO_PATTERN.match(dataset_id)
    if not match:
        return None
    source = RepoSource(match.group("source"))
    accession = match.group("accession")
    files_group = match.group("files")
    filenames = [f.strip() for f in files_group.split(",")] if files_group else None
    return source, accession, filenames


def _parse_hf_spec(dataset_id: str) -> tuple[str, list[str] | None] | None:
    """Parse an ``hf/<owner>/<repo>[files]`` spec.

    Returns ``(repo_id, filenames)`` if *dataset_id* matches the HF pattern,
    otherwise ``None``.
    """
    match = _HF_PATTERN.match(dataset_id)
    if not match:
        return None
    repo_id = f"{match.group('owner')}/{match.group('repo')}"
    files_group = match.group("files")
    filenames = [f.strip() for f in files_group.split(",")] if files_group else None
    return repo_id, filenames


def verify_part(
    path: Path, expected: str | None, store_as: StoreFormat = "mszx"
) -> None:
    """Check a downloaded dataset part against its expected sha256 digest.

    *expected* is the hex digest the server reports for the part (the
    manifest's ``sha256``, or the extraction task's result); ``None`` means
    unknown and skips the check.  The digest covers the ``.mszx`` the
    server serves, so only ``store_as="mszx"`` files can be checked.

    On a mismatch the file is deleted, so the next download fetches it
    again rather than trusting the cache, and `DownloadError` is raised.
    """
    if expected is None or store_as != "mszx":
        return
    with path.open("rb") as fh:
        actual = hashlib.file_digest(fh, "sha256").hexdigest()
    if actual != expected:
        path.unlink(missing_ok=True)
        raise DownloadError(
            f"Checksum mismatch for {path.name}: expected sha256 {expected}, "
            f"got {actual}"
        )
    log.debug("Verified sha256 of %s", path.name)


def _import_torch_dataset() -> type[MSCompressDataset]:
    """Import MSCompressDataset, raising a helpful error if torch is missing."""
    try:
        from mscompress.datasets.torch import MSCompressDataset
    except ImportError:
        raise ImportError(
            "Loading a dataset as a PyTorch Dataset requires the 'torch' extra. "
            "Install it with: pip install msdatasets[torch]"
        ) from None
    return MSCompressDataset


def _http_client() -> httpx.AsyncClient:
    """The client for manifest, extraction and import requests."""
    timeout = httpx.Timeout(10.0, read=None)
    return httpx.AsyncClient(follow_redirects=True, timeout=timeout)


async def async_download_part(
    part: DatasetPart,
    dest_dir: Path,
    *,
    store_as: StoreFormat = "mszx",
    skip_existing: bool = False,
    force: bool = False,
) -> Path:
    """Async `download_part`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    download_url = f"{get_api_url()}{part.download_url}"
    dest = dest_dir / part.filename
    log.debug("Downloading %s via %s", part.filename, download_url)

    async with _http_client() as client:
        expected = await ensure_extracted(client, part)

    # mstransfer leaves an existing file alone under skip_existing; only
    # verify bytes this call actually wrote.
    reused = skip_existing and not force and dest.exists()

    result: Path = await async_download_file(
        download_url,
        dest,
        store_as=store_as,
        skip_existing=skip_existing,
        force=force,
    )
    if not reused:
        verify_part(result, expected, store_as)
    return result


def download_part(
    part: DatasetPart,
    dest_dir: Path,
    *,
    store_as: StoreFormat = "mszx",
    skip_existing: bool = False,
    force: bool = False,
) -> Path:
    """Download a single dataset part to *dest_dir* via mstransfer.

    If the server needs to extract the file first (202 Accepted), polls
    the task endpoint until the file is ready, then downloads via the
    mstransfer endpoint.  When *store_as* is ``"msz"`` or ``"mzml"``,
    the downloaded ``.mszx`` is converted client-side by mstransfer.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_download_part` there.
    """
    return run_sync(
        async_download_part(
            part, dest_dir, store_as=store_as, skip_existing=skip_existing, force=force
        ),
        "async_download_part",
    )


class _RichImportProgress:
    """Adapts a rich `Progress` bar to the repo-import ``on_progress``
    callback protocol.

    Every event (not just DOWNLOADING ticks) flows through one entry
    point so tasks are created lazily, keyed consistently by
    ``event.job_id``, and their description tracks the current status.
    """

    def __init__(self, progress: Progress) -> None:
        self._progress = progress
        self._tasks: dict[str, TaskID] = {}

    @staticmethod
    def _describe(file_name: str, status: RepoImportStatus) -> str:
        label = _STATUS_LABELS.get(status, status.value)
        return f"{file_name}: {label}"

    def on_progress(self, event: RepoImportEvent) -> None:
        file_name = event.file_name or event.job_id
        description = self._describe(file_name, event.status)

        task_id = self._tasks.get(event.job_id)
        if task_id is None:
            task_id = self._progress.add_task(description, start=False, total=None)
            self._tasks[event.job_id] = task_id
        task = self._progress.tasks[task_id]

        # Content-Length may only show up on later ticks (chunked → known
        # total), and a file the server already had arrives as one COMPLETE
        # event carrying its size.
        total = event.total_bytes if event.total_bytes is not None else task.total
        completed = task.completed
        if event.status == RepoImportStatus.DOWNLOADING:
            if event.bytes_downloaded is not None:
                completed = event.bytes_downloaded
        elif event.status == RepoImportStatus.COMPLETE:
            if total is None:
                # No size ever reported: what arrived is the whole file.
                total = completed
            completed = total

        if event.status in (RepoImportStatus.DOWNLOADING, RepoImportStatus.COMPLETE):
            # An unstarted task pulses; a finished one must not.
            self._progress.start_task(task_id)
        self._progress.update(
            task_id, description=description, total=total, completed=completed
        )


class _RichBatchProgress:
    """Adapts a rich `Progress` bar to mstransfer's
    `BatchDownloadProgress` callback protocol."""

    def __init__(self, progress: Progress) -> None:
        self._progress = progress
        self._tasks: dict[str, TaskID] = {}

    def on_file_start(self, filename: str, total_bytes: int | None) -> None:
        self._tasks[filename] = self._progress.add_task(filename, total=total_bytes)

    def on_file_total(self, filename: str, total_bytes: int | None) -> None:
        # mstransfer learns the size from the GET response, after on_file_start.
        if filename in self._tasks:
            self._progress.update(self._tasks[filename], total=total_bytes)

    def on_file_progress(self, filename: str, bytes_delta: int) -> None:
        if filename in self._tasks:
            self._progress.update(self._tasks[filename], advance=bytes_delta)

    def on_file_complete(self, filename: str) -> None:
        pass

    def on_file_error(self, filename: str, error: Exception) -> None:
        if filename in self._tasks:
            self._progress.update(
                self._tasks[filename],
                description=f"[red]{filename} (error)",
            )


def get_manifest(
    name: str,
    *,
    revision: str | None = None,
    split: str | list[str] | None = None,
    config: str | None = None,
    filenames: list[str] | None = None,
    member: str | list[str] | None = None,
) -> Manifest:
    """Fetch the manifest of a dataset: the parts a download would fetch.

    Nothing is extracted or downloaded.  Each part lists the members (runs)
    it covers in ``part.members``, with their spectra counts and acquisition
    types.  The filters are those of `download_dataset`.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug``.
    revision:
        A ref name or revision hash; defaults to ``main`` on the server.
    split, config, filenames, member:
        Narrow the parts, as in `download_dataset`.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_get_manifest` there.
    """
    return run_sync(
        async_get_manifest(
            name,
            revision=revision,
            split=split,
            config=config,
            filenames=filenames,
            member=member,
        ),
        "async_get_manifest",
    )


async def async_get_manifest(
    name: str,
    *,
    revision: str | None = None,
    split: str | list[str] | None = None,
    config: str | None = None,
    filenames: list[str] | None = None,
    member: str | list[str] | None = None,
) -> Manifest:
    """Async `get_manifest`."""
    async with _http_client() as client:
        return await fetch_manifest(
            name,
            revision=revision,
            split=[split] if isinstance(split, str) else split,
            config=config,
            filenames=filenames,
            member=[member] if isinstance(member, str) else member,
            client=client,
        )


def download_dataset(
    name: str,
    *,
    revision: str | None = None,
    split: str | list[str] | None = None,
    config: str | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    filenames: list[str] | None = None,
    member: str | list[str] | None = None,
    store_as: StoreFormat = "mszx",
    output_dir: Path | None = None,
) -> Dataset:
    """Download a dataset and return a `Dataset` pointing to local files.

    Parameters
    ----------
    name:
        Dataset name, ``namespace/slug`` (e.g. ``my-lab/my-dataset``).
    revision:
        A ref name (``main``, a tag such as ``v1.0``) or a revision hash.
        Defaults to ``main`` on the server.
    split:
        Only download parts in this split (or any of these splits), e.g.
        ``"train"``.
    config:
        Only download parts in this config.
    force_download:
        Re-download parts even if they already exist on disk.
    show_progress:
        Show a ``rich`` progress bar during download.
    max_workers:
        Maximum number of parallel downloads.
    filenames:
        Optional list of filenames to include. When provided, the server
        returns a manifest containing only matching parts.
    member:
        Only download these members (runs) of the dataset's archives: a
        member name, with or without ``.msz`` (``"yeast"``), or
        ``"file:name"`` for the member of one archive
        (``"nine_species:yeast"``).  Picking some members of an archive
        downloads one ``{stem}.{member}.mszx`` part per member instead of
        the whole archive.  A member that matches nothing is skipped.
        `get_manifest` lists the members.
    store_as:
        On-disk format for downloaded parts.  Defaults to ``"mszx"`` (the
        raw archive shipped by the server).  Set to ``"msz"`` to extract
        the inner MSZ, or ``"mzml"`` to decompress fully to mzML.
        Conversion is handled by mstransfer.  Checksums are verified only
        for ``"mszx"``, since the server's digest covers the archive.
    output_dir:
        Optional destination directory.  When set, files are written
        directly here and the cache layout from `get_dataset_dir`
        (``{namespace}/{slug}/{revision}``) is bypassed.  Useful for
        one-off downloads outside the shared cache.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_download_dataset` there.
    """
    return run_sync(
        async_download_dataset(
            name,
            revision=revision,
            split=split,
            config=config,
            force_download=force_download,
            show_progress=show_progress,
            max_workers=max_workers,
            filenames=filenames,
            member=member,
            store_as=store_as,
            output_dir=output_dir,
        ),
        "async_download_dataset",
    )


async def async_download_dataset(
    name: str,
    *,
    revision: str | None = None,
    split: str | list[str] | None = None,
    config: str | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    filenames: list[str] | None = None,
    member: str | list[str] | None = None,
    store_as: StoreFormat = "mszx",
    output_dir: Path | None = None,
) -> Dataset:
    """Async `download_dataset`."""
    log.info("Downloading dataset %s%s", name, f"@{revision}" if revision else "")
    splits = [split] if isinstance(split, str) else split
    members = [member] if isinstance(member, str) else member

    async def _fetch_and_extract() -> tuple[
        Manifest, Path, list[Path], list[DatasetPart], list[str | None]
    ]:
        async with _http_client() as client:
            manifest_ = await fetch_manifest(
                name,
                revision=revision,
                split=splits,
                config=config,
                filenames=filenames,
                member=members,
                client=client,
            )

            # The cache is keyed by the resolved revision, which is only
            # known once the server has answered.
            dataset_dir_ = (
                output_dir
                if output_dir is not None
                else get_dataset_dir(manifest_.full_name, manifest_.revision)
            )
            dataset_dir_.mkdir(parents=True, exist_ok=True)
            log.debug("Dataset directory: %s", dataset_dir_)

            # Persist manifest locally for offline inspection
            manifest_path = dataset_dir_ / "manifest.json"
            manifest_path.write_text(manifest_.model_dump_json(indent=2))

            cached: list[Path] = []
            to_download: list[DatasetPart] = []

            # Skip files that are already on disk, unless *force_download* is True.
            # Cache is keyed by the target on-disk filename, so switching
            # --store-as triggers a re-download rather than using a stale
            # artifact in a different format.
            for part in manifest_.parts:
                dest = dataset_dir_ / _target_filename(part.filename, store_as)
                if dest.exists() and not force_download:
                    log.debug("Cached, skipping: %s", dest.name)
                    cached.append(dest)
                else:
                    to_download.append(part)

            # For files that need to be downloaded,
            # ensure they are extracted and ready on the server.
            digests: list[str | None] = []
            if to_download:
                log.info(
                    "Downloading %d/%d part(s)",
                    len(to_download),
                    manifest_.total_parts,
                )
                digests = await ensure_all_extracted(client, to_download)
            else:
                log.info("All %d part(s) already cached", manifest_.total_parts)

            return manifest_, dataset_dir_, cached, to_download, digests

    (
        manifest,
        dataset_dir,
        files,
        parts_to_download,
        digests,
    ) = await _fetch_and_extract()

    # Download all ready files via mstransfer.
    if parts_to_download:
        base_url = get_api_url()
        requests = [
            DownloadRequest(
                url=f"{base_url}{part.download_url}",
                dest=dataset_dir / part.filename,
            )
            for part in parts_to_download
        ]

        progress_bar: Progress | None = None
        batch_progress: _RichBatchProgress | None = None
        if show_progress:
            progress_bar = Progress(
                TextColumn("[bold blue]{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
            )
            batch_progress = _RichBatchProgress(progress_bar)

        ctx = progress_bar if progress_bar is not None else _NullContext()
        with ctx:
            results = await async_download_batch(
                requests,
                store_as=store_as,
                parallel=max_workers,
                progress=batch_progress,
            )

        failed = [r for r in results if r.error is not None]
        if failed:
            names = ", ".join(r.filename for r in failed)
            raise DownloadError(
                f"Failed to download {len(failed)} part(s): {names}"
            ) from failed[0].error

        # Results come back in request order, matching *digests*.
        for result, expected in zip(results, digests, strict=True):
            if result.response is None:
                continue
            if not result.response.skipped:
                verify_part(result.response.path, expected, store_as)
            files.append(result.response.path)

    # Ensure files are ordered by part_index.  `files` entries use the
    # target extension (set by mstransfer), so key the lookup by that name.
    file_map = {p.name: p for p in files}
    ordered_files = [
        file_map[target]
        for part in manifest.parts
        if (target := _target_filename(part.filename, store_as)) in file_map
    ]

    ds = Dataset(
        dataset_id=manifest.dataset_id,
        dataset_name=manifest.dataset_name,
        cache_dir=dataset_dir,
        files=ordered_files,
        full_name=manifest.full_name,
        revision=manifest.revision,
    )
    log.info("Dataset ready: %d file(s) in %s", len(ds), dataset_dir)
    return ds


def download_repo_dataset(
    source: RepoSource | str,
    accession: str,
    *,
    filenames: list[str] | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    store_as: StoreFormat = "mszx",
    output_dir: Path | None = None,
) -> Dataset:
    """Trigger a repository import and download the resulting dataset.

    Posts to ``/api/v1/repositories/{source}/projects/{accession}/dataset``
    to create a dataset from a PRIDE or MassIVE project.  The endpoint is
    idempotent—calling it for an already-imported project returns the
    existing dataset and job statuses.  The server names the dataset
    ``{source}/{accession}`` and the latest import is on ``main``.

    Parameters
    ----------
    source:
        Repository source (``"pride"`` or ``"massive"``).
    accession:
        Project accession (e.g. ``PXD075509`` for PRIDE, ``MSV000078787`` for
        MassIVE).
    filenames:
        Optional list of specific filenames to import. When *None*, all
        files in the project are imported.
    force_download:
        Re-download parts even if they already exist on disk.
    show_progress:
        Show a ``rich`` progress bar during download.
    max_workers:
        Maximum number of parallel downloads.
    store_as:
        On-disk format for downloaded parts.  See `download_dataset`.
    output_dir:
        Optional destination directory.  See `download_dataset`.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_download_repo_dataset` there.
    """
    return run_sync(
        async_download_repo_dataset(
            source,
            accession,
            filenames=filenames,
            force_download=force_download,
            show_progress=show_progress,
            max_workers=max_workers,
            store_as=store_as,
            output_dir=output_dir,
        ),
        "async_download_repo_dataset",
    )


async def async_download_repo_dataset(
    source: RepoSource | str,
    accession: str,
    *,
    filenames: list[str] | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    store_as: StoreFormat = "mszx",
    output_dir: Path | None = None,
) -> Dataset:
    """Async `download_repo_dataset`."""
    source = RepoSource(source)
    console = Console(stderr=True)

    async def _import() -> str:
        """Run the import; return the dataset's ``namespace/slug`` name."""
        async with _http_client() as client:
            if show_progress:
                progress = Progress(
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(),
                    DownloadColumn(),
                    TransferSpeedColumn(),
                    TimeRemainingColumn(),
                    console=console,
                    transient=False,
                )
                import_progress = _RichImportProgress(progress)
                with progress:
                    result = await trigger_repo_import(
                        source,
                        accession,
                        filenames=filenames,
                        client=client,
                        on_progress=import_progress.on_progress,
                    )
            else:
                result = await trigger_repo_import(
                    source, accession, filenames=filenames, client=client
                )
            return result.dataset_name

    full_name = await _import()

    return await async_download_dataset(
        full_name,
        force_download=force_download,
        show_progress=show_progress,
        max_workers=max_workers,
        filenames=filenames,
        store_as=store_as,
        output_dir=output_dir,
    )


def load_repo_dataset(
    source: RepoSource | str,
    accession: str,
    *,
    filenames: list[str] | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    load_psms: bool = False,
    cache_bytes: int | None = None,
    max_open_files: int | None = None,
) -> MSCompressDataset:
    """Trigger a repository import and return an `MSCompressDataset` once ready.

    Convenience wrapper around `download_repo_dataset` that loads the
    downloaded files into an `mscompress.datasets.torch.MSCompressDataset`.
    Requires PyTorch to be installed.

    *load_psms*, *cache_bytes*, and *max_open_files* are forwarded to
    ``MSCompressDataset``.  With *load_psms* set, the dataset's
    ``__getitem__`` returns ``(mz, intensity, psms)`` instead of just
    ``(mz, intensity)``, where *psms* is a list of PSM row dicts read from
    the mzTab tables stored in each ``.mszx`` archive.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_load_repo_dataset` there.
    """
    return run_sync(
        async_load_repo_dataset(
            source,
            accession,
            filenames=filenames,
            force_download=force_download,
            show_progress=show_progress,
            max_workers=max_workers,
            load_psms=load_psms,
            cache_bytes=cache_bytes,
            max_open_files=max_open_files,
        ),
        "async_load_repo_dataset",
    )


async def async_load_repo_dataset(
    source: RepoSource | str,
    accession: str,
    *,
    filenames: list[str] | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    load_psms: bool = False,
    cache_bytes: int | None = None,
    max_open_files: int | None = None,
) -> MSCompressDataset:
    """Async `load_repo_dataset`."""
    dataset_cls = _import_torch_dataset()
    ds = await async_download_repo_dataset(
        source,
        accession,
        filenames=filenames,
        force_download=force_download,
        show_progress=show_progress,
        max_workers=max_workers,
    )
    return dataset_cls(
        ds.cache_dir,
        load_psms=load_psms,
        cache_bytes=cache_bytes,
        max_open_files=max_open_files,
    )


def load_dataset(
    dataset_id: str,
    *,
    revision: str | None = None,
    split: str | list[str] | None = None,
    config: str | None = None,
    member: str | list[str] | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    load_psms: bool = False,
    cache_bytes: int | None = None,
    max_open_files: int | None = None,
) -> MSCompressDataset:
    """Download a dataset and return an `MSCompressDataset`.

    Convenience wrapper around `download_dataset` that loads the
    downloaded files into an `mscompress.datasets.torch.MSCompressDataset`
    ready for iteration.  Requires PyTorch to be installed.

    If *dataset_id* matches the pattern ``{source}/<accession>`` (e.g.
    ``pride/PXD075509`` or ``massive/MSV000078787``), the repository import
    flow is used instead.  A specific filename subset may be specified in
    square brackets: ``pride/PXD000001[file1.raw,file2.mzML]``.

    If *dataset_id* matches ``hf/<owner>/<repo>`` (e.g.
    ``hf/myorg/proteomics-bench``), files are pulled directly from the
    HuggingFace dataset repo.  Requires the ``hf`` extra.

    Parameters
    ----------
    dataset_id:
        Dataset name on the server (``namespace/slug``), or a repository
        specifier like ``pride/PXD075509``, ``massive/MSV000078787``, or
        ``hf/<owner>/<repo>[file1.mszx,file2.mszx]``.
    revision:
        Server datasets only: a ref name (``main``, a tag) or revision hash.
    split:
        Server datasets only: load just this split (or these splits).
    config:
        Server datasets only: load just this config.
    member:
        Server datasets only: load just these members (runs), as in
        `download_dataset`.
    force_download:
        Re-download parts even if they already exist on disk.
    show_progress:
        Show a ``rich`` progress bar during download.
    max_workers:
        Maximum number of parallel downloads.
    load_psms:
        Load PSMs alongside spectra (forwarded to
        ``mscompress.datasets.torch.MSCompressDataset``).  When set, the
        returned dataset's ``__getitem__`` yields ``(mz, intensity, psms)``
        instead of ``(mz, intensity)``, where *psms* is a list of PSM row
        dicts read from the mzTab tables stored in each ``.mszx`` archive.
    cache_bytes:
        Byte budget for ``MSCompressDataset``'s decompressed-block cache.
        ``None`` uses the mscompress default.
    max_open_files:
        Maximum number of files ``MSCompressDataset`` keeps open at once.
        ``None`` uses the mscompress default.

    Can't be called while an event loop is running (as in Jupyter):
    await `async_load_dataset` there.
    """
    return run_sync(
        async_load_dataset(
            dataset_id,
            revision=revision,
            split=split,
            config=config,
            member=member,
            force_download=force_download,
            show_progress=show_progress,
            max_workers=max_workers,
            load_psms=load_psms,
            cache_bytes=cache_bytes,
            max_open_files=max_open_files,
        ),
        "async_load_dataset",
    )


async def async_load_dataset(
    dataset_id: str,
    *,
    revision: str | None = None,
    split: str | list[str] | None = None,
    config: str | None = None,
    member: str | list[str] | None = None,
    force_download: bool = False,
    show_progress: bool = True,
    max_workers: int = 4,
    load_psms: bool = False,
    cache_bytes: int | None = None,
    max_open_files: int | None = None,
) -> MSCompressDataset:
    """Async `load_dataset`.

    HuggingFace specs are downloaded by ``huggingface_hub``, which blocks;
    it runs in a worker thread.
    """
    hf_spec = _parse_hf_spec(dataset_id)
    if hf_spec is not None:
        from msdatasets.hf import load_hf_dataset

        repo_id, filenames = hf_spec
        return await asyncio.to_thread(
            load_hf_dataset,
            repo_id,
            filenames=filenames,
            revision=revision,
            force_download=force_download,
            show_progress=show_progress,
            load_psms=load_psms,
            cache_bytes=cache_bytes,
            max_open_files=max_open_files,
        )

    repo_spec = _parse_repo_spec(dataset_id)
    if repo_spec is not None:
        source, accession, filenames = repo_spec
        return await async_load_repo_dataset(
            source,
            accession,
            filenames=filenames,
            force_download=force_download,
            show_progress=show_progress,
            max_workers=max_workers,
            load_psms=load_psms,
            cache_bytes=cache_bytes,
            max_open_files=max_open_files,
        )

    dataset_cls = _import_torch_dataset()

    ds = await async_download_dataset(
        dataset_id,
        revision=revision,
        split=split,
        config=config,
        member=member,
        force_download=force_download,
        show_progress=show_progress,
        max_workers=max_workers,
    )
    return dataset_cls(
        ds.cache_dir,
        load_psms=load_psms,
        cache_bytes=cache_bytes,
        max_open_files=max_open_files,
    )


class _NullContext:
    """Minimal context manager for Python 3.10 compatibility."""

    def __enter__(self) -> _NullContext:
        return self

    def __exit__(self, *exc: object) -> None:
        pass
