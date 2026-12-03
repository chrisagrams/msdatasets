"""Async HTTP client for the msdatasets API."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from typing import TypeVar
from urllib.parse import quote

import httpx
from httpx_sse import aconnect_sse

from msdatasets.config import API_V1, api_endpoint, get_api_url, parse_dataset_name
from msdatasets.exceptions import DatasetNotFoundError, DownloadError, ExtractionError
from msdatasets.models import (
    DatasetPart,
    Manifest,
    NotificationEvent,
    RepoDatasetRequest,
    RepoDatasetResponse,
    RepoImportEvent,
    RepoImportStatus,
    RepoSource,
    TaskEvent,
)

log = logging.getLogger("msdatasets")

T = TypeVar("T", bound=NotificationEvent)


async def _iter_sse_events(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    model: type[T],
) -> AsyncIterator[tuple[str, T | None]]:
    """Connect to an SSE endpoint and yield ``(event_type, event)`` pairs.

    Events whose type is ``"done"`` yield ``None`` for the event payload
    since the terminal sentinel carries no schema-relevant data.  All
    other events are validated against *model*.
    """
    async with aconnect_sse(client, method, url) as source:
        if source.response.status_code != 200:
            raise DownloadError(
                f"SSE stream failed for {url}: HTTP {source.response.status_code}"
            )
        # Parse events as they arrive, yielding validated models
        async for sse in source.aiter_sse():
            if sse.event == "done":
                yield sse.event, None
                continue
            yield sse.event, model.model_validate_json(sse.data)


async def fetch_manifest(
    name: str,
    *,
    revision: str | None = None,
    split: list[str] | None = None,
    config: str | None = None,
    filenames: list[str] | None = None,
    member: list[str] | None = None,
    client: httpx.AsyncClient,
) -> Manifest:
    """Fetch and parse the manifest for the dataset *name* from the server.

    *name* is ``namespace/slug``.  *revision* is a ref name (``main``, a
    tag) or a ``rev``; the server defaults to ``main``.  *split*, *config*,
    *filenames* and *member* narrow the parts returned.  Each *member* is a
    member (run) name, with or without ``.msz``, or ``file:name`` for the
    member of one archive; picking some members of a whole archive returns
    one ``extract`` part per member.
    """
    namespace, slug = parse_dataset_name(name)
    url = api_endpoint(f"/datasets/{quote(namespace)}/{quote(slug)}/manifest")

    # Only send the filters that were asked for; the server applies defaults.
    params: dict[str, str | list[str]] = {}
    if revision:
        params["revision"] = revision
    if split:
        params["split"] = split
    if config:
        params["config"] = config
    if filenames:
        params["filenames"] = filenames
    if member:
        params["member"] = member
    log.debug("Fetching manifest from %s (%s)", url, params)

    resp = await client.get(url, params=params or None)

    if resp.status_code == 404:
        # The server 404s both for an unknown dataset and an unknown revision.
        detail = error_detail(resp)
        if revision and detail and "Revision" in detail:
            raise DatasetNotFoundError(f"Revision not found: {name}@{revision}")
        raise DatasetNotFoundError(f"Dataset not found: {name}")
    if resp.status_code >= 400:
        raise DownloadError(
            f"Server error {resp.status_code} fetching manifest for {name}"
        )

    # Validate and parse the manifest JSON into a Manifest model
    manifest = Manifest.model_validate(resp.json())
    log.debug(
        "Manifest: %s (%d parts)",
        manifest.full_name,
        manifest.total_parts,
    )
    return manifest


def error_detail(resp: httpx.Response) -> str | None:
    """The ``detail`` of a FastAPI error response, if it has one.

    A validation error's list of problems is joined into one string.
    """
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        return None
    if isinstance(detail, list):
        return "; ".join(
            str(e.get("msg", e)) if isinstance(e, dict) else str(e) for e in detail
        )
    return detail if isinstance(detail, str) else None


async def stream_task(client: httpx.AsyncClient, task_id: str) -> str | None:
    """Stream SSE events for an extraction task until it reaches a terminal state.

    Returns the sha256 digest of the extracted part when the server reports
    it, else ``None``.
    """
    url = api_endpoint(f"/tasks/{quote(task_id)}/stream")
    async for event_type, event in _iter_sse_events(client, "GET", url, TaskEvent):
        # Terminal events have no payload, so *event* is None and we can stop
        if event_type == "done" or event is None:
            return None
        if event.state == "complete":
            return event.digest()
        if event.state == "failed":
            raise ExtractionError(
                f"Server extraction failed: {event.error or 'unknown error'}"
            )
        log.debug("Task %s: %s", task_id, event.state)
    return None


async def ensure_extracted(client: httpx.AsyncClient, part: DatasetPart) -> str | None:
    """Ensure a dataset part is extracted and ready for download.

    Hits the extraction endpoint.  If the server returns **204** the
    file is already cached.  If the server returns **202 Accepted**,
    the JSON payload is read to obtain the ``task_id`` and the task is
    streamed via SSE until extraction completes.

    A whole stored archive (``kind == "file"``) needs no extraction: its
    digest is in the manifest, and the server is not asked.

    Returns the part's expected sha256 digest when known: from the
    manifest for a whole archive or an already-extracted part, or from the
    finished task.
    """
    if part.kind == "file":
        return part.sha256

    # Construct the URL for the extraction endpoint for this part
    url = f"{get_api_url()}{part.extract_url}"
    log.debug("Checking extraction status for %s", part.filename)

    resp = await client.get(url)

    # Already extracted and ready
    if resp.status_code == 204:
        log.debug("Already extracted: %s", part.filename)
        return part.sha256

    # Extraction queued, stream task events until complete
    if resp.status_code == 202:
        task_info = resp.json()
        task_id = task_info["task_id"]
        log.info("Extraction queued for %s (task %s)", part.filename, task_id)
        digest = await stream_task(client, task_id)
        log.debug("Extraction complete: %s", part.filename)
        return digest

    # Handle errors
    if resp.status_code == 404:
        raise DownloadError(f"Part not found: {part.filename}")

    raise DownloadError(f"Server error {resp.status_code} for {part.filename}")


async def ensure_all_extracted(
    client: httpx.AsyncClient,
    parts: list[DatasetPart],
) -> list[str | None]:
    """Ensure all parts are extracted, concurrently.

    Returns each part's expected sha256 digest (or ``None``), in order.
    """
    return list(
        await asyncio.gather(*(ensure_extracted(client, part) for part in parts))
    )


async def _stream_repo_import(
    client: httpx.AsyncClient,
    result: RepoDatasetResponse,
    *,
    on_status: Callable[[str, RepoImportStatus], None] | None = None,
    on_progress: Callable[[RepoImportEvent], None] | None = None,
) -> None:
    """Stream SSE events for a repository import until all jobs complete.

    ``on_status`` fires once per status transition per job.
    ``on_progress`` fires on every event, including the ~2s download
    progress ticks, and receives the full event (with ``bytes_downloaded``,
    ``total_bytes``, ``speed_bps`` populated during DOWNLOADING).
    """
    url = api_endpoint(f"/repositories/datasets/{quote(result.dataset_id)}/stream")

    # Seed from the initial POST response so the loop's completion check
    # covers every known job, even if the SSE stream never emits an event
    # for some of them (e.g. silent connection drop mid-stream).
    job_states: dict[str, RepoImportStatus] = {
        j.job_id: j.status for j in result.jobs if j.job_id is not None
    }
    expected_job_ids = set(job_states)
    done_received = False
    log.info(
        "Streaming repo import for dataset %s (%d job(s) expected)",
        result.dataset_id,
        len(expected_job_ids),
    )

    async for event_type, event in _iter_sse_events(
        client, "GET", url, RepoImportEvent
    ):
        if event_type == "done" or event is None:
            done_received = True
            break

        # The server's SSE endpoint broadcasts events for every job in the
        # dataset, not just the files this request asked for.  Ignore any
        # event whose job isn't in our expected set — another user's
        # failing download or a prior run's completed files must not
        # leak into this CLI invocation.
        if expected_job_ids and event.job_id not in expected_job_ids:
            continue

        file_name = event.file_name or "unknown"

        # Always let progress observers see every event, including DOWNLOADING ticks.
        if on_progress is not None:
            on_progress(event)

        # If a job fails, we currently have no way to recover.
        # TODO: Consider retrying failed jobs
        if event.status == RepoImportStatus.FAILED:
            raise DownloadError(
                f"Repository import failed for {file_name}: "
                f"{event.error_message or 'unknown error'}"
            )

        # Only fire on_status + the summary log when a job actually changes
        # status — otherwise downloading ticks would spam both.
        previous = job_states.get(event.job_id)
        is_transition = previous != event.status
        job_states[event.job_id] = event.status

        if is_transition and on_status is not None:
            on_status(file_name, event.status)

        if event.status == RepoImportStatus.DOWNLOADING and event.bytes_downloaded:
            if event.total_bytes:
                log.debug(
                    "Repo import %s: %.1f%% (%d/%d bytes) %.2f MiB/s",
                    file_name,
                    100.0 * event.bytes_downloaded / event.total_bytes,
                    event.bytes_downloaded,
                    event.total_bytes,
                    (event.speed_bps or 0.0) / (1 << 20),
                )
            else:
                log.debug(
                    "Repo import %s: %d bytes %.2f MiB/s",
                    file_name,
                    event.bytes_downloaded,
                    (event.speed_bps or 0.0) / (1 << 20),
                )
        elif is_transition and event.status == RepoImportStatus.COMPLETE:
            complete = sum(
                1 for s in job_states.values() if s == RepoImportStatus.COMPLETE
            )
            log.info(
                "Repository import: %d/%d files ready",
                complete,
                len(job_states),
            )

        # Once all jobs are complete, we can stop streaming.
        if all(s == RepoImportStatus.COMPLETE for s in job_states.values()):
            break

    # Guard against a silent stream close (connection drop, server restart,
    # proxy buffer, etc.).  Without this, a half-finished import would
    # surface as "Done! 0 file(s)" in the CLI.  An explicit ``done`` event
    # from the server is authoritative — trust it even if our local state
    # is behind.
    if not done_received:
        # Treat "expected but missing from the stream" and "observed but
        # never reached a terminal state" both as unfinished — the second
        # case protects us even if the initial job list was empty or the
        # POST response schema doesn't carry job ids.
        unfinished_ids = {
            jid
            for jid in expected_job_ids
            if job_states.get(jid) != RepoImportStatus.COMPLETE
        }
        unfinished_ids.update(
            jid
            for jid, status in job_states.items()
            if status not in (RepoImportStatus.COMPLETE, RepoImportStatus.FAILED)
        )
        if unfinished_ids:
            raise DownloadError(
                "Repository import stream closed before all jobs completed "
                f"({len(unfinished_ids)} still pending). "
                f"Inspect {API_V1}/repositories/imports to see the latest status."
            )


async def trigger_repo_import(
    source: RepoSource | str,
    accession: str,
    *,
    filenames: list[str] | None = None,
    client: httpx.AsyncClient,
    on_status: Callable[[str, RepoImportStatus], None] | None = None,
    on_progress: Callable[[RepoImportEvent], None] | None = None,
) -> RepoDatasetResponse:
    """Trigger a repository import and wait until all jobs complete.

    Posts to ``/api/v1/repositories/{source}/projects/{accession}/dataset`` and
    streams SSE events until all import jobs reach a terminal state.

    ``on_status`` fires once per status transition per job.
    ``on_progress`` receives every event, including ~2s download progress
    ticks carrying ``bytes_downloaded`` / ``total_bytes`` / ``speed_bps``.

    Returns the final `RepoDatasetResponse`.
    """
    source = RepoSource(source)
    url = api_endpoint(
        f"/repositories/{source.value}/projects/{quote(accession)}/dataset"
    )
    log.info("Triggering %s import for %s", source.value, accession)

    # Construct a request for a repository dataset import
    body = RepoDatasetRequest(filenames=filenames)
    if filenames:
        log.info("Requesting specific files: %s", filenames)

    # Trigger the import by POSTing to the server.
    resp = await client.post(url, json=body.model_dump(exclude_none=True))
    if resp.status_code == 404:
        raise DatasetNotFoundError(f"{source.value} project not found: {accession}")
    if resp.status_code >= 400:
        raise DownloadError(
            f"Failed to trigger {source.value} import for {accession}: "
            f"HTTP {resp.status_code}"
        )

    # Parse the initial response,
    # which includes the status of all import jobs at the time of creation.
    result = RepoDatasetResponse.model_validate(resp.json())

    # Check if already done
    if all(j.status == RepoImportStatus.COMPLETE for j in result.jobs):
        log.info(
            "%s import complete for %s (dataset %s)",
            source.value,
            accession,
            result.dataset_id,
        )
        return result

    # If any jobs have already failed, we can stop early without streaming
    failed = [j for j in result.jobs if j.status == RepoImportStatus.FAILED]
    if failed:
        details = ", ".join(
            f"{j.file_name or j.job_id or 'unknown'}: "
            f"{j.error_message or 'unknown error'}"
            for j in failed
        )
        raise DownloadError(f"{source.value} import failed — {details}")

    # Stream SSE events until all jobs are complete.
    await _stream_repo_import(
        client, result, on_status=on_status, on_progress=on_progress
    )

    log.info(
        "%s import complete for %s (dataset %s)",
        source.value,
        accession,
        result.dataset_id,
    )
    return result
