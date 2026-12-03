"""Tests for msdatasets.client (async HTTP client + SSE streams)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from msdatasets.client import (
    _iter_sse_events,
    _stream_repo_import,
    ensure_all_extracted,
    ensure_extracted,
    fetch_manifest,
    stream_task,
    trigger_repo_import,
)
from msdatasets.exceptions import DatasetNotFoundError, DownloadError, ExtractionError
from msdatasets.models import (
    RepoImportEvent,
    RepoImportStatus,
    RepoSource,
    TaskEvent,
)


class TestIterSseEvents:
    """Tests for the generic SSE iterator."""

    @pytest.mark.asyncio
    async def test_non_200_raises(self, fake_sse_stream):
        patcher = fake_sse_stream([], status_code=500)
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            with pytest.raises(DownloadError, match="HTTP 500"):
                async for _ in _iter_sse_events(
                    client, "GET", "https://x/y", TaskEvent
                ):
                    pass

    @pytest.mark.asyncio
    async def test_done_sentinel_yields_none(self, fake_sse_stream):
        patcher = fake_sse_stream([("done", "")])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            collected = [
                item
                async for item in _iter_sse_events(
                    client, "GET", "https://x/y", TaskEvent
                )
            ]
        assert collected == [("done", None)]

    @pytest.mark.asyncio
    async def test_normal_event_is_validated(self, fake_sse_stream):
        patcher = fake_sse_stream([("update", '{"state":"running"}')])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            collected = [
                item
                async for item in _iter_sse_events(
                    client, "GET", "https://x/y", TaskEvent
                )
            ]
        assert len(collected) == 1
        event_type, event = collected[0]
        assert event_type == "update"
        assert isinstance(event, TaskEvent)
        assert event.state == "running"

    @pytest.mark.asyncio
    async def test_malformed_payload_raises(self, fake_sse_stream):
        patcher = fake_sse_stream([("update", '{"state":')])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            with pytest.raises(ValidationError):
                async for _ in _iter_sse_events(
                    client, "GET", "https://x/y", TaskEvent
                ):
                    pass


class TestStreamTask:
    """Tests for stream_task."""

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_complete_returns(self, _api, fake_sse_stream):
        patcher = fake_sse_stream([("update", '{"state":"complete"}')])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await stream_task(client, "task-1")

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_failed_raises_extraction_error(self, _api, fake_sse_stream):
        patcher = fake_sse_stream([("update", '{"state":"failed","error":"boom"}')])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            with pytest.raises(ExtractionError, match="boom"):
                await stream_task(client, "task-1")

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_failed_without_error_message(self, _api, fake_sse_stream):
        patcher = fake_sse_stream([("update", '{"state":"failed"}')])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            with pytest.raises(ExtractionError, match="unknown error"):
                await stream_task(client, "task-1")

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_done_sentinel_returns(self, _api, fake_sse_stream):
        patcher = fake_sse_stream([("done", "")])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await stream_task(client, "task-1")

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_intermediate_state_continues(self, _api, fake_sse_stream):
        patcher = fake_sse_stream(
            [
                ("update", '{"state":"queued"}'),
                ("update", '{"state":"running"}'),
                ("update", '{"state":"complete"}'),
            ]
        )
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await stream_task(client, "task-1")


class TestEnsureAllExtracted:
    """Tests for ensure_all_extracted (concurrency wrapper)."""

    @pytest.mark.asyncio
    @patch("msdatasets.client.ensure_extracted", new_callable=AsyncMock)
    async def test_calls_each_part(self, mock_ensure, make_part):
        parts = [make_part(item_id=f"p{i}") for i in range(3)]
        client = AsyncMock()
        await ensure_all_extracted(client, parts)
        assert mock_ensure.call_count == 3

    @pytest.mark.asyncio
    @patch("msdatasets.client.ensure_extracted", new_callable=AsyncMock)
    async def test_failure_propagates(self, mock_ensure, make_part):
        mock_ensure.side_effect = [None, DownloadError("boom"), None]
        parts = [make_part(item_id=f"p{i}") for i in range(3)]
        client = AsyncMock()
        with pytest.raises(DownloadError, match="boom"):
            await ensure_all_extracted(client, parts)


class TestStreamRepoImport:
    """Tests for _stream_repo_import."""

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_failed_status_raises(
        self, _api, fake_sse_stream, make_repo_response
    ):
        result = make_repo_response()
        payload = (
            '{"status":"failed","job_id":"job-0","file_name":"a.raw",'
            '"error_message":"disk full"}'
        )
        patcher = fake_sse_stream([("status", payload)])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            with pytest.raises(DownloadError, match="disk full"):
                await _stream_repo_import(client, result)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_on_status_callback_invoked(
        self, _api, fake_sse_stream, make_repo_response
    ):
        result = make_repo_response()
        patcher = fake_sse_stream(
            [
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw"}',
                ),
                (
                    "status",
                    '{"status":"complete","job_id":"job-0","file_name":"a.raw"}',
                ),
            ]
        )
        callback = MagicMock()
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await _stream_repo_import(client, result, on_status=callback)
        assert callback.call_count == 2
        assert callback.call_args_list[0].args == (
            "a.raw",
            RepoImportStatus.DOWNLOADING,
        )
        assert callback.call_args_list[1].args == (
            "a.raw",
            RepoImportStatus.COMPLETE,
        )

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_exits_when_all_jobs_complete(
        self, _api, fake_sse_stream, make_repo_response
    ):
        result = make_repo_response(
            job_statuses=[RepoImportStatus.PENDING, RepoImportStatus.PENDING],
            job_file_names=["a", "b"],
        )
        patcher = fake_sse_stream(
            [
                ("status", '{"status":"complete","job_id":"job-0","file_name":"a"}'),
                ("status", '{"status":"complete","job_id":"job-1","file_name":"b"}'),
                # Extra event that should never be consumed because loop exits.
                ("status", '{"status":"pending","job_id":"job-2","file_name":"c"}'),
            ]
        )
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await _stream_repo_import(client, result)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_done_sentinel_returns(
        self, _api, fake_sse_stream, make_repo_response
    ):
        result = make_repo_response()
        patcher = fake_sse_stream([("done", "")])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await _stream_repo_import(client, result)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_missing_file_name_uses_unknown(
        self, _api, fake_sse_stream, make_repo_response
    ):
        result = make_repo_response()
        payload = '{"status":"failed","job_id":"job-0","error_message":"oops"}'
        patcher = fake_sse_stream([("status", payload)])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            with pytest.raises(DownloadError, match="unknown"):
                await _stream_repo_import(client, result)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_on_progress_receives_download_ticks(
        self, _api, fake_sse_stream, make_repo_response
    ):
        """on_progress fires on every event, including repeated DOWNLOADING ticks."""
        result = make_repo_response()
        patcher = fake_sse_stream(
            [
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw"}',
                ),
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw",'
                    '"bytes_downloaded":1000,"total_bytes":4000,"speed_bps":500.0}',
                ),
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw",'
                    '"bytes_downloaded":3000,"total_bytes":4000,"speed_bps":750.0}',
                ),
                (
                    "status",
                    '{"status":"complete","job_id":"job-0","file_name":"a.raw"}',
                ),
            ]
        )
        progress_events: list[RepoImportEvent] = []
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await _stream_repo_import(
                client, result, on_progress=progress_events.append
            )
        # Every event — including progress ticks and terminal — is delivered.
        assert len(progress_events) == 4
        assert progress_events[1].bytes_downloaded == 1000
        assert progress_events[1].total_bytes == 4000
        assert progress_events[1].speed_bps == 500.0
        assert progress_events[2].bytes_downloaded == 3000

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_on_status_fires_only_on_transitions(
        self, _api, fake_sse_stream, make_repo_response
    ):
        """Repeated DOWNLOADING events must not re-fire on_status."""
        result = make_repo_response()
        patcher = fake_sse_stream(
            [
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw"}',
                ),
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw",'
                    '"bytes_downloaded":100,"total_bytes":200,"speed_bps":50.0}',
                ),
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw",'
                    '"bytes_downloaded":200,"total_bytes":200,"speed_bps":75.0}',
                ),
                (
                    "status",
                    '{"status":"converting","job_id":"job-0","file_name":"a.raw"}',
                ),
                (
                    "status",
                    '{"status":"complete","job_id":"job-0","file_name":"a.raw"}',
                ),
            ]
        )
        callback = MagicMock()
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            await _stream_repo_import(client, result, on_status=callback)
        # Transitions: PENDING→DOWNLOADING, DOWNLOADING→CONVERTING, CONVERTING→COMPLETE.
        # The two DOWNLOADING ticks after the initial one must not re-fire.
        assert callback.call_count == 3
        statuses = [c.args[1] for c in callback.call_args_list]
        assert statuses == [
            RepoImportStatus.DOWNLOADING,
            RepoImportStatus.CONVERTING,
            RepoImportStatus.COMPLETE,
        ]

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_silent_stream_close_raises(
        self, _api, fake_sse_stream, make_repo_response
    ):
        """Stream ends without ``done`` and an expected job never completed."""
        result = make_repo_response()  # one PENDING job
        # Only DOWNLOADING ticks, no COMPLETE — simulates connection drop.
        patcher = fake_sse_stream(
            [
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw",'
                    '"bytes_downloaded":100,"total_bytes":200}',
                ),
            ]
        )
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            with pytest.raises(DownloadError, match="stream closed"):
                await _stream_repo_import(client, result)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_ignores_events_for_unrelated_jobs(
        self, _api, fake_sse_stream, make_repo_response
    ):
        """Events for jobs the user didn't request must be dropped — e.g. a
        stale FAILED record for another file in the same dataset must not
        abort the current import."""
        result = make_repo_response()  # expected: job-0
        patcher = fake_sse_stream(
            [
                # Stray FAILED for a different job in the same dataset.
                (
                    "status",
                    '{"status":"failed","job_id":"unrelated",'
                    '"file_name":"other.raw","error_message":"stale"}',
                ),
                # Our job's actual lifecycle.
                (
                    "status",
                    '{"status":"downloading","job_id":"job-0","file_name":"a.raw"}',
                ),
                (
                    "status",
                    '{"status":"complete","job_id":"job-0","file_name":"a.raw"}',
                ),
            ]
        )
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            # Must NOT raise from the stale FAILED event.
            await _stream_repo_import(client, result)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_done_event_suppresses_guard(
        self, _api, fake_sse_stream, make_repo_response
    ):
        """Explicit ``done`` is authoritative even if local state is behind."""
        result = make_repo_response()  # one PENDING job
        patcher = fake_sse_stream([("done", "")])
        client = AsyncMock()
        with patch("msdatasets.client.aconnect_sse", patcher):
            # No DownloadError raised even though job-0 never saw COMPLETE.
            await _stream_repo_import(client, result)


class TestRepoImportEventModel:
    """RepoImportEvent parses with and without progress fields."""

    def test_parses_without_progress_fields(self):
        """Payload from an older server (no progress fields) must still parse."""
        event = RepoImportEvent.model_validate_json(
            '{"status":"downloading","job_id":"j","file_name":"a.raw"}'
        )
        assert event.bytes_downloaded is None
        assert event.total_bytes is None
        assert event.speed_bps is None

    def test_parses_with_progress_fields(self):
        """New-server payload with progress fields populates them."""
        event = RepoImportEvent.model_validate_json(
            '{"status":"downloading","job_id":"j","file_name":"a.raw",'
            '"bytes_downloaded":1024,"total_bytes":4096,"speed_bps":512.5}'
        )
        assert event.bytes_downloaded == 1024
        assert event.total_bytes == 4096
        assert event.speed_bps == 512.5

    def test_total_bytes_none_for_chunked(self):
        """Chunked transfer: bytes + speed present, total_bytes absent."""
        event = RepoImportEvent.model_validate_json(
            '{"status":"downloading","job_id":"j","file_name":"a.raw",'
            '"bytes_downloaded":2048,"speed_bps":1024.0}'
        )
        assert event.bytes_downloaded == 2048
        assert event.total_bytes is None
        assert event.speed_bps == 1024.0


class TestTriggerRepoImport:
    """Tests for trigger_repo_import."""

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_404_raises_not_found(self, _api):
        mock_response = MagicMock()
        mock_response.status_code = 404
        client = AsyncMock()
        client.post.return_value = mock_response
        with pytest.raises(DatasetNotFoundError, match="PXD000001"):
            await trigger_repo_import("pride", "PXD000001", client=client)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_500_raises_download_error(self, _api):
        mock_response = MagicMock()
        mock_response.status_code = 500
        client = AsyncMock()
        client.post.return_value = mock_response
        with pytest.raises(DownloadError, match="500"):
            await trigger_repo_import("pride", "PXD000001", client=client)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_all_complete_short_circuits(self, _api, make_repo_response):
        response_body = make_repo_response(
            job_statuses=[RepoImportStatus.COMPLETE, RepoImportStatus.COMPLETE]
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = response_body.model_dump()
        client = AsyncMock()
        client.post.return_value = mock_response

        with patch(
            "msdatasets.client._stream_repo_import", new_callable=AsyncMock
        ) as mock_stream:
            result = await trigger_repo_import("pride", "PXD000001", client=client)

        assert result.dataset_id == response_body.dataset_id
        mock_stream.assert_not_called()

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_pre_failed_jobs_raise_with_details(self, _api, make_repo_response):
        response_body = make_repo_response(
            job_statuses=[RepoImportStatus.COMPLETE, RepoImportStatus.FAILED],
            job_file_names=["a.raw", "b.raw"],
            error_messages=[None, "network"],
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = response_body.model_dump()
        client = AsyncMock()
        client.post.return_value = mock_response

        with pytest.raises(DownloadError, match="b.raw: network"):
            await trigger_repo_import("pride", "PXD000001", client=client)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_streams_when_jobs_pending(self, _api, make_repo_response):
        response_body = make_repo_response(
            job_statuses=[RepoImportStatus.PENDING, RepoImportStatus.DOWNLOADING]
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = response_body.model_dump()
        client = AsyncMock()
        client.post.return_value = mock_response

        with patch(
            "msdatasets.client._stream_repo_import", new_callable=AsyncMock
        ) as mock_stream:
            result = await trigger_repo_import("pride", "PXD000001", client=client)

        assert result.dataset_id == response_body.dataset_id
        mock_stream.assert_called_once()
        # on_status + on_progress kwargs forwarded
        assert "on_status" in mock_stream.call_args.kwargs
        assert "on_progress" in mock_stream.call_args.kwargs

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_source_enum_coercion(self, _api, make_repo_response):
        response_body = make_repo_response(
            source=RepoSource.MASSIVE,
            accession="MSV000078787",
            job_statuses=[RepoImportStatus.COMPLETE],
        )
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = response_body.model_dump()
        client = AsyncMock()
        client.post.return_value = mock_response

        result = await trigger_repo_import(
            RepoSource.MASSIVE, "MSV000078787", client=client
        )
        assert result.source == RepoSource.MASSIVE
        # URL should use the enum value
        called_url = client.post.call_args.args[0]
        assert "/repositories/massive/projects/MSV000078787/dataset" in called_url

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_filenames_forwarded_in_body(self, _api, make_repo_response):
        response_body = make_repo_response(job_statuses=[RepoImportStatus.COMPLETE])
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = response_body.model_dump()
        client = AsyncMock()
        client.post.return_value = mock_response

        await trigger_repo_import(
            "pride",
            "PXD000001",
            filenames=["a.raw", "b.mzML"],
            client=client,
        )
        body = client.post.call_args.kwargs["json"]
        assert body == {"filenames": ["a.raw", "b.mzML"]}

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value="https://api.example.com")
    async def test_no_filenames_excluded_from_body(self, _api, make_repo_response):
        response_body = make_repo_response(job_statuses=[RepoImportStatus.COMPLETE])
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = response_body.model_dump()
        client = AsyncMock()
        client.post.return_value = mock_response

        await trigger_repo_import("pride", "PXD000001", client=client)
        body = client.post.call_args.kwargs["json"]
        assert body == {}


API = "https://api.example.com"


def _json_response(status_code: int, body: object = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    return resp


class TestFetchManifestRoutes:
    """fetch_manifest addresses datasets as /api/v1/datasets/{namespace}/{slug}."""

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_url_and_default_params(self, _api, make_manifest):
        client = AsyncMock()
        client.get.return_value = _json_response(
            200, make_manifest().model_dump(mode="json")
        )

        manifest = await fetch_manifest("test-lab/test-dataset", client=client)

        client.get.assert_called_once_with(
            f"{API}/api/v1/datasets/test-lab/test-dataset/manifest", params=None
        )
        assert manifest.full_name == "test-lab/test-dataset"
        assert manifest.revision == "abc123def456"

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_forwards_filters(self, _api, make_manifest):
        client = AsyncMock()
        client.get.return_value = _json_response(
            200, make_manifest().model_dump(mode="json")
        )

        await fetch_manifest(
            "lab/ds",
            revision="v1.0",
            split=["train", "test"],
            config="default",
            filenames=["a.mszx"],
            member=["yeast", "nine_species:human"],
            client=client,
        )

        assert client.get.call_args.kwargs["params"] == {
            "revision": "v1.0",
            "split": ["train", "test"],
            "config": "default",
            "filenames": ["a.mszx"],
            "member": ["yeast", "nine_species:human"],
        }

    @pytest.mark.asyncio
    async def test_invalid_name_fails_before_request(self):
        client = AsyncMock()
        with pytest.raises(ValueError, match="namespace/slug"):
            await fetch_manifest("550e8400-e29b-41d4", client=client)
        client.get.assert_not_called()

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_unknown_revision_is_reported(self, _api):
        client = AsyncMock()
        client.get.return_value = _json_response(
            404, {"detail": "Revision 'v9' not found"}
        )
        with pytest.raises(
            DatasetNotFoundError, match=r"Revision not found: lab/ds@v9"
        ):
            await fetch_manifest("lab/ds", revision="v9", client=client)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_unknown_dataset_with_revision(self, _api):
        client = AsyncMock()
        client.get.return_value = _json_response(404, {"detail": "Dataset not found"})
        with pytest.raises(DatasetNotFoundError, match=r"Dataset not found: lab/ds$"):
            await fetch_manifest("lab/ds", revision="v9", client=client)

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_404_without_json_body(self, _api):
        resp = _json_response(404)
        resp.json.side_effect = ValueError("no json")
        client = AsyncMock()
        client.get.return_value = resp
        with pytest.raises(DatasetNotFoundError, match="Dataset not found"):
            await fetch_manifest("lab/ds", revision="v9", client=client)


class TestVersionedRoutes:
    """Every route the client builds itself carries the /api/v1 prefix."""

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_stream_task_url_and_digest(self, _api):
        captured: list[str] = []
        digest = "ab" + "c" * 62

        async def fake_iter(_client, _method, url, _model):
            captured.append(url)
            yield (
                "task_update",
                TaskEvent(state="complete", cached_path=f"blobs/sha256/ab/{'c' * 62}"),
            )

        with patch("msdatasets.client._iter_sse_events", fake_iter):
            result = await stream_task(AsyncMock(), "task-1")

        assert captured == [f"{API}/api/v1/tasks/task-1/stream"]
        assert result == digest

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_stream_task_done_without_complete_returns_none(
        self, _api, fake_sse_stream
    ):
        with patch("msdatasets.client.aconnect_sse", fake_sse_stream([("done", "")])):
            assert await stream_task(AsyncMock(), "task-1") is None

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_repo_import_url(self, _api, make_repo_response):
        client = AsyncMock()
        client.post.return_value = _json_response(
            200,
            make_repo_response(job_statuses=[RepoImportStatus.COMPLETE]).model_dump(),
        )
        await trigger_repo_import("pride", "PXD000001", client=client)
        assert client.post.call_args.args[0] == (
            f"{API}/api/v1/repositories/pride/projects/PXD000001/dataset"
        )

    @pytest.mark.asyncio
    @patch("msdatasets.config.get_api_url", return_value=API)
    async def test_repo_stream_url(self, _api, make_repo_response):
        captured: list[str] = []

        async def fake_iter(_client, _method, url, _model):
            captured.append(url)
            yield "done", None

        with patch("msdatasets.client._iter_sse_events", fake_iter):
            await _stream_repo_import(
                AsyncMock(), make_repo_response(dataset_id="ds-1")
            )

        assert captured == [f"{API}/api/v1/repositories/datasets/ds-1/stream"]


class TestEnsureExtractedDigest:
    """ensure_extracted returns the digest a download should be checked against."""

    @pytest.mark.asyncio
    @patch("msdatasets.client.get_api_url", return_value=API)
    async def test_204_returns_manifest_digest(self, _api, make_part):
        client = AsyncMock()
        client.get.return_value = _json_response(204)
        part = make_part(
            sha256="d" * 64,
            extract_url="/api/v1/datasets/lab/ds/parts/aaa",
        )
        assert await ensure_extracted(client, part) == "d" * 64
        # Server-provided paths already carry /api/v1: no double prefix.
        client.get.assert_called_once_with(f"{API}/api/v1/datasets/lab/ds/parts/aaa")

    @pytest.mark.asyncio
    @patch("msdatasets.client.get_api_url", return_value=API)
    async def test_member_extract_url_followed_as_given(self, _api, make_part):
        # A member picked from a whole archive: the server adds ?kind=extract.
        client = AsyncMock()
        client.get.return_value = _json_response(204)
        url = "/api/v1/datasets/lab/ds/parts/aaa?kind=extract"
        part = make_part(member="yeast.msz", sha256="d" * 64, extract_url=url)
        assert await ensure_extracted(client, part) == "d" * 64
        client.get.assert_called_once_with(f"{API}{url}")

    @pytest.mark.asyncio
    async def test_whole_archive_is_not_extracted(self, make_part):
        client = AsyncMock()
        part = make_part(kind="file", sha256="f" * 64)
        assert await ensure_extracted(client, part) == "f" * 64
        client.get.assert_not_called()

    @pytest.mark.asyncio
    @patch("msdatasets.client.stream_task", new_callable=AsyncMock)
    @patch("msdatasets.client.get_api_url", return_value=API)
    async def test_202_returns_task_digest(self, _api, mock_stream, make_part):
        mock_stream.return_value = "e" * 64
        client = AsyncMock()
        client.get.return_value = _json_response(
            202, {"task_id": "t1", "status_url": "/api/v1/tasks/t1"}
        )
        assert await ensure_extracted(client, make_part()) == "e" * 64

    @pytest.mark.asyncio
    @patch("msdatasets.client.ensure_extracted", new_callable=AsyncMock)
    async def test_all_extracted_returns_digests_in_order(self, mock_ensure, make_part):
        mock_ensure.side_effect = ["a" * 64, None, "b" * 64]
        parts = [make_part(item_id=f"p{i}") for i in range(3)]
        assert await ensure_all_extracted(AsyncMock(), parts) == [
            "a" * 64,
            None,
            "b" * 64,
        ]
