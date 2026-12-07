"""upload_dataset against a mocked server (httpx.MockTransport)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from msdatasets import upload as upload_module
from msdatasets.cli import main
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    TagError,
    UploadError,
)
from msdatasets.upload import UploadFile, async_upload_dataset, upload_dataset

KEY = "msd_secretsecretsecret"
BASE = "/api/v1/datasets/lab/ds"
UPLOAD_ID = "11111111-2222-3333-4444-555555555555"
SESSION = f"{BASE}/uploads/{UPLOAD_ID}"
TRANSFER = f"{SESSION}/transfer"
REV = "0123456789ab"


def make_mszx(path: Path, payload: bytes = b"x") -> Path:
    """A tiny tar that mstransfer's client recognises as an .mszx."""
    with tarfile.open(path, "w") as tar:
        for name, data in (("manifest.json", b'{"version":"1.0"}'), ("p", payload)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


class FakeServer:
    """Just enough of the server's upload-session API."""

    def __init__(self) -> None:
        self.declared: list[dict[str, Any]] = []
        self.message: str | None = None
        self.received: dict[str, bytes] = {}
        self.aborted = False
        self.commits = 0
        self.requests: list[httpx.Request] = []
        self.exists = True
        self.namespaces = {"lab"}
        self.created: dict[str, Any] | None = None
        self.refs: dict[str, str] = {"main": "aaaaaaaaaaaa"}
        # Overrides: path suffix -> response factory.
        self.overrides: dict[str, Callable[[httpx.Request], httpx.Response]] = {}

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        for suffix, respond in self.overrides.items():
            if path.endswith(suffix):
                return respond(request)
        # Reads are public; writes need the key.
        authorized = request.headers.get("Authorization") == f"Bearer {KEY}"
        if request.method != "GET" and not authorized:
            return httpx.Response(401, json={"detail": "Invalid or missing API key"})

        if request.method == "GET" and path == BASE:
            if not self.exists:
                return httpx.Response(404, json={"detail": "Dataset not found"})
            return httpx.Response(200, json={"namespace": "lab", "slug": "ds"})
        if request.method == "POST" and path == "/api/v1/datasets/":
            body = json.loads(request.content)
            if body["namespace"] not in self.namespaces:
                return httpx.Response(
                    404, json={"detail": f"Namespace {body['namespace']!r} not found"}
                )
            if self.exists:
                return httpx.Response(409, json={"detail": "Dataset lab/ds exists"})
            self.created, self.exists = body, True
            return httpx.Response(200, json={"namespace": "lab", "slug": "ds"})
        if not self.exists and path.startswith(BASE):
            return httpx.Response(404, json={"detail": "Dataset not found"})
        if request.method == "GET" and path == f"{BASE}/refs":
            refs = sorted(self.refs.items())
            return httpx.Response(
                200, json=[{"name": n, "revision": r} for n, r in refs]
            )
        if request.method == "PUT" and path.startswith(f"{BASE}/refs/"):
            tag = path.rsplit("/", 1)[1]
            rev = json.loads(request.content)["revision"]
            if tag in self.refs and self.refs[tag] != rev:
                return httpx.Response(
                    409, json={"detail": f"{tag} already tags revision {rev}"}
                )
            self.refs[tag] = rev
            return httpx.Response(200, json={"name": tag, "revision": rev})
        if request.method == "POST" and path == f"{BASE}/uploads":
            body = json.loads(request.content)
            self.declared, self.message = body["files"], body["message"]
            return httpx.Response(
                201,
                json={
                    "upload_id": UPLOAD_ID,
                    "transfer_url": TRANSFER,
                    "expires_at": "2026-12-03T00:00:00",
                },
            )
        if request.method == "POST" and path == f"{TRANSFER}/v1/upload":
            name = request.headers["X-Original-Filename"]
            self.received[name] = request.read()
            return httpx.Response(
                200,
                json={
                    "transfer_id": request.headers["X-Transfer-ID"],
                    "filename": name,
                    "stored_as": name,
                    "state": "done",
                    "bytes_received": len(self.received[name]),
                },
            )
        if request.method == "POST" and path == f"{SESSION}/commit":
            self.commits += 1
            for f in self.declared:
                data = self.received.get(f["path"])
                if data is None:
                    return httpx.Response(
                        409, json={"detail": f"Not uploaded: {f['path']}"}
                    )
                if hashlib.sha256(data).hexdigest() != f["sha256"]:
                    return httpx.Response(
                        422, json={"detail": f"{f['path']}: SHA-256 is wrong"}
                    )
            self.refs["main"] = REV
            return httpx.Response(200, json={"revision": REV})
        if request.method == "DELETE" and path == SESSION:
            self.aborted = True
            return httpx.Response(204)
        if request.method == "GET" and path == f"{BASE}/revisions/{REV}":
            return httpx.Response(
                200,
                json={
                    "rev": REV,
                    "parent": "aaaaaaaaaaaa",
                    "message": self.message,
                    "created_by": "ci",
                    "created_at": "2026-12-02T12:00:00",
                    "refs": sorted(n for n, r in self.refs.items() if r == REV),
                    "items": [],
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_API_URL", "http://test")
    monkeypatch.delenv("MS_API_KEY", raising=False)


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def files(tmp_path: Path) -> list[Path]:
    return [
        make_mszx(tmp_path / "a.mszx", b"aaa"),
        make_mszx(tmp_path / "b.mszx", b"bbb"),
    ]


def run(server: FakeServer, *args: Any, **kwargs: Any) -> Any:
    async def go() -> Any:
        transport = httpx.MockTransport(server.handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await async_upload_dataset(*args, client=client, **kwargs)

    return asyncio.run(go())


def test_uploads_and_commits(server: FakeServer, files: list[Path]) -> None:
    revision = run(
        server,
        "lab/ds",
        [files[0], (files[1], "test", "cfg")],
        message="add runs",
        api_key=KEY,
    )
    assert revision.rev == REV
    assert revision.message == "add runs"
    assert revision.refs == ["main"]

    a, b = server.declared
    assert a == {
        "path": "a.mszx",
        "split": "train",
        "sha256": hashlib.sha256(files[0].read_bytes()).hexdigest(),
        "size": files[0].stat().st_size,
    }
    assert (b["split"], b["config"]) == ("test", "cfg")
    assert server.received == {f.name: f.read_bytes() for f in files}
    assert server.commits == 1
    assert not server.aborted


def test_key_from_environment(
    server: FakeServer, files: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    assert run(server, "lab/ds", files).rev == REV


def test_split_and_config_for_plain_paths(
    server: FakeServer, files: list[Path]
) -> None:
    run(server, "lab/ds", files, split="valid", config="c", api_key=KEY)
    assert {(f["split"], f.get("config")) for f in server.declared} == {("valid", "c")}


def test_no_key_raises_before_any_request(
    server: FakeServer, files: list[Path]
) -> None:
    with pytest.raises(AuthenticationError, match="No API key"):
        run(server, "lab/ds", files)
    assert server.requests == []


def test_rejected_key_raises_before_file_data_is_sent(
    server: FakeServer, files: list[Path]
) -> None:
    with pytest.raises(AuthenticationError, match="rejected") as info:
        run(server, "lab/ds", files, api_key="msd_wrongwrongwrong")
    assert "msd_wrong" not in str(info.value)
    assert server.received == {}
    assert [r.url.path for r in server.requests] == [BASE, f"{BASE}/uploads"]


def test_key_rejected_during_transfer_aborts(
    server: FakeServer, files: list[Path]
) -> None:
    server.overrides["/v1/upload"] = lambda r: httpx.Response(
        401, json={"detail": "Invalid or missing API key"}
    )
    with pytest.raises(AuthenticationError, match="a.mszx|b.mszx"):
        run(server, "lab/ds", files, api_key=KEY)
    assert server.aborted


def test_unknown_dataset_fails_before_hashing(
    server: FakeServer, files: list[Path]
) -> None:
    server.exists = False
    with patch.object(UploadFile, "hashed") as hashed:
        with pytest.raises(DatasetNotFoundError, match="lab/ds.*--create"):
            run(server, "lab/ds", files, api_key=KEY)
    hashed.assert_not_called()
    assert [r.url.path for r in server.requests] == [BASE]


def test_dataset_deleted_before_session_opens(
    server: FakeServer, files: list[Path]
) -> None:
    server.overrides["/uploads"] = lambda r: httpx.Response(
        404, json={"detail": "Dataset not found"}
    )
    with pytest.raises(DatasetNotFoundError, match="lab/ds"):
        run(server, "lab/ds", files, api_key=KEY)


def test_create_missing_dataset(server: FakeServer, files: list[Path]) -> None:
    server.exists = False
    revision = run(
        server,
        "lab/ds",
        files,
        api_key=KEY,
        create=True,
        dataset_name="DS",
        description="runs",
        card_md="# DS",
    )
    assert revision.rev == REV
    assert server.created == {
        "namespace": "lab",
        "slug": "ds",
        "name": "DS",
        "description": "runs",
        "card_md": "# DS",
        "items": [],
    }
    create = next(r for r in server.requests if r.method == "POST")
    assert create.headers["Authorization"] == f"Bearer {KEY}"
    assert set(server.received) == {"a.mszx", "b.mszx"}


def test_create_sends_only_given_fields(server: FakeServer, files: list[Path]) -> None:
    server.exists = False
    run(server, "lab/ds", files, api_key=KEY, create=True)
    assert server.created == {"namespace": "lab", "slug": "ds", "items": []}


def test_create_existing_dataset_does_not_post(
    server: FakeServer, files: list[Path]
) -> None:
    assert run(server, "lab/ds", files, api_key=KEY, create=True).rev == REV
    assert server.created is None
    assert "/api/v1/datasets/" not in [r.url.path for r in server.requests]


def test_create_conflict_is_success(server: FakeServer, files: list[Path]) -> None:
    """A dataset created by someone else between the check and the create."""
    server.exists = False

    def created_concurrently(request: httpx.Request) -> httpx.Response:
        server.exists = True
        return httpx.Response(409, json={"detail": "Dataset lab/ds exists"})

    server.overrides["/api/v1/datasets/"] = created_concurrently
    assert run(server, "lab/ds", files, api_key=KEY, create=True).rev == REV
    assert set(server.received) == {"a.mszx", "b.mszx"}


def test_create_in_unknown_namespace(server: FakeServer, files: list[Path]) -> None:
    server.exists = False
    server.namespaces = set()
    with patch.object(UploadFile, "hashed") as hashed:
        with pytest.raises(DatasetNotFoundError, match="server's operator"):
            run(server, "lab/ds", files, api_key=KEY, create=True)
    hashed.assert_not_called()
    assert server.received == {}


def test_create_with_rejected_key(server: FakeServer, files: list[Path]) -> None:
    server.exists = False
    with pytest.raises(AuthenticationError, match="create lab/ds"):
        run(server, "lab/ds", files, api_key="msd_wrongwrongwrong", create=True)
    assert server.received == {}


def test_create_refused(server: FakeServer, files: list[Path]) -> None:
    server.exists = False
    server.overrides["/api/v1/datasets/"] = lambda r: httpx.Response(
        422, json={"detail": [{"msg": "String should match pattern"}]}
    )
    with pytest.raises(UploadError, match="Could not create lab/ds"):
        run(server, "lab/ds", files, api_key=KEY, create=True)


def test_lookup_failure(server: FakeServer, files: list[Path]) -> None:
    server.overrides[BASE] = lambda r: httpx.Response(503, text="down")
    with pytest.raises(UploadError, match="Could not look up lab/ds: HTTP 503"):
        run(server, "lab/ds", files, api_key=KEY)


def test_file_changed_after_hashing_is_named_and_aborts(
    server: FakeServer, files: list[Path]
) -> None:
    real_hashed = UploadFile.hashed

    def hash_then_change(file: UploadFile, on_progress: Any = None) -> UploadFile:
        hashed = real_hashed(file, on_progress)
        if file.path.name == "b.mszx":
            make_mszx(file.path, b"changed")
        return hashed

    with patch.object(UploadFile, "hashed", hash_then_change):
        with pytest.raises(UploadError, match="b.mszx"):
            run(server, "lab/ds", files, api_key=KEY)
    assert server.aborted


def test_failed_transfer_aborts(server: FakeServer, files: list[Path]) -> None:
    server.overrides["/v1/upload"] = lambda r: httpx.Response(
        500, json={"detail": "disk full"}
    )
    with pytest.raises(UploadError, match="Failed to upload a.mszx, b.mszx"):
        run(server, "lab/ds", files, api_key=KEY)
    assert server.aborted
    assert server.commits == 0


def test_interrupted_upload_aborts(server: FakeServer, files: list[Path]) -> None:
    async def interrupted(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt

    with patch.object(upload_module, "async_send_batch", interrupted):
        with pytest.raises(KeyboardInterrupt):
            run(server, "lab/ds", files, api_key=KEY)
    assert server.aborted


def test_commit_is_retried_on_network_errors(
    server: FakeServer, files: list[Path]
) -> None:
    failures = [httpx.ConnectError("reset")]

    def flaky(request: httpx.Request) -> httpx.Response:
        if failures:
            raise failures.pop()
        del server.overrides["/commit"]
        return server.handler(request)

    server.overrides["/commit"] = flaky
    with patch.object(upload_module.asyncio, "sleep", _no_sleep):
        assert run(server, "lab/ds", files, api_key=KEY).rev == REV
    assert not server.aborted


def test_commit_gives_up_after_retries(server: FakeServer, files: list[Path]) -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    server.overrides["/commit"] = down
    with patch.object(upload_module.asyncio, "sleep", _no_sleep):
        with pytest.raises(UploadError, match="Commit failed"):
            run(server, "lab/ds", files, api_key=KEY)
    assert server.aborted


async def _no_sleep(_seconds: float) -> None:
    return None


def test_validation_error_detail_is_reported(
    server: FakeServer, files: list[Path]
) -> None:
    server.overrides["/uploads"] = lambda r: httpx.Response(
        422, json={"detail": [{"msg": "String should match pattern"}]}
    )
    with pytest.raises(UploadError, match="String should match pattern"):
        run(server, "lab/ds", files, api_key=KEY)


def test_error_without_json_detail(server: FakeServer, files: list[Path]) -> None:
    server.overrides["/uploads"] = lambda r: httpx.Response(507, text="full")
    with pytest.raises(UploadError, match="HTTP 507"):
        run(server, "lab/ds", files, api_key=KEY)


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([], "No files"),
        (["missing.mszx"], "Not a file"),
        (["notes.txt"], "Only .mszx"),
        (["a.mszx", "sub/a.mszx"], "Two files are named a.mszx"),
    ],
)
def test_invalid_files(
    server: FakeServer, tmp_path: Path, entries: list[str], message: str
) -> None:
    (tmp_path / "notes.txt").write_text("x")
    make_mszx(tmp_path / "a.mszx")
    (tmp_path / "sub").mkdir()
    make_mszx(tmp_path / "sub" / "a.mszx")
    with pytest.raises(ValueError, match=message):
        run(server, "lab/ds", [tmp_path / e for e in entries], api_key=KEY)


def test_sync_wrapper_with_progress(
    server: FakeServer, files: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """upload_dataset runs the async flow with rich progress bars."""
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(server.handler)
    monkeypatch.setattr(
        upload_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=transport, **kw),
    )
    revision = upload_dataset("lab/ds", files, api_key=KEY, show_progress=True)
    assert revision.rev == REV
    assert set(server.received) == {"a.mszx", "b.mszx"}


def test_cli_upload(
    server: FakeServer,
    files: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(server.handler)
    monkeypatch.setattr(
        upload_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=transport, **kw),
    )
    monkeypatch.setenv("MS_API_KEY", KEY)
    argv = ["upload", "lab/ds", *map(str, files), "-m", "msg", "--split", "test"]
    assert main([*argv, "--no-progress"]) == 0
    assert f"lab/ds@{REV}" in capsys.readouterr().err
    assert server.message == "msg"
    assert {f["split"] for f in server.declared} == {"test"}


def test_cli_upload_without_key(
    files: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["upload", "lab/ds", str(files[0])]) == 1
    assert "No API key" in capsys.readouterr().err


def test_cli_upload_create(
    server: FakeServer,
    files: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(server.handler)
    monkeypatch.setattr(
        upload_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=transport, **kw),
    )
    monkeypatch.setenv("MS_API_KEY", KEY)
    server.exists = False
    card = tmp_path / "README.md"
    card.write_text("# DS", encoding="utf-8")
    argv = ["upload", "lab/ds", *map(str, files), "--no-progress", "--create"]
    argv += ["--name", "DS", "--description", "runs", "--card", str(card)]
    assert main(argv) == 0
    assert f"lab/ds@{REV}" in capsys.readouterr().err
    assert server.created == {
        "namespace": "lab",
        "slug": "ds",
        "name": "DS",
        "description": "runs",
        "card_md": "# DS",
        "items": [],
    }


def test_cli_upload_missing_dataset_mentions_create(
    server: FakeServer,
    files: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(server.handler)
    monkeypatch.setattr(
        upload_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=transport, **kw),
    )
    monkeypatch.setenv("MS_API_KEY", KEY)
    server.exists = False
    assert main(["upload", "lab/ds", str(files[0]), "--no-progress"]) == 1
    assert "--create" in capsys.readouterr().err
    assert server.created is None


def test_cli_upload_missing_card(
    files: list[Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["upload", "lab/ds", str(files[0]), "--create"]
    assert main([*argv, "--card", str(tmp_path / "nope.md")]) == 1
    assert "nope.md" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.filterwarnings("error::RuntimeWarning")
async def test_upload_dataset_in_running_loop_points_to_async(tmp_path):
    with pytest.raises(RuntimeError, match="await async_upload_dataset"):
        upload_dataset("lab/ds", [tmp_path / "a.mszx"], api_key="msd_x")


def test_tag_tags_the_new_revision(server: FakeServer, files: list[Path]) -> None:
    revision = run(server, "lab/ds", files, tag="v1.0", api_key=KEY)
    assert revision.refs == ["main", "v1.0"]
    assert server.refs["v1.0"] == REV
    put = next(r for r in server.requests if r.method == "PUT")
    assert put.url.path == f"{BASE}/refs/v1.0"
    assert put.headers["Authorization"] == f"Bearer {KEY}"
    assert json.loads(put.content) == {"revision": REV}


def test_taken_tag_fails_before_anything_is_uploaded(
    server: FakeServer, files: list[Path]
) -> None:
    server.refs["v1.0"] = "aaaaaaaaaaaa"
    with pytest.raises(TagError, match="v1.0 already names revision aaaaaaaaaaaa"):
        run(server, "lab/ds", files, tag="v1.0", api_key=KEY)
    assert [r.url.path for r in server.requests] == [BASE, f"{BASE}/refs"]
    assert server.commits == 0


@pytest.mark.parametrize("tag", ["main", "0123456789ab", "a/b", ""])
def test_invalid_tag_fails_before_any_request(
    server: FakeServer, files: list[Path], tag: str
) -> None:
    with pytest.raises(ValueError):
        run(server, "lab/ds", files, tag=tag, api_key=KEY)
    assert server.requests == []


def test_failed_tag_names_the_committed_revision(
    server: FakeServer, files: list[Path]
) -> None:
    server.overrides["/refs/v1.0"] = lambda r: httpx.Response(
        409, json={"detail": "v1.0 already tags revision bbbbbbbbbbbb"}
    )
    with pytest.raises(TagError, match=f"Committed lab/ds@{REV}") as info:
        run(server, "lab/ds", files, tag="v1.0", api_key=KEY)
    assert "bbbbbbbbbbbb" in str(info.value)
    assert server.commits == 1
    assert not server.aborted


def test_cli_upload_tag(
    server: FakeServer,
    files: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(server.handler)
    monkeypatch.setattr(
        upload_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=transport, **kw),
    )
    monkeypatch.setenv("MS_API_KEY", KEY)
    argv = ["upload", "lab/ds", *map(str, files), "--tag", "v1.0", "--no-progress"]
    assert main(argv) == 0
    assert f"lab/ds@{REV}: 2 file(s) committed, tagged v1.0" in capsys.readouterr().err
    assert server.refs["v1.0"] == REV
