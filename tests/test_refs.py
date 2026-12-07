"""list_refs, tag_revision and delete_tag against a mocked server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from msdatasets import refs as refs_module
from msdatasets.cli import main
from msdatasets.exceptions import AuthenticationError, DatasetNotFoundError, TagError
from msdatasets.refs import (
    async_delete_tag,
    async_list_refs,
    async_tag_revision,
    delete_tag,
    list_refs,
    tag_revision,
)

KEY = "msd_secretsecretsecret"
BASE = "/api/v1/datasets/lab/ds"
OLD = "aaaaaaaaaaaa"
NEW = "bbbbbbbbbbbb"


class FakeServer:
    """Just enough of the server's refs endpoints, modelled on its rules."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.revisions = {OLD, NEW}
        self.refs: dict[str, str] = {"main": NEW, "v0.9": OLD}

    def resolve(self, ref: str) -> str | None:
        if ref in self.revisions:
            return ref
        return self.refs.get(ref)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if not path.startswith(f"{BASE}/refs"):
            return httpx.Response(404, json={"detail": "Dataset not found"})
        if request.method == "GET":
            return httpx.Response(
                200,
                json=[{"name": n, "revision": r} for n, r in sorted(self.refs.items())],
            )
        if request.headers.get("Authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"detail": "Invalid or missing API key"})
        name = path.rsplit("/", 1)[1]
        if request.method == "PUT":
            if name == "main":
                return httpx.Response(
                    409, json={"detail": "main moves only by commits"}
                )
            ref = json.loads(request.content)["revision"]
            rev = self.resolve(ref)
            if rev is None:
                return httpx.Response(
                    404, json={"detail": f"Revision {ref!r} not found"}
                )
            if name in self.refs and self.refs[name] != rev:
                return httpx.Response(
                    409,
                    json={"detail": f"{name} already tags revision {self.refs[name]}"},
                )
            self.refs[name] = rev
            return httpx.Response(200, json={"name": name, "revision": rev})
        if request.method == "DELETE":
            if name not in self.refs:
                return httpx.Response(404, json={"detail": f"Ref {name!r} not found"})
            del self.refs[name]
            return httpx.Response(204)
        return httpx.Response(405)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_API_URL", "http://test")
    monkeypatch.delenv("MS_API_KEY", raising=False)


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def mocked(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    """*server*, answering every client the sync functions make."""
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(server.handler)
    monkeypatch.setattr(
        refs_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=transport, **kw),
    )
    return server


def run(server: FakeServer, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    async def go() -> Any:
        transport = httpx.MockTransport(server.handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await fn(*args, client=client, **kwargs)

    return asyncio.run(go())


def test_list_refs(server: FakeServer) -> None:
    refs = run(server, async_list_refs, "lab/ds")
    assert [(r.name, r.revision) for r in refs] == [("main", NEW), ("v0.9", OLD)]
    assert "Authorization" not in server.requests[0].headers


def test_list_refs_unknown_dataset(server: FakeServer) -> None:
    with pytest.raises(DatasetNotFoundError, match="lab/other"):
        run(server, async_list_refs, "lab/other")


def test_tag_main_by_default(server: FakeServer) -> None:
    ref = run(server, async_tag_revision, "lab/ds", "v1.0", api_key=KEY)
    assert (ref.name, ref.revision) == ("v1.0", NEW)
    request = server.requests[0]
    assert request.method == "PUT"
    assert request.url.path == f"{BASE}/refs/v1.0"
    assert json.loads(request.content) == {"revision": "main"}


def test_tag_a_revision(server: FakeServer) -> None:
    ref = run(server, async_tag_revision, "lab/ds", "v0.9-final", OLD, api_key=KEY)
    assert ref.revision == OLD


def test_tag_is_idempotent(server: FakeServer) -> None:
    ref = run(server, async_tag_revision, "lab/ds", "v0.9", OLD, api_key=KEY)
    assert ref.revision == OLD


def test_taken_tag_names_its_revision(server: FakeServer) -> None:
    with pytest.raises(TagError, match=f"v0.9 already tags revision {OLD}"):
        run(server, async_tag_revision, "lab/ds", "v0.9", api_key=KEY)


def test_unknown_revision(server: FakeServer) -> None:
    with pytest.raises(DatasetNotFoundError, match="'nope' not found"):
        run(server, async_tag_revision, "lab/ds", "v1.0", "nope", api_key=KEY)


@pytest.mark.parametrize(
    ("tag", "match"),
    [
        ("main", "main"),
        ("0123456789ab", "revision hash"),
        ("a/b", "pattern"),
        ("", "at least 1"),
        ("x" * 129, "at most 128"),
    ],
)
def test_invalid_tag_name(server: FakeServer, tag: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        run(server, async_tag_revision, "lab/ds", tag, api_key=KEY)
    assert server.requests == []


def test_tag_needs_a_key(server: FakeServer) -> None:
    with pytest.raises(AuthenticationError, match="MS_API_KEY"):
        run(server, async_tag_revision, "lab/ds", "v1.0")
    assert server.requests == []


def test_tag_rejected_key(server: FakeServer) -> None:
    with pytest.raises(AuthenticationError, match="rejected") as info:
        run(server, async_tag_revision, "lab/ds", "v1.0", api_key="msd_wrong")
    assert "msd_wrong" not in str(info.value)


def test_delete_tag(server: FakeServer) -> None:
    assert run(server, async_delete_tag, "lab/ds", "v0.9", api_key=KEY) is None
    assert "v0.9" not in server.refs
    assert server.requests[0].method == "DELETE"
    assert server.requests[0].url.path == f"{BASE}/refs/v0.9"


def test_delete_unknown_tag(server: FakeServer) -> None:
    with pytest.raises(DatasetNotFoundError, match="'v9' not found"):
        run(server, async_delete_tag, "lab/ds", "v9", api_key=KEY)


def test_delete_main_is_refused_locally(server: FakeServer) -> None:
    with pytest.raises(ValueError, match="main"):
        run(server, async_delete_tag, "lab/ds", "main", api_key=KEY)
    assert server.requests == []


def test_delete_needs_a_key(server: FakeServer) -> None:
    with pytest.raises(AuthenticationError):
        run(server, async_delete_tag, "lab/ds", "v0.9")


def test_sync_wrappers(mocked: FakeServer) -> None:
    assert tag_revision("lab/ds", "v1.0", api_key=KEY).revision == NEW
    assert {r.name for r in list_refs("lab/ds")} == {"main", "v0.9", "v1.0"}
    delete_tag("lab/ds", "v1.0", api_key=KEY)
    assert "v1.0" not in mocked.refs


def test_invalid_dataset_name() -> None:
    with pytest.raises(ValueError):
        list_refs("no-slash")


@pytest.mark.asyncio
@pytest.mark.filterwarnings("error::RuntimeWarning")
async def test_sync_in_running_loop_points_to_async() -> None:
    with pytest.raises(RuntimeError, match="await async_tag_revision"):
        tag_revision("lab/ds", "v1.0", api_key=KEY)


def test_cli_tag(
    mocked: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    assert main(["tag", "lab/ds", "v1.0"]) == 0
    assert f"lab/ds@{NEW} is tagged v1.0" in capsys.readouterr().err
    assert main(["tag", "lab/ds", "v0.9-rc", "-r", OLD]) == 0
    assert mocked.refs["v0.9-rc"] == OLD


def test_cli_tag_list(mocked: FakeServer, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tag", "lab/ds", "--list"]) == 0
    out = capsys.readouterr().out
    assert "lab/ds: 2 ref(s)" in out
    assert out.index("main") < out.index("v0.9")
    assert NEW in out and OLD in out


def test_cli_tag_delete(
    mocked: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    assert main(["tag", "lab/ds", "v0.9", "--delete"]) == 0
    assert "deleted tag v0.9 of lab/ds" in capsys.readouterr().err
    assert "v0.9" not in mocked.refs


def test_cli_tag_taken(
    mocked: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    monkeypatch.setenv("COLUMNS", "200")  # keep the message on one line
    assert main(["tag", "lab/ds", "v0.9"]) == 1
    err = capsys.readouterr().err
    assert (
        f"Could not tag main as v0.9 in lab/ds: v0.9 already tags revision {OLD}" in err
    )


@pytest.mark.parametrize(
    ("tag", "message"),
    [
        ("main", "invalid tag 'main': main isn't a tag: it moves only by commits"),
        ("a/b", "invalid tag 'a/b': String should match pattern"),
    ],
)
def test_cli_tag_invalid_name_is_one_line(
    tag: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    monkeypatch.setenv("COLUMNS", "200")
    assert main(["tag", "lab/ds", tag]) == 1
    err = capsys.readouterr().err
    assert message in err
    assert "pydantic.dev" not in err
    assert len(err.strip().splitlines()) == 1


def test_cli_tag_without_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tag", "lab/ds", "v1.0"]) == 1
    assert "No API key" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["tag", "lab/ds"], "give a TAG, or --list"),
        (["tag", "lab/ds", "v1", "--list"], "--list takes no TAG"),
        (["tag", "lab/ds", "--list", "-r", OLD], "--list takes no TAG"),
        (["tag", "lab/ds", "v1", "--delete", "-r", OLD], "--delete takes no"),
        (["tag", "lab/ds", "v1", "--list", "--delete"], "not allowed with"),
    ],
)
def test_cli_tag_usage_errors(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code == 2
    assert message in capsys.readouterr().err
