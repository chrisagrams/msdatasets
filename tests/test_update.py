"""update_dataset against a mocked server (httpx.MockTransport)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from msdatasets import upload as upload_module
from msdatasets.cli import main
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    UploadError,
)
from msdatasets.upload import async_update_dataset, update_dataset

KEY = "msd_secretsecretsecret"
BASE = "/api/v1/datasets/lab/ds"


class FakeServer:
    """Just enough of the server's ``PATCH /datasets/{namespace}/{slug}``."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.dataset: dict[str, Any] = {
            "namespace": "lab",
            "slug": "ds",
            "full_name": "lab/ds",
            "name": "DS",
            "description": "runs",
            "license": None,
            "tags": [],
            "card_md": "",
            "revision": "0123456789ab",
            "downloads": 0,
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.headers.get("Authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"detail": "Invalid or missing API key"})
        if request.method != "PATCH" or request.url.path != BASE:
            return httpx.Response(404, json={"detail": "Dataset not found"})
        changes = json.loads(request.content)
        if "license: nope" in changes.get("card_md", ""):
            return httpx.Response(
                422,
                json={
                    "detail": [
                        {
                            "loc": ["body", "card_md"],
                            "msg": "Value error, 1 validation error for "
                            "CardMetadata\nlicense\n  Value error, unknown "
                            "license",
                        }
                    ]
                },
            )
        self.dataset.update(changes)
        if "card_md" in changes:
            self.dataset["license"] = "CC-BY-4.0"
            self.dataset["tags"] = [{"kind": "task", "value": "identification"}]
        return httpx.Response(200, json=self.dataset)

    def sent(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MS_API_URL", "http://test")
    monkeypatch.delenv("MS_API_KEY", raising=False)


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def mocked(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    """*server*, answering every client `update_dataset` makes."""
    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(server.handler)
    monkeypatch.setattr(
        upload_module.httpx,
        "AsyncClient",
        lambda **kw: real_client(transport=transport, **kw),
    )
    return server


def run(server: FakeServer, *args: Any, **kwargs: Any) -> Any:
    async def go() -> Any:
        transport = httpx.MockTransport(server.handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await async_update_dataset(*args, client=client, **kwargs)

    return asyncio.run(go())


def test_sends_only_given_fields(server: FakeServer) -> None:
    dataset = run(server, "lab/ds", description="new runs", api_key=KEY)
    assert server.requests[0].method == "PATCH"
    assert server.requests[0].url.path == BASE
    assert server.sent() == {"description": "new runs"}
    assert dataset.full_name == "lab/ds"
    assert dataset.description == "new runs"
    assert dataset.name == "DS"


def test_card_sets_license_and_tags(server: FakeServer) -> None:
    dataset = run(server, "lab/ds", dataset_name="New", card_md="# DS", api_key=KEY)
    assert server.sent() == {"name": "New", "card_md": "# DS"}
    assert dataset.card_md == "# DS"
    assert dataset.license == "CC-BY-4.0"
    assert [(t.kind, t.value) for t in dataset.tags] == [("task", "identification")]


def test_empty_strings_are_sent(server: FakeServer) -> None:
    """An empty card or description clears it: only None means 'keep'."""
    run(server, "lab/ds", description="", card_md="", api_key=KEY)
    assert server.sent() == {"description": "", "card_md": ""}


def test_key_from_environment(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    assert run(server, "lab/ds", description="x").description == "x"


def test_nothing_to_update(server: FakeServer) -> None:
    with pytest.raises(ValueError, match="Nothing to update"):
        run(server, "lab/ds", api_key=KEY)
    assert server.requests == []


def test_no_key_raises_before_any_request(server: FakeServer) -> None:
    with pytest.raises(AuthenticationError, match="MS_API_KEY"):
        run(server, "lab/ds", description="x")
    assert server.requests == []


def test_rejected_key(server: FakeServer) -> None:
    with pytest.raises(AuthenticationError, match="rejected") as info:
        run(server, "lab/ds", description="x", api_key="msd_wrong")
    assert "msd_wrong" not in str(info.value)


def test_unknown_dataset(server: FakeServer) -> None:
    with pytest.raises(DatasetNotFoundError, match="lab/other"):
        run(server, "lab/other", description="x", api_key=KEY)


def test_invalid_card_names_the_field(server: FakeServer) -> None:
    card = "---\nlicense: nope\n---\n# DS"
    with pytest.raises(UploadError, match="Could not update lab/ds") as info:
        run(server, "lab/ds", card_md=card, api_key=KEY)
    assert "license" in str(info.value)


def test_invalid_name(server: FakeServer) -> None:
    with pytest.raises(ValueError):
        run(server, "no-slash", description="x", api_key=KEY)


def test_sync_wrapper(mocked: FakeServer) -> None:
    dataset = update_dataset("lab/ds", description="x", api_key=KEY)
    assert dataset.description == "x"


def test_cli_update(
    mocked: FakeServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    card = tmp_path / "README.md"
    card.write_text("# DS v2", encoding="utf-8")
    argv = ["update", "lab/ds", "--name", "DS 2", "--card", str(card)]
    assert main(argv) == 0
    assert mocked.sent() == {"name": "DS 2", "card_md": "# DS v2"}
    assert "lab/ds: updated name, card" in capsys.readouterr().err


def test_cli_update_needs_a_field(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["update", "lab/ds"])
    assert info.value.code == 2
    assert "nothing to update" in capsys.readouterr().err


def test_cli_update_invalid_card(
    mocked: FakeServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("MS_API_KEY", KEY)
    card = tmp_path / "README.md"
    card.write_text("---\nlicense: nope\n---\n", encoding="utf-8")
    assert main(["update", "lab/ds", "--card", str(card)]) == 1
    assert "unknown license" in capsys.readouterr().err


def test_cli_update_missing_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["update", "lab/ds", "--card", str(tmp_path / "nope.md")]) == 1
    assert "nope.md" in capsys.readouterr().err


def test_cli_update_without_key(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["update", "lab/ds", "--description", "x"]) == 1
    assert "No API key" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.filterwarnings("error::RuntimeWarning")
async def test_update_dataset_in_running_loop_points_to_async() -> None:
    with pytest.raises(RuntimeError, match="await async_update_dataset"):
        update_dataset("lab/ds", description="x", api_key="msd_x")
