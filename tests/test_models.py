"""Tests for msdatasets.models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from msdatasets.models import (
    DatasetPart,
    NotificationEvent,
    PartMember,
    RepoDatasetRequest,
    RepoImportEvent,
    RepoImportStatus,
    RepoSource,
    TagRequest,
    TaskEvent,
)


class TestEnums:
    """Tests for the string enums."""

    def test_repo_source_values(self):
        assert RepoSource("pride") == RepoSource.PRIDE
        assert RepoSource("massive") == RepoSource.MASSIVE

    def test_repo_source_string_behavior(self):
        # Enum should be usable as a plain string (inherits from str).
        assert RepoSource.PRIDE.value == "pride"
        assert f"{RepoSource.MASSIVE.value}" == "massive"

    def test_repo_import_status_values(self):
        expected = {
            "pending",
            "downloading",
            "converting",
            "indexing",
            "complete",
            "failed",
        }
        assert {s.value for s in RepoImportStatus} == expected


class TestIsTerminal:
    """Tests for the is_terminal() methods on notification events."""

    def test_base_notification_event_is_not_terminal(self):
        assert NotificationEvent().is_terminal() is False

    @pytest.mark.parametrize("state", ["complete", "failed"])
    def test_task_event_terminal_states(self, state):
        assert TaskEvent(state=state).is_terminal() is True

    @pytest.mark.parametrize("state", ["queued", "running", "pending"])
    def test_task_event_non_terminal_states(self, state):
        assert TaskEvent(state=state).is_terminal() is False

    @pytest.mark.parametrize(
        "status", [RepoImportStatus.COMPLETE, RepoImportStatus.FAILED]
    )
    def test_repo_import_event_terminal(self, status):
        ev = RepoImportEvent(status=status, job_id="j1")
        assert ev.is_terminal() is True

    @pytest.mark.parametrize(
        "status",
        [
            RepoImportStatus.PENDING,
            RepoImportStatus.DOWNLOADING,
            RepoImportStatus.CONVERTING,
            RepoImportStatus.INDEXING,
        ],
    )
    def test_repo_import_event_non_terminal(self, status):
        ev = RepoImportEvent(status=status, job_id="j1")
        assert ev.is_terminal() is False


class TestRepoDatasetRequest:
    """Tests for RepoDatasetRequest serialization."""

    def test_default_filenames_is_none(self):
        req = RepoDatasetRequest()
        assert req.filenames is None

    def test_exclude_none_drops_filenames(self):
        req = RepoDatasetRequest()
        assert req.model_dump(exclude_none=True) == {}

    def test_with_filenames_serializes(self):
        req = RepoDatasetRequest(filenames=["a.raw", "b.mzML"])
        assert req.model_dump(exclude_none=True) == {"filenames": ["a.raw", "b.mzML"]}


class TestDatasetPartFrozen:
    """DatasetPart uses ``frozen=True`` — mutation should fail."""

    def test_cannot_mutate(self):
        part = DatasetPart(
            part_index=0,
            item_id="id",
            filename="f.mszx",
            split="train",
            num_indices=1,
            extract_url="/x",
            download_url="/y",
        )
        with pytest.raises(ValidationError):
            part.filename = "other.mszx"  # type: ignore[misc]


class TestTaskEventDigest:
    """TaskEvent.digest recovers the part's sha256 from ``cached_path``."""

    DIGEST = "ab" + "c" * 62

    def test_from_blob_key(self):
        event = TaskEvent(state="complete", cached_path=f"blobs/sha256/ab/{'c' * 62}")
        assert event.digest() == self.DIGEST

    @pytest.mark.parametrize(
        "cached_path",
        [None, "", "blobs/sha256/ab/not-hex", "/some/local/path.mszx"],
    )
    def test_unknown_or_malformed(self, cached_path):
        assert TaskEvent(state="complete", cached_path=cached_path).digest() is None


def test_part_kind_defaults_to_extract(make_part):
    """Manifests from servers without ``kind`` read as extracted parts."""
    part = make_part()
    assert part.kind == "extract"
    assert part.item_ids == []


def test_part_kind_file(make_part):
    part = make_part(kind="file", item_ids=["a", "b"])
    assert part.kind == "file"
    assert part.item_ids == ["a", "b"]


class TestDatasetPartMembers:
    """member/members on manifest parts."""

    BASE = {
        "part_index": 0,
        "item_id": "id",
        "filename": "nine_species.mszx",
        "split": "train",
        "num_indices": 4600,
        "extract_url": "/e",
        "download_url": "/d",
    }

    def test_parses_server_fields(self):
        part = DatasetPart.model_validate(
            {
                **self.BASE,
                "kind": "file",
                "member": None,
                "members": [
                    {
                        "name": "yeast.msz",
                        "source_file": "yeast.mzML",
                        "num_spectra": 1200,
                        "acquisition_type": "DDA",
                    },
                    {
                        "name": "human.msz",
                        "source_file": None,
                        "num_spectra": 3400,
                        "acquisition_type": "DIA",
                    },
                ],
            }
        )
        assert part.member is None
        assert [m.name for m in part.members] == ["yeast.msz", "human.msz"]
        assert part.members[1] == PartMember(
            name="human.msz", num_spectra=3400, acquisition_type="DIA"
        )

    def test_older_servers_parse(self):
        part = DatasetPart.model_validate(self.BASE)
        assert part.member is None
        assert part.members == []

    def test_unknown_acquisition_type_and_extra_keys_parse(self):
        member = PartMember.model_validate(
            {"name": "a.msz", "num_spectra": 1, "acquisition_type": "PRM", "x": 1}
        )
        assert member.acquisition_type == "PRM"
        assert member.source_file is None


class TestTagRequest:
    def test_body_is_the_revision_only(self):
        """The tag goes in the URL path, not the body."""
        assert TagRequest(tag="v1.0").model_dump() == {"revision": "main"}
        request = TagRequest(tag="v1.0", revision="0123456789ab")
        assert request.tag == "v1.0"
        assert request.model_dump() == {"revision": "0123456789ab"}

    @pytest.mark.parametrize("tag", ["v1.0", "release_2", "A-b.C", "x" * 128])
    def test_valid_tags(self, tag):
        assert TagRequest(tag=tag).tag == tag

    @pytest.mark.parametrize(
        ("tag", "match"),
        [
            ("main", "main isn't a tag"),
            ("0123456789ab", "revision hash"),
            ("a/b", "pattern"),
            ("v 1", "pattern"),
            ("", "at least 1"),
            ("x" * 129, "at most 128"),
        ],
    )
    def test_invalid_tags(self, tag, match):
        with pytest.raises(ValidationError, match=match):
            TagRequest(tag=tag)

    def test_uppercase_hex_is_a_tag(self):
        """The server's revision hashes are lowercase."""
        assert TagRequest(tag="0123456789AB").tag == "0123456789AB"
