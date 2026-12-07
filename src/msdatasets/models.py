"""Data models for the msdatasets package."""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RepoSource(str, enum.Enum):
    """Supported repository sources for dataset imports."""

    PRIDE = "pride"
    MASSIVE = "massive"


class RepoImportStatus(str, enum.Enum):
    """Status of a repository file import job."""

    PENDING = "pending"
    DOWNLOADING = "downloading"
    CONVERTING = "converting"
    INDEXING = "indexing"
    COMPLETE = "complete"
    FAILED = "failed"


class PartMember(BaseModel, frozen=True):
    """A member (run) of an archive that a dataset part covers."""

    # The member's name in the archive, e.g. ``yeast.msz``.
    name: str
    source_file: str | None = None
    # Spectra in the whole member, not just those the part selects.
    num_spectra: int
    # ``"DIA"``, ``"DDA"``, ...; kept as a string so new types still parse.
    acquisition_type: str | None = None


class DatasetPart(BaseModel, frozen=True):
    """A single downloadable part of a dataset."""

    part_index: int
    kind: Literal["file", "extract"] = "extract"
    item_id: str
    # Every item the part covers (one per member for a "file" part).
    item_ids: list[str] = []
    filename: str
    split: str
    config: str | None = None
    # The member an "extract" part comes from; None for a "file" part.
    member: str | None = None
    # The members the part covers, in archive order (every member for a
    # "file" part, one for "extract").  Empty from servers that predate it.
    members: list[PartMember] = []
    num_indices: int
    # Set once the part has been extracted on the server, else None.
    sha256: str | None = None
    size: int | None = None
    extract_url: str
    download_url: str


class RepoDatasetRequest(BaseModel):
    """Request body for creating a dataset from a repository project."""

    filenames: list[str] | None = None


class RepoImportJob(BaseModel):
    """Status of a single repository file import job."""

    status: RepoImportStatus
    source: RepoSource | None = None
    file_name: str | None = None
    job_id: str | None = None
    dataset_id: str | None = None
    error_message: str | None = None


class RepoDatasetResponse(BaseModel):
    """Response from the repository dataset creation endpoint."""

    dataset_id: str
    dataset_name: str
    source: RepoSource
    accession: str
    total_files: int
    jobs: list[RepoImportJob]


class NotificationEvent(BaseModel):
    """Base schema for a payload received over an SSE stream."""

    model_config = ConfigDict(extra="ignore")

    def is_terminal(self) -> bool:
        """Return ``True`` when this event represents a terminal state."""
        return False


class TaskEvent(NotificationEvent):
    """SSE payload from ``/tasks/{task_id}/stream``."""

    state: str
    error: str | None = None
    # Storage key of the extracted part (``blobs/sha256/ab/cdef…``), once
    # complete.  Its last two segments spell the part's sha256 digest.
    cached_path: str | None = None

    def digest(self) -> str | None:
        """The sha256 hex digest of the extracted part, if known."""
        if not self.cached_path:
            return None
        head, _, tail = self.cached_path.rpartition("/")
        prefix = head.rpartition("/")[2]
        digest = prefix + tail
        return digest if re.fullmatch(r"[0-9a-f]{64}", digest) else None

    def is_terminal(self) -> bool:
        return self.state in ("complete", "failed")


class RepoImportEvent(NotificationEvent):
    """SSE payload from ``/repositories/datasets/{dataset_id}/stream``."""

    status: RepoImportStatus
    job_id: str
    source: RepoSource | None = None
    file_name: str | None = None
    dataset_id: str | None = None
    error_message: str | None = None

    # Download progress — populated on DOWNLOADING ticks, None elsewhere.
    # total_bytes is None when the server omits Content-Length (chunked transfer).
    # Fields are optional for forward/backward compat with older servers.
    bytes_downloaded: int | None = None
    total_bytes: int | None = None
    speed_bps: float | None = None

    def is_terminal(self) -> bool:
        return self.status in (RepoImportStatus.COMPLETE, RepoImportStatus.FAILED)


class Revision(BaseModel):
    """A committed revision of a server dataset, as `upload_dataset` returns it."""

    model_config = ConfigDict(extra="ignore")

    rev: str
    parent: str | None = None
    message: str = ""
    created_by: str | None = None
    created_at: datetime
    refs: list[str] = []


class Ref(BaseModel):
    """A ref of a server dataset: ``main`` or a tag, and the revision it names."""

    model_config = ConfigDict(extra="ignore")

    name: str
    revision: str


#: The ref that follows the latest commit; never a tag.
MAIN = "main"


class TagRequest(BaseModel):
    """A request to tag a revision: ``PUT .../refs/{tag}`` with body
    ``{"revision": ...}``.

    *tag* goes in the path, so it isn't in the body (`model_dump`).  It is
    checked against the server's rules: 1 to 128 letters, digits, ``.``,
    ``_`` or ``-`` (``REF_PATTERN``), not ``main``, and not 12 hex digits,
    which the server reads as a revision hash (``REV_PATTERN``).
    """

    tag: str = Field(
        exclude=True, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$"
    )
    revision: str = Field(MAIN, description="A `rev`, or the name of another ref.")

    @field_validator("tag")
    @classmethod
    def _not_main_or_a_rev(cls, tag: str) -> str:
        if tag == MAIN:
            raise ValueError("main isn't a tag: it moves only by commits")
        if re.fullmatch(r"[0-9a-f]{12}", tag):
            raise ValueError("it would read as a revision hash")
        return tag


class DatasetCreateRequest(BaseModel):
    """Request body for creating a server dataset.

    `upload_dataset` creates datasets with no items; the upload is their
    first revision with files.
    """

    namespace: str
    slug: str
    name: str | None = None
    description: str | None = None
    card_md: str | None = None
    items: list[dict[str, Any]] = []


class DatasetUpdateRequest(BaseModel):
    """Request body for changing a server dataset.

    Fields left as None are not sent, so the server keeps their values.
    """

    name: str | None = None
    description: str | None = None
    card_md: str | None = None


class DatasetTag(BaseModel):
    """A tag of a server dataset, set by its card's front matter."""

    kind: str
    value: str


class DatasetInfo(BaseModel):
    """A server dataset's metadata, as `update_dataset` returns it."""

    namespace: str
    slug: str
    full_name: str
    name: str | None = None
    description: str | None = None
    license: str | None = None
    tags: list[DatasetTag] = []
    card_md: str = ""
    # The ``rev`` that ``main`` points at; None before the first commit.
    revision: str | None = None


class UploadFileDeclaration(BaseModel):
    """A file declared when opening an upload session."""

    path: str
    split: str
    config: str | None = None
    sha256: str
    size: int


class UploadSessionRequest(BaseModel):
    """Request body for opening an upload session."""

    message: str = ""
    files: list[UploadFileDeclaration]


class UploadSession(BaseModel):
    """The server's answer to opening an upload session."""

    upload_id: str
    transfer_url: str
    expires_at: datetime


class Manifest(BaseModel):
    """Parsed server manifest describing available dataset parts."""

    dataset_id: str
    full_name: str
    dataset_name: str | None = None
    revision: str
    total_parts: int
    parts: list[DatasetPart]


@dataclass
class Dataset:
    """Result object returned by `load_dataset`.

    Supports ``len()``, indexing, and iteration over downloaded file paths.
    """

    dataset_id: str
    dataset_name: str | None
    cache_dir: Path
    files: list[Path] = field(default_factory=list)
    full_name: str | None = None
    revision: str | None = None

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Path:
        return self.files[index]

    def __iter__(self) -> Iterator[Path]:
        return iter(self.files)
