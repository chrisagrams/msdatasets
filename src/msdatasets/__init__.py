"""A unified dataset framework for mass spectrometry."""

__version__ = "0.2.0"  # x-release-please-version

from msdatasets.download import (
    async_download_dataset,
    async_download_repo_dataset,
    async_get_manifest,
    async_load_dataset,
    async_load_repo_dataset,
    download_dataset,
    download_repo_dataset,
    get_manifest,
    load_dataset,
    load_repo_dataset,
    verify_part,
)
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    DownloadError,
    ExtractionError,
    UploadError,
)
from msdatasets.hf import download_hf_dataset, load_hf_dataset
from msdatasets.models import (
    Dataset,
    DatasetInfo,
    DatasetPart,
    Manifest,
    PartMember,
    RepoSource,
    Revision,
)
from msdatasets.upload import (
    async_update_dataset,
    async_upload_dataset,
    update_dataset,
    upload_dataset,
)

__all__ = [
    "AuthenticationError",
    "Dataset",
    "DatasetInfo",
    "DatasetNotFoundError",
    "DatasetPart",
    "DownloadError",
    "ExtractionError",
    "Manifest",
    "PartMember",
    "RepoSource",
    "Revision",
    "UploadError",
    "async_download_dataset",
    "async_download_repo_dataset",
    "async_get_manifest",
    "async_load_dataset",
    "async_load_repo_dataset",
    "async_update_dataset",
    "async_upload_dataset",
    "download_dataset",
    "download_hf_dataset",
    "download_repo_dataset",
    "get_manifest",
    "load_dataset",
    "load_hf_dataset",
    "load_repo_dataset",
    "update_dataset",
    "upload_dataset",
    "verify_part",
    "__version__",
]
