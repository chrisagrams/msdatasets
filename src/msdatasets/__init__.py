"""A unified dataset framework for mass spectrometry."""

__version__ = "0.1.3"  # x-release-please-version

from msdatasets.download import (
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
    DatasetPart,
    Manifest,
    PartMember,
    RepoSource,
    Revision,
)
from msdatasets.upload import upload_dataset

__all__ = [
    "AuthenticationError",
    "Dataset",
    "DatasetNotFoundError",
    "DatasetPart",
    "DownloadError",
    "ExtractionError",
    "Manifest",
    "PartMember",
    "RepoSource",
    "Revision",
    "UploadError",
    "download_dataset",
    "download_hf_dataset",
    "download_repo_dataset",
    "get_manifest",
    "load_dataset",
    "load_hf_dataset",
    "load_repo_dataset",
    "upload_dataset",
    "verify_part",
    "__version__",
]
