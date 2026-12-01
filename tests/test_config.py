"""Tests for msdatasets.config."""

from pathlib import Path
from unittest.mock import patch

import pytest

from msdatasets.config import (
    api_endpoint,
    get_api_url,
    get_cache_dir,
    get_dataset_dir,
    parse_dataset_name,
)


class TestGetApiUrl:
    """
    Tests for the get_api_url function.
    """

    def test_default(self):
        with patch.dict("os.environ", {}, clear=True):
            assert get_api_url() == "https://datasets.lab.gy"

    def test_env_override(self):
        with patch.dict("os.environ", {"MS_API_URL": "http://localhost:8000"}):
            assert get_api_url() == "http://localhost:8000"


class TestGetCacheDir:
    """
    Tests for the get_cache_dir function.
    """

    def test_default(self):
        with patch.dict("os.environ", {}, clear=True):
            result = get_cache_dir()
            assert result == Path.home() / ".ms" / "datasets"

    def test_ms_home(self):
        with patch.dict("os.environ", {"MS_HOME": "/custom/ms"}, clear=True):
            assert get_cache_dir() == Path("/custom/ms/datasets")

    def test_ms_datasets_cache(self):
        with patch.dict(
            "os.environ", {"MS_DATASETS_CACHE": "/direct/cache"}, clear=True
        ):
            assert get_cache_dir() == Path("/direct/cache")

    def test_ms_datasets_cache_takes_priority(self):
        with patch.dict(
            "os.environ",
            {
                "MS_DATASETS_CACHE": "/direct/cache",
                "MS_HOME": "/custom/ms",
            },
            clear=True,
        ):
            assert get_cache_dir() == Path("/direct/cache")


class TestGetDatasetDir:
    """
    Tests for the get_dataset_dir function.
    """

    def test_path_construction(self):
        with patch.dict("os.environ", {}, clear=True):
            result = get_dataset_dir("my-lab/my-dataset", "abc123def456")
            assert result == (
                Path.home()
                / ".ms"
                / "datasets"
                / "my-lab"
                / "my-dataset"
                / "abc123def456"
            )


class TestApiEndpoint:
    """Tests for api_endpoint: every route is under /api/v1."""

    def test_prefixes_api_version(self):
        with patch.dict("os.environ", {"MS_API_URL": "http://localhost:8000"}):
            assert (
                api_endpoint("/tasks/t1/stream")
                == "http://localhost:8000/api/v1/tasks/t1/stream"
            )

    def test_trailing_slash_on_base_url(self):
        with patch.dict("os.environ", {"MS_API_URL": "http://localhost:8000/"}):
            assert get_api_url() == "http://localhost:8000"
            assert api_endpoint("/x") == "http://localhost:8000/api/v1/x"


class TestParseDatasetName:
    """Tests for parse_dataset_name (``namespace/slug``)."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("my-lab/my-dataset", ("my-lab", "my-dataset")),
            ("pride/PXD000001", ("pride", "PXD000001")),
            ("lab/v1.0_final-set", ("lab", "v1.0_final-set")),
        ],
    )
    def test_valid(self, name, expected):
        assert parse_dataset_name(name) == expected

    @pytest.mark.parametrize(
        "name",
        [
            "550e8400-e29b-41d4-a716-446655440000",  # bare UUID: the old scheme
            "lab/",
            "/slug",
            "Lab/slug",  # namespaces are lowercase
            "lab/a/b",
            "lab/..",
            "../slug",
            "lab/.hidden",
        ],
    )
    def test_invalid(self, name):
        with pytest.raises(ValueError, match="namespace/slug"):
            parse_dataset_name(name)


class TestGetDatasetDirValidation:
    def test_rejects_bad_revision(self):
        with pytest.raises(ValueError, match="Invalid revision"):
            get_dataset_dir("lab/ds", "../escape")

    def test_rejects_bad_name(self):
        with pytest.raises(ValueError):
            get_dataset_dir("../etc", "main")
