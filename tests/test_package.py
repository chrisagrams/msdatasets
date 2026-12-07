"""Basic package tests."""

from importlib.metadata import version

import msdatasets


def test_version():
    """Test that version is defined."""
    assert hasattr(msdatasets, "__version__")
    assert isinstance(msdatasets.__version__, str)
    assert msdatasets.__version__ == version("msdatasets")


def test_import():
    """Test that package can be imported."""
    import msdatasets

    assert msdatasets is not None


def test_async_api_exported():
    """The async variants are importable from the package root."""
    for name in (
        "async_download_dataset",
        "async_download_repo_dataset",
        "async_get_manifest",
        "async_load_dataset",
        "async_load_repo_dataset",
        "async_update_dataset",
        "async_upload_dataset",
    ):
        assert name in msdatasets.__all__
        assert callable(getattr(msdatasets, name))
