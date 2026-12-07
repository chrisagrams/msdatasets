"""Exceptions for the msdatasets package."""


class DatasetNotFoundError(Exception):
    """Raised when the server returns 404 for a dataset."""


class DownloadError(Exception):
    """Raised on network or server failures during download."""


class ExtractionError(DownloadError):
    """Raised when a server-side extraction task fails."""


class AuthenticationError(Exception):
    """Raised when the server rejects a write for want of a valid API key.

    The message says whether the key was missing or rejected (revoked,
    expired or wrong); it never contains the key.
    """


class UploadError(Exception):
    """Raised when an upload or update fails: a refused session, a failed
    transfer, a refused commit or a refused change to a dataset. The
    message carries the server's explanation."""


class TagError(UploadError):
    """Raised when the server refuses a tag: the name is taken by another
    revision, is ``main``, or looks like a revision hash. The message
    carries the server's explanation."""
