"""Command-line interface for msdatasets."""

from __future__ import annotations

import argparse
import logging
import sys
from importlib.metadata import version
from pathlib import Path

from rich.console import Console

from msdatasets import __version__
from msdatasets.download import (
    _parse_hf_spec,
    _parse_repo_spec,
    download_dataset,
    download_repo_dataset,
)
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    DownloadError,
    UploadError,
)
from msdatasets.hf import download_hf_dataset
from msdatasets.upload import DEFAULT_SPLIT, upload_dataset


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``msdatasets`` CLI."""
    parser = argparse.ArgumentParser(
        prog="msdatasets",
        description="A unified dataset framework for mass spectrometry",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for info, -vv for debug)",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=(
            f"%(prog)s {__version__} "
            f"(mscompress {version('mscompress')}, "
            f"mstransfer {version('mstransfer')})"
        ),
    )
    subparsers = parser.add_subparsers(dest="command")

    # --- download subcommand ---
    dl_parser = subparsers.add_parser("download", help="Download a dataset")
    dl_parser.add_argument(
        "dataset_id",
        help=(
            "Dataset to download: a server dataset name like 'my-lab/my-dataset', "
            "a repository spec like "
            "'pride/PXD075509' or 'massive/MSV000101460[file1.raw,file2.raw]', "
            "or a HuggingFace spec like "
            "'hf/<owner>/<repo>[file1.mszx,file2.mszx]'"
        ),
    )
    dl_parser.add_argument(
        "-r",
        "--revision",
        default=None,
        metavar="REV",
        help=(
            "Branch, tag or revision hash to download (default: main). "
            "Not supported for pride/... and massive/... specs."
        ),
    )
    dl_parser.add_argument(
        "--split",
        action="append",
        default=None,
        metavar="NAME",
        help=("Only download this split (repeat for several). Server datasets only."),
    )
    dl_parser.add_argument(
        "--config",
        default=None,
        metavar="NAME",
        help="Only download this config. Server datasets only.",
    )
    dl_parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Re-download files even if they already exist locally",
    )
    dl_parser.add_argument(
        "--no-progress",
        action="store_true",
        default=False,
        help="Disable the progress bar",
    )
    dl_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        metavar="N",
        help=(
            "Number of parallel downloads (default: 4). "
            "Ignored for hf/... specs (HF manages its own parallelism)."
        ),
    )
    dl_parser.add_argument(
        "--store-as",
        choices=["mszx", "msz", "mzml"],
        default="mszx",
        help="Storage format on disk (default: mszx)",
    )
    dl_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Write files directly to DIR instead of the shared cache "
            "(~/.ms/datasets/{namespace}/{slug}/{revision}).  "
            "No subdirectories are created."
        ),
    )

    up_parser = subparsers.add_parser(
        "upload",
        help="Upload .mszx files to a server dataset as a new revision",
        description=(
            "Upload .mszx files to a server dataset as a new revision. Needs "
            "an admin API key in MS_API_KEY (ask the server's operator). The "
            "dataset must exist unless --create is given."
        ),
    )
    up_parser.add_argument("dataset_id", help="Dataset name, e.g. 'my-lab/my-dataset'")
    up_parser.add_argument("files", nargs="+", type=Path, metavar="FILE")
    up_parser.add_argument(
        "-m", "--message", default="", help="Commit message of the revision"
    )
    up_parser.add_argument(
        "--split",
        default=DEFAULT_SPLIT,
        metavar="NAME",
        help=f"Split the files go in (default: {DEFAULT_SPLIT})",
    )
    up_parser.add_argument(
        "--config", default=None, metavar="NAME", help="Config the files go in"
    )
    up_parser.add_argument(
        "--create",
        action="store_true",
        default=False,
        help=(
            "Create the dataset, with no files, if it doesn't exist. Its "
            "namespace must exist (namespaces are created by the server's "
            "operator)"
        ),
    )
    up_parser.add_argument(
        "--name",
        dest="dataset_name",
        default=None,
        metavar="TEXT",
        help="Display name of a dataset made by --create",
    )
    up_parser.add_argument(
        "--description",
        default=None,
        metavar="TEXT",
        help="Description of a dataset made by --create",
    )
    up_parser.add_argument(
        "--card",
        type=Path,
        default=None,
        metavar="FILE",
        help="Markdown file with the card of a dataset made by --create",
    )
    up_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        metavar="N",
        help="Number of parallel uploads (default: 4)",
    )
    up_parser.add_argument(
        "--no-progress",
        action="store_true",
        default=False,
        help="Disable the progress bars",
    )

    args = parser.parse_args(argv)

    _configure_logging(args.verbose)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "download":
        return _cmd_download(args)
    if args.command == "upload":
        return _cmd_upload(args)

    return 0


def _configure_logging(verbosity: int) -> None:
    """Set up the ``msdatasets`` logger based on CLI verbosity."""
    if verbosity == 0:
        level = logging.WARNING
    elif verbosity == 1:
        level = logging.INFO
    else:
        level = logging.DEBUG

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))

    logger = logging.getLogger("msdatasets")
    logger.setLevel(level)
    logger.addHandler(handler)


def _cmd_download(args: argparse.Namespace) -> int:
    """Handle the ``download`` subcommand."""
    console = Console(stderr=True)

    hf_spec = _parse_hf_spec(args.dataset_id)
    repo_spec = None if hf_spec is not None else _parse_repo_spec(args.dataset_id)

    if hf_spec is not None and args.store_as != "mszx":
        console.print(
            "[bold red]Error:[/] --store-as is not supported for hf/... specs "
            "in this version (only 'mszx' is allowed)."
        )
        return 1

    if (hf_spec is not None or repo_spec is not None) and (args.split or args.config):
        console.print(
            "[bold red]Error:[/] --split and --config are only supported for "
            "server datasets (namespace/slug)."
        )
        return 1

    if repo_spec is not None and args.revision:
        console.print(
            "[bold red]Error:[/] --revision is not supported for pride/... and "
            "massive/... specs; they always import onto main."
        )
        return 1

    try:
        if hf_spec is not None:
            repo_id, filenames = hf_spec
            ds = download_hf_dataset(
                repo_id,
                filenames=filenames,
                revision=args.revision,
                force_download=args.force,
                show_progress=not args.no_progress,
                output_dir=args.output,
            )
        elif repo_spec is not None:
            source, accession, filenames = repo_spec
            ds = download_repo_dataset(
                source,
                accession,
                filenames=filenames,
                force_download=args.force,
                show_progress=not args.no_progress,
                max_workers=args.workers,
                store_as=args.store_as,
                output_dir=args.output,
            )
        else:
            ds = download_dataset(
                args.dataset_id,
                revision=args.revision,
                split=args.split,
                config=args.config,
                force_download=args.force,
                show_progress=not args.no_progress,
                max_workers=args.workers,
                store_as=args.store_as,
                output_dir=args.output,
            )
    except DatasetNotFoundError as exc:
        # The message says whether the dataset or the revision is missing.
        message = str(exc) or f"Dataset not found: {args.dataset_id}"
        console.print(f"[bold red]Error:[/] {message}")
        return 1
    except (DownloadError, ValueError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        return 1

    name = ds.full_name or ds.dataset_name or ds.dataset_id
    if ds.revision:
        name = f"{name}@{ds.revision}"
    console.print(f"[bold green]Done![/] {name}: {len(ds)} file(s) in {ds.cache_dir}")
    return 0


def _cmd_upload(args: argparse.Namespace) -> int:
    """Handle the ``upload`` subcommand."""
    console = Console(stderr=True)
    try:
        card_md = args.card.read_text(encoding="utf-8") if args.card else None
        revision = upload_dataset(
            args.dataset_id,
            args.files,
            message=args.message,
            split=args.split,
            config=args.config,
            max_workers=args.workers,
            create=args.create,
            dataset_name=args.dataset_name,
            description=args.description,
            card_md=card_md,
            show_progress=not args.no_progress,
        )
    except (
        AuthenticationError,
        DatasetNotFoundError,
        UploadError,
        ValueError,
        OSError,
    ) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        return 1
    console.print(
        f"[bold green]Done![/] {args.dataset_id}@{revision.rev}: "
        f"{len(args.files)} file(s) committed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
