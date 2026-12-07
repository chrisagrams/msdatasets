"""Command-line interface for msdatasets."""

from __future__ import annotations

import argparse
import logging
import sys
from importlib.metadata import version
from pathlib import Path

from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from msdatasets import __version__
from msdatasets.download import (
    _parse_hf_spec,
    _parse_repo_spec,
    download_dataset,
    download_repo_dataset,
    get_manifest,
)
from msdatasets.exceptions import (
    AuthenticationError,
    DatasetNotFoundError,
    DownloadError,
    TagError,
    UploadError,
)
from msdatasets.hf import download_hf_dataset
from msdatasets.models import MAIN, Manifest, Ref
from msdatasets.refs import delete_tag, list_refs, tag_revision
from msdatasets.upload import DEFAULT_SPLIT, update_dataset, upload_dataset

_MEMBER_HELP = (
    "Only this member (run) of the archives: NAME (with or without .msz) or "
    "FILE:NAME for the member of one archive (repeat for several). Picking "
    "some members of an archive gets one part per member. Server datasets only."
)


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
        "--member",
        action="append",
        default=None,
        metavar="NAME",
        help=_MEMBER_HELP,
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

    ls_parser = subparsers.add_parser(
        "ls",
        help="List the parts of a server dataset and the members they cover",
        description=(
            "List the parts a download of a server dataset would fetch, with "
            "the members (runs) each covers. Nothing is downloaded."
        ),
    )
    ls_parser.add_argument("dataset_id", help="Dataset name, e.g. 'my-lab/my-dataset'")
    ls_parser.add_argument(
        "-r",
        "--revision",
        default=None,
        metavar="REV",
        help="Branch, tag or revision hash (default: main)",
    )
    ls_parser.add_argument(
        "--split",
        action="append",
        default=None,
        metavar="NAME",
        help="Only this split (repeat for several)",
    )
    ls_parser.add_argument(
        "--config", default=None, metavar="NAME", help="Only this config"
    )
    ls_parser.add_argument(
        "--member",
        action="append",
        default=None,
        metavar="NAME",
        help=_MEMBER_HELP.removesuffix(" Server datasets only."),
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
        "--tag",
        default=None,
        metavar="TAG",
        help=(
            "Tag the new revision, e.g. v1.0, so it can be downloaded with "
            "-r v1.0. Checked to be free before anything is uploaded"
        ),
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

    update_parser = subparsers.add_parser(
        "update",
        help="Change a server dataset's name, description or card",
        description=(
            "Change the display name, description or card of a server "
            "dataset. Only the fields given change. Needs an admin API key "
            "in MS_API_KEY (ask the server's operator)."
        ),
    )
    update_parser.add_argument(
        "dataset_id", help="Dataset name, e.g. 'my-lab/my-dataset'"
    )
    update_parser.add_argument(
        "--name",
        dest="dataset_name",
        default=None,
        metavar="TEXT",
        help="New display name",
    )
    update_parser.add_argument(
        "--description", default=None, metavar="TEXT", help="New description"
    )
    update_parser.add_argument(
        "--card",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Markdown file with the new card; its front matter sets the "
            "license and tags"
        ),
    )

    tag_parser = subparsers.add_parser(
        "tag",
        help="Tag a revision of a server dataset, or list or delete its tags",
        description=(
            "Tag a revision of a server dataset (main by default), so it can "
            "be downloaded with -r TAG. Tags never move. --list shows main "
            "and the tags; --delete deletes a tag (the revision stays). "
            "Tagging and deleting need an admin API key in MS_API_KEY (ask "
            "the server's operator)."
        ),
    )
    tag_parser.add_argument("dataset_id", help="Dataset name, e.g. 'my-lab/my-dataset'")
    tag_parser.add_argument("tag", nargs="?", default=None, help="Tag, e.g. v1.0")
    tag_parser.add_argument(
        "-r",
        "--revision",
        default=None,
        metavar="REV",
        help=f"Revision hash or ref to tag (default: {MAIN})",
    )
    tag_action = tag_parser.add_mutually_exclusive_group()
    tag_action.add_argument(
        "-l", "--list", action="store_true", help="List main and the tags"
    )
    tag_action.add_argument(
        "-d", "--delete", action="store_true", help="Delete the tag"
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
    if args.command == "update":
        if args.dataset_name is None and args.description is None and args.card is None:
            update_parser.error(
                "nothing to update: give --name, --description or --card"
            )
        return _cmd_update(args)
    if args.command == "ls":
        return _cmd_ls(args)
    if args.command == "tag":
        if args.list and (args.tag is not None or args.revision is not None):
            tag_parser.error("--list takes no TAG or --revision")
        if not args.list and args.tag is None:
            tag_parser.error("give a TAG, or --list")
        if args.delete and args.revision is not None:
            tag_parser.error("--delete takes no --revision")
        return _cmd_tag(args)

    return 0


def _message(exc: Exception) -> str:
    """*exc* as one line for an error message.

    A pydantic `ValidationError` (a request model refusing an argument)
    becomes ``invalid <field> <value>: <reason>`` per problem, without
    pydantic's multi-line layout and docs link.
    """
    if not isinstance(exc, ValidationError):
        return str(exc)
    problems = []
    for error in exc.errors():
        field = ".".join(map(str, error["loc"]))
        # A validator's ValueError reads "Value error, ..."; use its own text.
        is_value_error = error["type"] == "value_error"
        reason = str(error["ctx"]["error"]) if is_value_error else error["msg"]
        problems.append(f"invalid {field} {error['input']!r}: {reason}")
    return "; ".join(problems)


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

    if (hf_spec is not None or repo_spec is not None) and (
        args.split or args.config or args.member
    ):
        console.print(
            "[bold red]Error:[/] --split, --config and --member are only "
            "supported for server datasets (namespace/slug)."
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
                member=args.member,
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
        console.print(f"[bold red]Error:[/] {_message(exc)}")
        return 1

    name = ds.full_name or ds.dataset_name or ds.dataset_id
    if ds.revision:
        name = f"{name}@{ds.revision}"
    console.print(f"[bold green]Done![/] {name}: {len(ds)} file(s) in {ds.cache_dir}")
    return 0


def _cmd_ls(args: argparse.Namespace) -> int:
    """Handle the ``ls`` subcommand."""
    err = Console(stderr=True)
    try:
        manifest = get_manifest(
            args.dataset_id,
            revision=args.revision,
            split=args.split,
            config=args.config,
            member=args.member,
        )
    except DatasetNotFoundError as exc:
        message = str(exc) or f"Dataset not found: {args.dataset_id}"
        err.print(f"[bold red]Error:[/] {message}")
        return 1
    except (DownloadError, ValueError) as exc:
        err.print(f"[bold red]Error:[/] {_message(exc)}")
        return 1

    Console().print(_parts_table(manifest))
    return 0


def _format_size(size: int | None) -> str:
    """*size* in bytes, human-readable; ``-`` when not yet known."""
    if size is None:
        return "-"
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{size} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    raise AssertionError("unreachable")


def _parts_table(manifest: Manifest) -> Table:
    """A table of *manifest*'s parts, one row per member they cover."""
    n = len(manifest.parts)
    table = Table(
        title=f"{manifest.full_name}@{manifest.revision}: {n} part(s)",
        title_justify="left",
    )
    for column in ("Part", "Split", "Config", "Kind", "Size", "Member"):
        table.add_column(column)
    table.add_column("Spectra", justify="right")
    table.add_column("Acquisition")

    for part in manifest.parts:
        # The part's columns go on its first row only; a part from an older
        # server, with no members listed, still gets one row.
        rows = [
            (m.name, str(m.num_spectra), m.acquisition_type or "-")
            for m in part.members
        ] or [(part.member or "-", "-", "-")]
        for i, (name, spectra, acquisition) in enumerate(rows):
            first = i == 0
            table.add_row(
                part.filename if first else "",
                part.split if first else "",
                (part.config or "-") if first else "",
                part.kind if first else "",
                _format_size(part.size) if first else "",
                name,
                spectra,
                acquisition,
                end_section=i == len(rows) - 1,
            )
    return table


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
            tag=args.tag,
            show_progress=not args.no_progress,
        )
    except (
        AuthenticationError,
        DatasetNotFoundError,
        UploadError,
        ValueError,
        OSError,
    ) as exc:
        console.print(f"[bold red]Error:[/] {_message(exc)}")
        return 1
    tagged = f", tagged {args.tag}" if args.tag else ""
    console.print(
        f"[bold green]Done![/] {args.dataset_id}@{revision.rev}: "
        f"{len(args.files)} file(s) committed{tagged}"
    )
    return 0


def _cmd_update(args: argparse.Namespace) -> int:
    """Handle the ``update`` subcommand."""
    console = Console(stderr=True)
    try:
        card_md = args.card.read_text(encoding="utf-8") if args.card else None
        dataset = update_dataset(
            args.dataset_id,
            dataset_name=args.dataset_name,
            description=args.description,
            card_md=card_md,
        )
    except (
        AuthenticationError,
        DatasetNotFoundError,
        UploadError,
        ValueError,
        OSError,
    ) as exc:
        console.print(f"[bold red]Error:[/] {_message(exc)}")
        return 1
    changed = [
        field
        for field, value in (
            ("name", args.dataset_name),
            ("description", args.description),
            ("card", args.card),
        )
        if value is not None
    ]
    console.print(
        f"[bold green]Done![/] {dataset.full_name}: updated {', '.join(changed)}"
    )
    return 0


def _cmd_tag(args: argparse.Namespace) -> int:
    """Handle the ``tag`` subcommand."""
    console = Console(stderr=True)
    try:
        if args.list:
            refs = list_refs(args.dataset_id)
            Console().print(_refs_table(args.dataset_id, refs))
            return 0
        if args.delete:
            delete_tag(args.dataset_id, args.tag)
            console.print(
                f"[bold green]Done![/] deleted tag {args.tag} of {args.dataset_id}"
            )
            return 0
        ref = tag_revision(args.dataset_id, args.tag, args.revision or MAIN)
    except (
        AuthenticationError,
        DatasetNotFoundError,
        TagError,
        ValueError,
    ) as exc:
        console.print(f"[bold red]Error:[/] {_message(exc)}")
        return 1
    console.print(
        f"[bold green]Done![/] {args.dataset_id}@{ref.revision} is tagged {ref.name}"
    )
    return 0


def _refs_table(name: str, refs: list[Ref]) -> Table:
    """A table of a dataset's refs, ``main`` first."""
    table = Table(title=f"{name}: {len(refs)} ref(s)", title_justify="left")
    table.add_column("Ref")
    table.add_column("Revision")
    for ref in sorted(refs, key=lambda r: (r.name != MAIN, r.name)):
        table.add_row(ref.name, ref.revision)
    return table


if __name__ == "__main__":
    sys.exit(main())
