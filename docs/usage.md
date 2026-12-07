# Usage

## CLI

The `msdatasets` command is installed as a console script by the package.

`msdatasets --version` (or `-V`) prints the installed version, along with
the mscompress and mstransfer versions it runs against, e.g.
`msdatasets 0.1.3 (mscompress 1.2.3, mstransfer 0.5.0)`.

### `msdatasets download`

```
msdatasets [-v | -vv] download <dataset_id>
                               [-r REV]
                               [--split NAME ...]
                               [--config NAME]
                               [--member NAME ...]
                               [--force]
                               [--no-progress]
                               [--workers N]
                               [--store-as {mszx,msz,mzml}]
                               [-o DIR]
```

| Flag               | Description                                                               |
|--------------------|---------------------------------------------------------------------------|
| `dataset_id`       | Dataset name or spec (see [Dataset identifiers](#dataset-identifiers))   |
| `-r, --revision`   | Branch, tag or revision hash (default: `main`); not for repo specs        |
| `--split NAME`     | Only this split; repeat for several. Server datasets only                 |
| `--config NAME`    | Only this config. Server datasets only                                    |
| `--member NAME`    | Only this member (run); repeat for several. Server datasets only (see [Picking members](#picking-members)) |
| `--force`          | Re-download even if files are already cached                              |
| `--no-progress`    | Suppress the progress bar                                                 |
| `--workers N`      | Parallel downloads (default: `4`)                                         |
| `--store-as FMT`   | On-disk format: `mszx` (default), `msz`, or `mzml`                        |
| `-o, --output DIR` | Write files directly to `DIR`; bypasses the cache, no subdirectories      |
| `-v`, `-vv`        | Increase verbosity to `INFO` / `DEBUG` (applies to the whole command)     |

Exit codes: `0` on success, `1` on dataset/revision-not-found, invalid
name, or download error, `2` on argparse errors.

### `msdatasets ls`

```
msdatasets [-v | -vv] ls <dataset_id>
                         [-r REV]
                         [--split NAME ...]
                         [--config NAME]
                         [--member NAME ...]
```

Lists the parts a download of a server dataset would fetch, with the
members (runs) each one covers. Nothing is extracted or downloaded. The
flags are `download`'s filters, so `ls` with `--member` previews what
`download --member` fetches.

```
$ msdatasets ls my-lab/nine-species
my-lab/nine-species@3f9c2a1b: 2 part(s)
┏━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━┓
┃ Part              ┃ Split ┃ Config ┃ Kind    ┃ Size    ┃ Member     ┃ Spectra ┃ Acquisition ┃
┡━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━┩
│ nine_species.mszx │ train │ -      │ file    │ 18.2 MB │ yeast.msz  │    1200 │ DDA         │
│                   │       │        │         │         │ human.msz  │    3400 │ DIA         │
├───────────────────┼───────┼────────┼─────────┼─────────┼────────────┼─────────┼─────────────┤
│ holdout.mszx      │ test  │ -      │ extract │ -       │ run_07.msz │     900 │ DDA         │
└───────────────────┴───────┴────────┴─────────┴─────────┴────────────┴─────────┴─────────────┘
```

| Column        | Description                                                                 |
|---------------|-----------------------------------------------------------------------------|
| `Part`        | File name the part is saved as                                              |
| `Split`, `Config` | The part's split and config (`-`: no config)                            |
| `Kind`        | `file`: a whole stored archive; `extract`: extracted on the server          |
| `Size`        | Size of the part; `-` for an `extract` part not yet extracted               |
| `Member`      | Each member (run) the part covers, one row each, in archive order           |
| `Spectra`     | Spectra in the member                                                       |
| `Acquisition` | The member's acquisition type (`DDA`, `DIA`, ...)                           |

Exit codes: `0` on success, `1` on dataset/revision-not-found, invalid
name, or server error, `2` on argparse errors.

### `msdatasets upload`

```
msdatasets [-v | -vv] upload <dataset_id> FILE...
                             [-m MESSAGE]
                             [--split NAME]
                             [--config NAME]
                             [--create [--name TEXT]
                                       [--description TEXT]
                                       [--card FILE]]
                             [--tag TAG]
                             [--workers N]
                             [--no-progress]
```

Uploads `.mszx` files to a server dataset as a new revision. Needs an
admin API key in `MS_API_KEY` (see [Uploading](#uploading)); there is no
`--api-key` flag, so the key stays out of your shell history.

| Flag               | Description                                                  |
|--------------------|--------------------------------------------------------------|
| `dataset_id`       | Dataset name, `namespace/slug`; must exist unless `--create` |
| `FILE...`          | `.mszx` files, with distinct names                           |
| `-m, --message`    | Commit message of the revision                               |
| `--split NAME`     | Split the files go in (default: `train`)                     |
| `--config NAME`    | Config the files go in                                       |
| `--create`         | Create the dataset, empty, if it doesn't exist               |
| `--name TEXT`      | Display name of a dataset made by `--create`                 |
| `--description TEXT` | Description of a dataset made by `--create`                |
| `--card FILE`      | Markdown card of a dataset made by `--create`                |
| `--tag TAG`        | Tag the new revision (see [Tagging revisions](#tagging-revisions)) |
| `--workers N`      | Parallel uploads (default: `4`)                              |
| `--no-progress`    | Suppress the hashing and upload progress bars                |

Prints the new revision (`namespace/slug@rev`). Exit codes: `0` on
success, `1` on a missing or rejected key, unknown dataset or namespace,
invalid file, failed upload or refused tag, `2` on argparse errors.

### `msdatasets update`

```
msdatasets [-v | -vv] update <dataset_id>
                             [--name TEXT]
                             [--description TEXT]
                             [--card FILE]
```

Changes the display name, description or card of an existing server
dataset. Only the fields given are sent; the others keep their values.
Needs an admin API key in `MS_API_KEY`, like `upload`.

| Flag                 | Description                                              |
|----------------------|----------------------------------------------------------|
| `dataset_id`         | Dataset name, `namespace/slug` (these can't be changed)  |
| `--name TEXT`        | New display name                                         |
| `--description TEXT` | New description                                          |
| `--card FILE`        | Markdown file with the new card                          |

A new card replaces the dataset's license and tags, which the server reads
from its YAML front matter. A card the server refuses (e.g. an unknown
license or tag value) is reported with the server's reason, which names the
field. Exit codes: `0` on success, `1` on a missing or rejected key,
unknown dataset or refused change, `2` on argparse errors (including no
field to change).

### `msdatasets tag`

```
msdatasets [-v | -vv] tag <dataset_id> TAG [-r REV]
msdatasets [-v | -vv] tag <dataset_id> TAG --delete
msdatasets [-v | -vv] tag <dataset_id> --list
```

Tags a revision of a server dataset, lists its refs, or deletes a tag (see
[Tagging revisions](#tagging-revisions)). Tagging and deleting need an
admin API key in `MS_API_KEY`, like `upload`; listing doesn't.

| Flag             | Description                                                    |
|------------------|----------------------------------------------------------------|
| `dataset_id`     | Dataset name, `namespace/slug`                                 |
| `TAG`            | Tag name, e.g. `v1.0`                                          |
| `-r, --revision` | Revision hash or ref to tag (default: `main`)                  |
| `-l, --list`     | Print `main` and the tags, with the revision each names        |
| `-d, --delete`   | Delete `TAG`; the revision stays                               |

Exit codes: `0` on success, `1` on a missing or rejected key, unknown
dataset, revision or tag, invalid tag name, or a tag that already names
another revision, `2` on argparse errors.

## Uploading

Writes need an **admin API key** (`msd_…`). Keys are minted on the server
by its operator (`msdatasets-server keys create`); ask them for one, and
set it as `MS_API_KEY`:

```bash
export MS_API_KEY=msd_...
msdatasets upload my-lab/my-dataset run_01.mszx run_02.mszx -m "Add runs"
msdatasets upload my-lab/my-dataset holdout.mszx --split test
```

The dataset must exist. Pass `--create` (`create=True` in Python) to
create it, with no files, when it doesn't; the upload then becomes its
first revision with files. Creating is opt-in so a mistyped name fails
instead of making a stray dataset. The namespace must already exist:
namespaces are created by the server's operator. The dataset is checked,
and created if need be, before any file is hashed or sent.

```bash
msdatasets upload my-lab/new-dataset run_01.mszx --create \
    --name "New dataset" --description "Pilot runs" --card README.md
```

To change a dataset's name, description or card later, use
`msdatasets update` (`update_dataset` in Python):

```bash
msdatasets update my-lab/new-dataset --card README.md
```

An upload follows the server's upload-session flow: each file's SHA-256
and size are computed locally, a session is opened declaring them, the
files are sent with `mstransfer`, and the session is committed. The server
checks every file against its declared hash before committing, so a file
that changed after it was hashed is refused, by name. If anything fails,
or you press Ctrl-C, before the commit, the session is aborted.

The new revision is `main`'s files plus the uploaded ones; an uploaded
file replaces a file of the same name in the same split and config.

## Tagging revisions

Every upload makes a new revision and moves `main` to it. A **tag**, such
as `v1.0`, names one revision for good, so a release can still be
downloaded after later uploads with `-r v1.0` (`revision="v1.0"`):

```bash
msdatasets upload my-lab/my-dataset *.mszx -m "v1.0" --tag v1.0  # upload and tag
msdatasets tag my-lab/my-dataset v1.0                 # tag main
msdatasets tag my-lab/my-dataset v1.0 -r 3f9c2a1b7d4e # tag a revision or ref
msdatasets tag my-lab/my-dataset --list               # main and the tags
msdatasets tag my-lab/my-dataset v1.0 --delete        # the revision stays
```

- Tags never move. Tagging the revision a tag already names does nothing;
  tagging another one fails with the revision the tag names
  (`TagError`). Delete the tag first to reuse its name.
- A tag name is 1 to 128 letters, digits, `.`, `_` or `-`. It can't be
  `main`, or 12 hex digits, which would read as a revision hash.
- `upload --tag` checks the tag is free before anything is hashed or
  sent, then tags the committed revision. If tagging fails after the
  commit, the error names the committed revision, which stays.

## Picking members

An `.mszx` archive can hold several runs, its **members** (e.g.
`yeast.msz` and `human.msz` in `nine_species.mszx`). `msdatasets ls` lists
them. `--member` (`member=` in Python) downloads only the members named:

```bash
msdatasets download my-lab/nine-species --member yeast --member human
```

- `NAME` matches a member with or without its `.msz` suffix: `yeast` is
  `yeast.msz`.
- `FILE:NAME` picks the member of one archive, when several archives have a
  member of that name: `nine_species:yeast`. `FILE` is the archive's file
  name or stem (`nine_species.mszx` or `nine_species`); the split is on the
  last `:`.
- Picking some members of an archive downloads one part per member, named
  `{stem}.{member}.mszx` (e.g. `nine_species.yeast.mszx`), instead of the
  whole archive. Picking every member gets the whole archive.
- A member that matches nothing is skipped without an error; run `ls` with
  the same `--member` flags to check what a download will fetch.

`--member` combines with `--split` and `--config`: a part must pass every
filter. The server extracts a picked member cheaply, by copying it out of
the archive, and the download is checked against its sha256 as usual.

## Dataset identifiers

The `dataset_id` argument accepts these shapes:

| Shape                      | Example                                       |
|----------------------------|-----------------------------------------------|
| Dataset name               | `my-lab/my-dataset` (`namespace/slug`)        |
| Repository accession       | `pride/PXD075509` or `massive/MSV000101460`   |
| Accession with file subset | `pride/PXD075509[19HCD_3.mzML,other.mzML]`    |
| HuggingFace dataset repo   | `hf/<owner>/<repo>` or `hf/<owner>/<repo>[file1.mszx,file2.mszx]` |

Namespaces are lowercase letters, digits and `-`; slugs are letters, digits,
`.`, `_` and `-`. Both start with a letter or digit.

When a repository spec is supplied, the server imports the project on
demand (if not already imported) and streams progress over SSE until all
files are ready. The call is idempotent — re-running for the same project
returns the existing dataset. The server names it `{source}/{accession}`,
so after an import `pride/PXD075509` is also a plain dataset name on the
server, always on `main`.

When a HuggingFace spec is supplied, files are pulled directly from the
Hub via `huggingface_hub.snapshot_download`; the msdatasets server is not
involved. Only `.mszx`, `.msz`, `.mzML`, `manifest.json`, and `README.md`
are matched by default; pass an explicit filename subset to override.
Requires `pip install 'msdatasets[hf]'`. `--store-as` is rejected for
HuggingFace specs in this version — files are stored as-is.

## Storage formats

`--store-as` controls the on-disk extension and the client-side conversion
performed by `mstransfer`:

| Format | Extension | Description                                          |
|--------|-----------|------------------------------------------------------|
| `mszx` | `.mszx`   | Raw archive shipped by the server (no conversion)    |
| `msz`  | `.msz`    | Inner MSZ extracted from the MSZX archive            |
| `mzml` | `.mzML`   | Fully decompressed mzML                              |

The cache is keyed by the target filename. Switching `--store-as` for a
dataset you've already downloaded triggers a re-download in the new format
rather than reusing a stale artifact in a different format.

Freshly downloaded `.mszx` parts are checked against the sha256 digest the
server reports; a mismatched file is deleted and the download fails. `msz`
and `mzml` outputs are converted client-side and can't be checked against
the archive's digest. `verify_part(path, sha256)` runs the same check on
any file.

## Caching

Downloads are cached at `<cache_dir>/<namespace>/<slug>/<revision>/`, where
`<revision>` is the revision hash the server resolved (so `main` and `v1.0`
pointing at the same commit share a directory, and a new commit to `main`
downloads into a fresh one). `cache_dir` is resolved in this order:

1. `$MS_DATASETS_CACHE`
2. `$MS_HOME/datasets`
3. `~/.ms/datasets`

Each dataset directory also contains a `manifest.json` written after the
manifest is fetched, for offline inspection.

HuggingFace downloads land at `<cache_dir>/hf/<owner>/<repo>/` instead, to
preserve org/repo separation.

To write somewhere else entirely, pass `-o/--output DIR` on the CLI or
`output_dir=Path(...)` to the Python functions. The directory is used
as-is — no `{namespace}/{slug}/{revision}` or `hf/<owner>/<repo>`
subdirectory is added.

## Environment variables

| Variable            | Purpose                                      | Default                   |
|---------------------|----------------------------------------------|---------------------------|
| `MS_API_URL`        | Server base URL (without `/api/v1`)          | `https://datasets.lab.gy` |
| `MS_API_KEY`        | Admin API key for uploads (`msd_…`)          | —                         |
| `MS_DATASETS_CACHE` | Explicit cache directory                     | —                         |
| `MS_HOME`           | Alternative cache root (`$MS_HOME/datasets`) | `~/.ms`                   |

## Python API

### `download_dataset`

Download a dataset **by name** (`namespace/slug`) and return a `Dataset`:

```python
from msdatasets import download_dataset

ds = download_dataset(
    "my-lab/my-dataset",
    revision="v1.0",  # branch / tag / revision hash; default main
    split="train",  # or ["train", "test"]; default all splits
    config=None,  # optional config filter
    filenames=["file1.mzML"],  # optional subset
    member=["yeast", "nine_species:human"],  # optional members (runs)
    store_as="mzml",  # mszx (default) | msz | mzml
    max_workers=8,
    force_download=False,
)

print(ds.full_name, ds.revision, ds.cache_dir)
for path in ds:
    ...
```

`Dataset` supports `len()`, indexing, and iteration over the downloaded
`Path` objects. `member` is described in [Picking members](#picking-members).

### `get_manifest`

Fetch a dataset's manifest, the parts a download would fetch, without
downloading anything (what `msdatasets ls` prints). It takes
`download_dataset`'s `revision`, `split`, `config`, `filenames` and
`member` filters:

```python
from msdatasets import get_manifest

manifest = get_manifest("my-lab/nine-species", member="yeast")
print(manifest.full_name, manifest.revision)
for part in manifest.parts:  # DatasetPart
    print(part.filename, part.kind, part.split, part.config, part.size)
    for m in part.members:  # PartMember, in archive order
        print("  ", m.name, m.num_spectra, m.acquisition_type, m.source_file)
```

`part.member` is the member an `extract` part comes from (`None` for a
whole archive, `kind == "file"`). Against a server that predates members,
`part.members` is empty.

### `download_repo_dataset`

Import a PRIDE or MassIVE project and download the resulting dataset. Use
this for repository accessions — `download_dataset` only downloads
datasets that already exist on the server:

```python
from msdatasets import download_repo_dataset, RepoSource

ds = download_repo_dataset(
    RepoSource.PRIDE,  # or "pride" / "massive"
    "PXD075509",
    filenames=["19HCD_3.mzML"],
    store_as="mszx",
)
```

### `download_hf_dataset`

Pull `.mszx` files directly from a HuggingFace dataset repo. Requires
`pip install 'msdatasets[hf]'`:

```python
from msdatasets import download_hf_dataset

ds = download_hf_dataset(
    "myorg/proteomics-bench",
    filenames=["run_01.mszx", "run_02.mszx"],  # optional subset
    revision="v1.0",  # branch / tag / commit
    token=None,  # falls back to HF_TOKEN
)
print(ds.cache_dir, len(ds))
```

The HF flow does not go through the msdatasets server. `store_as` is not
supported — files land as-is.

### `load_dataset` / `load_repo_dataset` / `load_hf_dataset`

Convenience wrappers that return an
`mscompress.datasets.torch.MSCompressDataset`. They require
`pip install 'msdatasets[torch]'`:

```python
from msdatasets import load_dataset

# Dataset names, repository specs, and HuggingFace specs all work; filenames come
# from the [...] syntax.
dataset = load_dataset("pride/PXD075509[19HCD_3.mzML]")
dataset = load_dataset("my-lab/nine-species", member=["yeast"])  # server datasets
dataset = load_dataset("hf/myorg/proteomics-bench")
```

Pass `load_psms=True` to fetch PSMs alongside spectra. Each `dataset[i]`
then yields `(mz, intensity, psms)` instead of just `(mz, intensity)`, where
`psms` is a list of PSM row dicts read from the mzTab tables stored in each
`.mszx` archive. Only `.mszx` files carry PSMs:

```python
from msdatasets import load_dataset

dataset = load_dataset("hf/myorg/proteomics-bench", load_psms=True)
mz, intensity, psms = dataset[0]  # psms: list[dict], one per PSM on that scan
```

`cache_bytes` sets the byte budget for `MSCompressDataset`'s
decompressed-block cache, and `max_open_files` caps how many files it keeps
open at once. Both default to the mscompress defaults.

`load_dataset`, `load_repo_dataset`, and `load_hf_dataset` do not expose
`store_as`; they download to the default cache as `.mszx` and hand the
cache directory to `MSCompressDataset`.

### `upload_dataset`

Upload `.mszx` files to a dataset as a new revision and return the
committed `Revision`:

```python
from msdatasets import upload_dataset

rev = upload_dataset(
    "my-lab/my-dataset",
    [
        "run_01.mszx",  # in `split` (default "train")
        ("holdout.mszx", "test"),  # (path, split)
        ("ext.mszx", "test", "external"),  # (path, split, config)
    ],
    message="Add runs",
    api_key=None,  # default: MS_API_KEY
    create=False,  # True: create the dataset if it doesn't exist
    dataset_name=None,  # name, description and card of a created dataset
    description=None,
    card_md=None,
    tag=None,  # e.g. "v1.0": tag the new revision
    show_progress=True,
)
print(rev.rev, rev.parent, rev.created_by, rev.refs)
```

`async_upload_dataset` is the same, as a coroutine.

### `update_dataset`

Change an existing dataset's display name, description or card, and return
the updated dataset as a `DatasetInfo` (with the `license` and `tags` the
server read from the card's front matter):

```python
from msdatasets import update_dataset

info = update_dataset(
    "my-lab/my-dataset",
    dataset_name=None,  # fields left as None keep their values
    description="Pilot runs",
    card_md=open("README.md").read(),
    api_key=None,  # default: MS_API_KEY
)
print(info.license, info.tags)
```

At least one field must be given (`ValueError` otherwise).
`async_update_dataset` is the same, as a coroutine.

### `tag_revision`, `list_refs`, `delete_tag`

Tag a revision, list a dataset's refs, or delete a tag (see
[Tagging revisions](#tagging-revisions)):

```python
from msdatasets import delete_tag, list_refs, tag_revision

ref = tag_revision("my-lab/my-dataset", "v1.0")  # tags main
ref = tag_revision("my-lab/my-dataset", "v0.9", revision="3f9c2a1b7d4e")
print(ref.name, ref.revision)

for ref in list_refs("my-lab/my-dataset"):  # main and the tags
    print(ref.name, ref.revision)

delete_tag("my-lab/my-dataset", "v0.9")
```

`tag_revision` and `delete_tag` take `api_key=` (default: `MS_API_KEY`);
`list_refs` needs no key.

### Async API and Jupyter

The functions above start their own event loop, so they can't be called
where one is already running, as in a Jupyter notebook: there they raise a
`RuntimeError` naming the coroutine to await instead. Each has an async
variant that takes the same arguments:

| Sync                    | Async                         |
| ----------------------- | ----------------------------- |
| `get_manifest`          | `async_get_manifest`          |
| `download_dataset`      | `async_download_dataset`      |
| `download_repo_dataset` | `async_download_repo_dataset` |
| `load_dataset`          | `async_load_dataset`          |
| `load_repo_dataset`     | `async_load_repo_dataset`     |
| `upload_dataset`        | `async_upload_dataset`        |
| `update_dataset`        | `async_update_dataset`        |
| `tag_revision`          | `async_tag_revision`          |
| `list_refs`             | `async_list_refs`             |
| `delete_tag`            | `async_delete_tag`            |

```python
from msdatasets import async_load_dataset

ds = await async_load_dataset(
    "msdatasets/nine-species", member="yeast.PXD003868", load_psms=True
)
```

`async_upload_dataset` has no `show_progress`, and takes an optional
`httpx.AsyncClient`. `download_hf_dataset`
and `load_hf_dataset` don't use an event loop and work anywhere;
`async_load_dataset` runs them in a worker thread.

### Exceptions

- `DatasetNotFoundError` — server returned 404 for the dataset or project;
  for uploads, also a missing dataset without `create=True`, or a missing
  namespace.
- `DownloadError` — network or server failure during download.
- `ExtractionError` — server-side extraction task failed
  (subclass of `DownloadError`).
- `AuthenticationError` — no API key, or the server rejected it (revoked,
  expired or wrong). Raised before any file data is sent; never contains
  the key.
- `UploadError` — a transfer failed or the server refused the upload or an
  update, with the server's reason (e.g. which file's hash didn't match, or
  which card field is invalid).
- `TagError` — the server refused a tag: the name already names another
  revision (the message names it). A subclass of `UploadError`.
