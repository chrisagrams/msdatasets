# Usage

## CLI

The `msdatasets` command is installed as a console script by the package.

### `msdatasets download`

```
msdatasets [-v | -vv] download <dataset_id>
                               [-r REV]
                               [--split NAME ...]
                               [--config NAME]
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
| `--force`          | Re-download even if files are already cached                              |
| `--no-progress`    | Suppress the progress bar                                                 |
| `--workers N`      | Parallel downloads (default: `4`)                                         |
| `--store-as FMT`   | On-disk format: `mszx` (default), `msz`, or `mzml`                        |
| `-o, --output DIR` | Write files directly to `DIR`; bypasses the cache, no subdirectories      |
| `-v`, `-vv`        | Increase verbosity to `INFO` / `DEBUG` (applies to the whole command)     |

Exit codes: `0` on success, `1` on dataset/revision-not-found, invalid
name, or download error, `2` on argparse errors.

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
    store_as="mzml",  # mszx (default) | msz | mzml
    max_workers=8,
    force_download=False,
)

print(ds.full_name, ds.revision, ds.cache_dir)
for path in ds:
    ...
```

`Dataset` supports `len()`, indexing, and iteration over the downloaded
`Path` objects.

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

### Exceptions

- `DatasetNotFoundError` — server returned 404 for the dataset or project.
- `DownloadError` — network or server failure during download.
- `ExtractionError` — server-side extraction task failed
  (subclass of `DownloadError`).
