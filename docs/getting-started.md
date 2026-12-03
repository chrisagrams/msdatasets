# Getting Started

## Installation

msdatasets requires Python 3.11.5 or newer. Install the base package from
PyPI:

```bash
pip install msdatasets
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add msdatasets
```

`load_dataset` and `load_repo_dataset` return a PyTorch-compatible
`MSCompressDataset`. To use them, install the `torch` extra:

```bash
pip install 'msdatasets[torch]'
```

To pull `.mszx` files from a HuggingFace dataset repo, install the `hf`
extra:

```bash
pip install 'msdatasets[hf]'
```

## Your first download

### By dataset name

```bash
msdatasets download my-lab/my-dataset

# Pin a tag (or branch, or revision hash) and pick a split
msdatasets download my-lab/my-dataset --revision v1.0 --split train
```

### Only some runs

`msdatasets ls` shows a dataset's parts and the runs (members) each archive
holds; `--member` downloads just those runs:

```bash
msdatasets ls my-lab/my-dataset
msdatasets download my-lab/my-dataset --member yeast --member human
```

### From a PRIDE project

```bash
msdatasets download pride/PXD075509
```

### A specific file, stored as mzML

```bash
msdatasets download pride/PXD075509[19HCD_3.mzML] --store-as mzml
```

### From a HuggingFace dataset repo

```bash
msdatasets download hf/myorg/proteomics-bench
msdatasets download 'hf/myorg/proteomics-bench[run_01.mszx,run_02.mszx]'
```

By default files land in `~/.ms/datasets/{namespace}/{slug}/{revision}/` (or
`~/.ms/datasets/hf/<owner>/<repo>/` for HuggingFace specs). See
[Usage › Caching](usage.md#caching) to change the behavior.

## From Python

```python
from msdatasets import download_dataset, download_repo_dataset

# By name
ds = download_dataset("my-lab/my-dataset", revision="v1.0", split="train")

# From a repository
ds = download_repo_dataset(
    "pride",
    "PXD075509",
    filenames=["19HCD_3.mzML"],
)

print(ds.dataset_name, len(ds))
for path in ds:
    print(path)
```

To load a MSDataset as a PyTorch Dataset (requires `pip install 'msdatasets[torch]'`):

```python
from msdatasets import load_dataset

# load_dataset accepts dataset names, repository specs, and HuggingFace specs
dataset = load_dataset("pride/PXD075509[19HCD_3.mzML]")
dataset = load_dataset("hf/myorg/proteomics-bench")
```

Pass `load_psms=True` to fetch PSMs alongside spectra. With it set, each
`dataset[i]` yields `(mz, intensity, psms)` instead of `(mz, intensity)`,
where `psms` is a list of PSM row dicts from the archive's stored mzTab
tables:

```python
from msdatasets import load_dataset

dataset = load_dataset("hf/myorg/proteomics-bench", load_psms=True)
mz, intensity, psms = dataset[0]  # psms: list[dict], one per PSM on that scan
```

## Pointing at a different server

The default server is `https://datasets.lab.gy`. Override it with the
`MS_API_URL` environment variable:

```bash
export MS_API_URL=http://localhost:8000
msdatasets download pride/PXD075509
```

Or in Python, before importing the download functions:

```python
import os

os.environ["MS_API_URL"] = "http://localhost:8000"

from msdatasets import download_dataset

...
```

See [Usage › Environment variables](usage.md#environment-variables) for the
full list.

## Development setup

Clone the repository and install in development mode:

```bash
git clone https://github.com/chrisagrams/msdatasets.git
cd msdatasets
uv sync --extra docs
uv run pre-commit install
```

Run the test suite (90% coverage gate):

```bash
uv run pytest
```

Serve the docs locally:

```bash
uv run zensical serve
```
