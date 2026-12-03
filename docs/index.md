# msdatasets

A unified dataset framework for mass spectrometry.

`msdatasets` is a Python client and CLI for downloading mass spectrometry
datasets from the msdatasets server. Datasets are fetched by name or
by repository accession (PRIDE, MassIVE), cached on disk, and optionally
loaded as a PyTorch `Dataset` for training pipelines.

## Features

- **Flexible sources.** Download by name (any revision or split), by PRIDE / MassIVE accession —
  the server imports and converts remote projects on demand — or by
  HuggingFace dataset repo (`hf/<owner>/<repo>`), which streams `.mszx`
  files directly from the Hub.
- **Format-aware storage.** Store each download as `.mszx` (raw archive),
  `.msz` (compressed MS data), or `.mzML` (fully decompressed).
- **Parallel downloads** with a live `rich` progress bar.
- **On-demand extraction.** The server queues extraction tasks and streams
  their state back over SSE; the client follows until files are ready.
- **Filename filtering** with `accession[file1.raw,file2.mzML]` syntax.
- **PyTorch integration** via the optional `torch` extra, returning an
  `mscompress.datasets.torch.MSCompressDataset`. Pass
  `load_psms=True` to fetch PSMs alongside spectra.

## Installation

```bash
pip install msdatasets              # base install
pip install 'msdatasets[torch]'     # with PyTorch integration
pip install 'msdatasets[hf]'        # with HuggingFace Hub support
```

## Quick start

From the command line:

```bash
msdatasets download pride/PXD075509[19HCD_3.mzML] --store-as mzml
```

From Python:

```python
from msdatasets import download_repo_dataset

ds = download_repo_dataset(
    "pride",
    "PXD075509",
    filenames=["19HCD_3.mzML"],
    store_as="mzml",
)
for path in ds:
    ...
```

## Next steps

- [Getting Started](getting-started.md) — install, configure, and run your
  first download.
- [Usage](usage.md) — CLI reference, storage formats, repository specs,
  caching, and PyTorch integration.
- [API Reference](api.md) — auto-generated reference for the public Python
  API.

## For LLMs and coding agents

These docs are also published as Markdown, which models read far more
reliably than HTML:

- [`llms.txt`](https://chrisagrams.github.io/msdatasets/llms.txt) — index of
  every page, following the [llms.txt](https://llmstxt.org/) convention
- [`llms-full.txt`](https://chrisagrams.github.io/msdatasets/llms-full.txt) —
  the entire site concatenated into one file
- Per-page Markdown — append `index.md` to any page URL, e.g.
  [`getting-started/index.md`](https://chrisagrams.github.io/msdatasets/getting-started/index.md)

## License

MIT.
