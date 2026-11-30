# Fake News Detection: an End-to-End MLOps Pipeline

A reproducible machine learning pipeline that classifies news articles as real or fake,
from raw data to a served model.

> Work in progress. The pipeline is being built stage by stage; this page lists what is
> available so far.

## Dataset

**WELFake** (Verma et al., 2021): 72,134 English news articles with title, body text and a
binary label, released under CC BY 4.0.

- Kaggle: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
- Zenodo (original record, used for the download): https://doi.org/10.5281/zenodo.4561253

The data are not stored in this repository. The ingestion stage downloads the file and
verifies it against the published MD5 checksum.

Label convention used here: `0 = real`, `1 = fake`. The dataset card states the opposite,
but the data contradict it; the validation stage checks this explicitly.

## Getting started

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
make install
```

## Pipeline stages

| Stage | Command | What it does |
|---|---|---|
| Ingest | `make ingest` | Downloads the raw dataset and verifies its checksum |
| Validate | `make validate` | Checks schema, size, class balance and label semantics; writes `reports/data_validation.json` |

## Development

```bash
make lint   # ruff
make test   # pytest
```

## Project structure

```
├── params.yaml            # all pipeline parameters
├── src/fakenews/
│   ├── config.py          # parameter loading
│   └── data/
│       ├── ingest.py      # download + checksum verification
│       └── validate.py    # schema and data quality checks
├── tests/                 # unit tests
└── reports/               # generated reports
```
