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
| Clean | `make clean` | Removes source artefacts, short texts and duplicates; writes stratified train/validation/test splits and `reports/data_cleaning.json` |
| EDA | `make eda` | Writes descriptive figures to `reports/figures/` |
| Train | `make train` | Trains three models on raw and cleaned text, tracks every run with MLflow and saves the best one; writes `reports/train_metrics.json` |

### Why the cleaning stage matters

The raw corpus contains strings that reveal where an article was published rather than
what it says. A classifier can exploit them without learning anything about the content.

![Source artefacts in the raw data](reports/figures/eda_source_artifacts.png)

The cleaning stage removes these artefacts and keeps both versions of every article
(`text_raw` and `text`), so their effect on model performance can be measured on identical
splits. After cleaning, 60,839 of the 72,134 raw articles remain.

### Model comparison (validation split)

| Model | F1 on raw text | F1 on cleaned text |
|---|---|---|
| Naive Bayes | 0.892 | 0.876 |
| Logistic regression | 0.963 | **0.944** |
| Linear SVM | 0.963 | 0.944 |

Logistic regression on cleaned text is selected. Runs can be inspected with
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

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
│   ├── data/
│   │   ├── ingest.py      # download + checksum verification
│   │   ├── validate.py    # schema and data quality checks
│   │   └── clean.py       # artefact removal, deduplication, splits
│   ├── text.py            # cleaning rules shared by pipeline and serving
│   ├── features.py        # model input construction
│   ├── analysis/
│   │   └── eda.py         # exploratory figures
│   └── models/
│       ├── train.py       # experiments, tracking, model selection
│       └── metrics.py     # classification metrics
├── tests/                 # unit tests
└── reports/               # generated reports and figures
```
