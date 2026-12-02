# Fake News Detection: an End-to-End MLOps Pipeline

A reproducible machine learning system that scores English news articles as real or fake:
from raw data to a served, explained and monitored model.

> Work in progress. The system is being built stage by stage; this page describes what is
> available so far.

## Dataset

**WELFake** (Verma et al., 2021): 72,134 English news articles with title, body text
and a binary label, released under CC BY 4.0.

- Kaggle: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
- Zenodo (original record, used for the download): https://doi.org/10.5281/zenodo.4561253

The data are not stored in this repository. The ingestion stage downloads the file and
verifies it against the published MD5 checksum.

Label convention used here: `0 = real`, `1 = fake`. The dataset card states the opposite,
but the data contradict it; the validation stage checks this on every run.

## Getting started

Requires Python 3.12. Exact package versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/celinehacioglu/fake-news-detection-mlops.git
cd fake-news-detection-mlops
python3.12 -m venv .venv
source .venv/bin/activate
make install
```

### Run the stages

```bash
make ingest          # download the dataset and verify its checksum
make validate        # check schema, size, balance and label direction
make clean           # remove artefacts and duplicates, split the data
make eda             # write descriptive figures
make train           # run the experiments and release the best model
make mlflow          # experiment tracking UI at http://localhost:5000
```

Results are written to `reports/`.

## Pipeline stages

| Stage | What it does | Output |
|---|---|---|
| `ingest` | Downloads the raw dataset and verifies its checksum | `data/raw/` |
| `validate` | Checks schema, size, class balance and label direction | `reports/data_validation.json` |
| `clean` | Removes source artefacts, short texts and duplicates; assigns each article to a split by a hash of its text (70/15/15) | `data/processed/`, `reports/data_cleaning.json` |
| `eda` | Descriptive figures | `reports/figures/eda_*.png` |
| `train` | Tries four settings each of logistic regression, Naive Bayes and a linear SVM on raw and on cleaned text; releases the best cleaned-text model if it passes the quality gate | `models/`, `reports/train_metrics.json` |

### Why the cleaning stage matters

The raw corpus contains strings that reveal where an article was published rather than
what it says. A classifier can exploit them without learning anything about the content.

![Source artefacts in the raw data](reports/figures/eda_source_artifacts.png)

The cleaning stage removes these artefacts and keeps both versions of every article
(`text_raw` and `text`), so their effect on model performance is measured on identical
splits. Duplicates are removed before splitting, so no article appears in two sets. After
cleaning, 60,836 of the 72,134 raw articles remain.

### Model selection

Best validation F1 of each model type, over four settings each:

| Model | Raw text | Cleaned text |
|---|---|---|
| Logistic regression | 0.9607 | **0.9363** (C = 100) |
| Linear SVM | 0.9612 | 0.9378 (C = 10) |
| Naive Bayes | 0.9034 | 0.8768 (alpha = 0.001) |

Only models trained on cleaned text can be released. Scores within 0.002 of the best are
treated as a tie, because differences of that size are smaller than the variation between
splits, and ties go to logistic regression: its predictions break down exactly into the
contributions of single terms. A model is released only if its validation F1 is at least
0.90.

## Documentation

| Document | Content |
|---|---|
| [CHANGELOG.md](CHANGELOG.md) | Every change to data, features and model, with its effect on the metric |

## Project structure

```
├── params.yaml              # all pipeline parameters
├── requirements.txt         # pinned versions of every dependency
├── CHANGELOG.md             # changes and their effect on the metric
├── src/fakenews/
│   ├── config.py            # parameter loading
│   ├── text.py              # cleaning rules
│   ├── features.py          # model input construction
│   ├── data/                # ingest, validate, clean
│   ├── analysis/            # exploratory figures
│   └── models/              # train, metrics
├── tests/                   # unit tests
└── reports/                 # metrics and figures produced by the stages
```

## Development

```bash
make lint   # ruff
make test   # pytest
```

## References

- Verma, P.K., Agrawal, P., Amorim, I. and Prodan, R. (2021) 'WELFake: Word embedding over
  linguistic features for fake news detection', *IEEE Transactions on Computational Social
  Systems*, 8(4), pp. 881-893.
