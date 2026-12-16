# Fake News Detection: an End-to-End MLOps Pipeline

[![CI](https://github.com/celinehacioglu/fake-news-detection-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/celinehacioglu/fake-news-detection-mlops/actions/workflows/ci.yml)

This is a machine learning system which scores English language news articles as real or
fake. It's been built to be reproducible. It takes the raw data and builds a model which can
then be served, explained and monitored.

**Video demonstration:** [link to be added]

## The business problem

Platforms and newsrooms get vastly more articles than their fact checkers can possibly get
through. This is a triage tool for the team. It ranks the articles as they come in according
to how closely their language matches that of known unreliable sources. This enables the
reviewers to prioritize the most suspect articles. The tool also shows which words went into
each score.

This is a tool to assist in the decision making process, not to make a decision for you. A
false alarm is a waste of reviewer time, and acting without review could unfairly penalize a
publisher. A missed fake article is a missed opportunity to stop it. The evaluation below
details where the scores are reliable and where they are not. The system is designed to make
that boundary absolutely clear.

## Key results

| Question | Result |
|---|---|
| How good is the model on held-out articles from the same sources? | Accuracy 0.944 (95% CI 0.940 to 0.949), ROC-AUC 0.986. Across five cross-validation folds: 0.945 ± 0.002 |
| What is that worth to a review team? | Of the 20% of articles with the highest scores, 99.8% are fake. Reading the top 40% finds 87% of all fake articles; reading in random order would find 40% |
| How much of a raw-text score comes from shortcuts in the data? | A model trained on uncleaned text scores 0.966, and a single rule ("contains *(Reuters)* means real") already reaches 0.776 |
| Does it work on celebrity news (GossipCop)? | No. Accuracy 0.513, below the 0.677 of always answering "real". ROC-AUC 0.640 |
| Does it work on short political claims (LIAR2)? | No. ROC-AUC 0.592, close to chance |
| Can the system tell when it is out of its depth? | Yes. The drift monitor stays quiet on the test split and raises the alarm on GossipCop, without using any labels |

The model is very good at news that's similar to the training data, but it really doesn't do
well on other types of news. It picks up the writing style of the sources in the data set, it
doesn't learn whether the content is true or not. So it's appropriate for a supervised pilot
on news that's of a similar nature to its training data. It's not appropriate for any other
kind of news and it's not suitable for use in any form of automated decision making.

![Generalisation to unseen sources](reports/figures/generalisation.png)

## Architecture

```mermaid
flowchart LR
    subgraph Pipeline["Pipeline (DVC)"]
        A[Ingest<br/>download + checksum] --> B[Validate<br/>schema + label check]
        B --> C[Clean<br/>artefacts, duplicates, split]
        C --> D[Train<br/>24 runs, selection, quality gate]
        C --> X[External test sets<br/>GossipCop, LIAR2]
        D --> E[Evaluate<br/>intervals, segments, explanations]
        X --> E
    end
    D -. runs, metrics, registry .-> M[(MLflow)]
    D --> R[Released model]
    R --> API[FastAPI<br/>/predict]
    API --> UI[Streamlit<br/>web interface]
    API --> L[(Prediction log)]
    L --> MON[Drift monitor<br/>PSI]
    CI[GitHub Actions<br/>lint + tests] -.-> Pipeline
```

| Component | Tool | Purpose |
|---|---|---|
| Pipeline orchestration | DVC | Reruns only the stages affected by a change; records data and model hashes in `dvc.lock` |
| Data validation | Pandera | Stops the pipeline if schema, size, balance or label direction is wrong |
| Experiment tracking | MLflow | Parameters and metrics of every run; a registry with a `production` alias |
| Model | scikit-learn | TF-IDF features with a linear classifier |
| Serving | FastAPI | Prediction endpoint with input validation and explanations |
| Interface | Streamlit | Web page for trying the model |
| Packaging | Docker Compose | API and interface as two containers |
| Quality | Ruff, pytest, GitHub Actions | Linting and 65 unit tests on every push |
| Monitoring | Population Stability Index | Detects drift between reference data and logged predictions |

## Dataset

**WELFake** (Verma et al., 2021): 72,134 English news articles with title, body text
and a binary label, released under CC BY 4.0.

- Kaggle: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
- Original record of the authors on Zenodo: https://doi.org/10.5281/zenodo.4561253

The data are not stored in this repository. The ingestion stage downloads the dataset from
Kaggle (no account or token is needed), extracts the CSV file and verifies it against the MD5
checksum published by the authors.

Label convention used here: `0 = real`, `1 = fake`. The dataset card states the opposite,
but the data go against it; the validation stage confirms that on every run.

Two further datasets are used only to test generalization, never for training:
[GossipCop](https://huggingface.co/datasets/Jinyan1/GossipCop) (Shu et al., 2020; Su et al.,
2023) and [LIAR2](https://huggingface.co/datasets/chengxuphd/liar2) (Xu and Kechadi, 2024).
Fields, lineages and assumptions are all documented in [docs/DATA.md](docs/DATA.md).

## Getting started

Requires Python 3.12. Exact package versions are pinned in `requirements.txt`. The pipeline
takes about 10 minutes to run on a laptop and requires around 6 GB of memory.

```bash
git clone https://github.com/celinehacioglu/fake-news-detection-mlops.git
cd fake-news-detection-mlops
python3.12 -m venv .venv
source .venv/bin/activate
make install
```

### 1. Run the pipeline

```bash
make pipeline        # dvc repro: download, validate, clean, train, evaluate
```

Results are written to `reports/`. Single stages can be run with `make ingest`,
`make validate`, `make clean`, `make eda`, `make train`, `make external` and `make evaluate`.
`make mlflow` opens the experiment tracking UI at http://localhost:5000.

### 2. Serve the model

```bash
make serve           # API at http://localhost:8000, interactive docs at /docs
make ui              # web interface at http://localhost:8501 (second terminal)
```

Or with Docker, after the pipeline has produced the model:

```bash
make docker          # docker compose up --build
```

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"title": "Senate passes budget bill", "text": "The Senate passed a two year budget agreement early on Friday, sending it on to the House of Representatives after a very short overnight lapse in government funding."}'
```

The response contains the label, the probability that the article is fake and the terms that
were most responsible for the decision.

### 3. Monitor drift

```bash
make simulate        # send 300 celebrity news articles to the running API
make drift           # check the API's prediction log against the reference data
```

## Pipeline stages

| Stage | What it does | Output |
|---|---|---|
| `ingest` | Downloads the raw dataset and verifies its checksum | `data/raw/` |
| `validate` | Checks schema, size, class balance and label direction | `reports/data_validation.json` |
| `clean` | Removes source artefacts, short texts and duplicates; assigns each article to a split by a hash of its text (70/15/15) | `data/processed/`, `reports/data_cleaning.json` |
| `eda` | Descriptive figures | `reports/figures/eda_*.png` |
| `train` | Tries four settings each of logistic regression, Naive Bayes and a linear SVM on raw and on cleaned text; releases the best cleaned-text model if it passes the quality gate | `models/`, `reports/train_metrics.json` |
| `ablation` | Changes one feature setting at a time to justify the configuration | `reports/feature_ablation.json` |
| `external` | Downloads and prepares the two external test sets | `data/external/` |
| `evaluate` | Test metrics with confidence intervals, cross-validation, results by publisher, external tests, explanations | `reports/evaluation.json`, figures |
| `drift_check` | Proves the monitor on data with a known answer | `reports/drift_test.json`, `reports/drift_gossipcop.json` |

### Why the cleaning stage matters

The raw dataset includes strings that show where an article was published. Rather than
learning what the article is about, a classifier might simply use these cues.

![Source artefacts in the raw data](reports/figures/eda_source_artifacts.png)

The cleaning stage removes these artifacts and retains both the original and the cleaned
version of each article. Both versions (`text_raw` and `text`) are kept, so their effect on
model performance can be measured on identical splits. Duplicates are eliminated prior to
splitting, so no article ends up in two sets. After cleaning, 60,836 of the 72,134 raw articles
remain.

### Model selection

Best validation F1 of each model type, over four settings each:

| Model | Raw text | Cleaned text |
|---|---|---|
| Logistic regression | 0.9607 | **0.9363** (C = 100) |
| Linear SVM | 0.9612 | 0.9378 (C = 10) |
| Naive Bayes | 0.9034 | 0.8768 (alpha = 0.001) |

Only models trained on cleaned text can be released. Scores within 0.002 of the best are
treated as a tie, because differences of that size are smaller than the variation between
splits. In the case of a tie logistic regression is selected, as its predictions can be
disaggregated precisely into the contribution of each individual term. A model is only
released if its validation F1 is at least 0.90.

## Design decisions and their evidence

| Decision | Alternative considered | Evidence |
|---|---|---|
| Remove source artefacts before training | Train on the text as published | Raw-text accuracy 0.966 owes part of its score to artefacts: the same model drops to 0.927 once they are removed from the test articles, and one rule on "(Reuters)" reaches 0.776 |
| Drop duplicates before splitting | Split first | 8,456 exact duplicate rows would otherwise sit in both training and test data |
| Split by content hash | Random shuffle | A change of three rows reshuffled every split and moved validation F1 by more than a point |
| Words and two-word phrases | Single words only | Validation F1 0.936 against 0.920 |
| 100,000 features | 50,000 or 200,000 | 0.936 against 0.934 and 0.939. Differences of this size are within the spread between cross-validation folds; 100,000 keeps the model at 4.9 MB |
| Sublinear term frequency | Raw term counts | 0.936 against 0.931 |
| Remove stop words | Keep them | 0.936 against 0.939: again within the spread between folds, and without stop words the explanations are not filled with "the" and "of" |
| Logistic regression | Linear SVM, Naive Bayes | Best or tied validation F1; exact per-term explanations; probabilities without a calibration step |
| Linear model on TF-IDF | Fine-tuned transformer | Explainable term by term, trains in under a minute on a laptop CPU, and the model file is 4.9 MB. Left as future work, with the caveat that a stronger model can also learn the shortcuts better |
| Monitor batches, not single requests | Warn per request on unknown vocabulary | Only 34% of off-domain articles would be flagged individually; at batch level the shift is unmistakable (PSI 1.718 against a threshold of 0.2) |

The ablation numbers are in `reports/feature_ablation.json`.

## Monitoring

The API logs three signals for each prediction (it never logs the article itself): the
length, the proportion of words in the article which are unknown to the model and the
predicted probability. `make drift` compares their distribution with the validation split
using the Population Stability Index (PSI), with a PSI above 0.2 indicating drift.

| Batch | Unknown-word rate (PSI) | Predicted probability (PSI) | Verdict |
|---|---|---|---|
| WELFake test split | 0.001 | 0.002 | Stable |
| GossipCop | 1.718 | 1.980 | **Drift** |

The monitor raises the alarm on exactly the dataset where the model fails, without needing
any labels. What to do when it fires is all in the [runbook](docs/RUNBOOK.md).

## Documentation

| Document | Content |
|---|---|
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use, training data, performance by segment, limitations, ethical considerations |
| [docs/DATA.md](docs/DATA.md) | Data dictionary, lineage of every file, dated assumptions |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Environment, retraining and release, alerts, known failures |
| [CHANGELOG.md](CHANGELOG.md) | Every change to data, features and model, with its effect on the metric |

## Limitations

- The model can tell the style and the source, it can't verify the claim.
- The training data cover US politics from roughly 2015 to 2018 and are almost entirely in
  English.
- The labels in the corpus are assigned on a publisher basis rather than on a per article
  basis.
- Genuine articles from some publishers are flagged much more often than those from others
  (see the [model card](MODEL_CARD.md)).
- Even after removing known artifacts, some shortcuts remain. For example, outlet names
  inside sentences ("told Reuters", "Breitbart News") are still some of the most potent
  indicators of real news. The external tests show how much dataset-specific signal remains.

## Project structure

```
├── params.yaml              # all pipeline parameters
├── dvc.yaml / dvc.lock      # pipeline definition and recorded state
├── requirements.txt         # pinned versions of every dependency
├── MODEL_CARD.md            # what the model is for and where it fails
├── CHANGELOG.md             # changes and their effect on the metric
├── Dockerfile               # API image
├── docker-compose.yml       # API + web interface
├── app/                     # Streamlit interface
├── docs/                    # data documentation and runbook
├── src/fakenews/
│   ├── config.py            # parameter loading
│   ├── text.py              # cleaning rules shared by pipeline and API
│   ├── features.py          # model input construction
│   ├── data/                # ingest, validate, clean, external
│   ├── analysis/            # exploratory figures, feature ablation
│   ├── models/              # train, evaluate, explain, metrics
│   ├── serving/             # FastAPI application
│   └── monitoring/          # signals, drift detection, traffic replay
├── tests/                   # unit tests
├── reports/                 # metrics and figures produced by the pipeline
└── .github/workflows/       # continuous integration
```

## Development

```bash
make lint   # ruff
make test   # pytest
```

## References

- Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E.,
  Raji, I.D. and Gebru, T. (2019) 'Model cards for model reporting', *Proceedings of the
  Conference on Fairness, Accountability, and Transparency (FAT\* '19)*, pp. 220-229.
- Shu, K., Mahudeswaran, D., Wang, S., Lee, D. and Liu, H. (2020) 'FakeNewsNet: A data
  repository with news content, social context, and spatiotemporal information for studying
  fake news on social media', *Big Data*, 8(3), pp. 171-188.
- Su, J., Zhuo, T.Y., Mansurov, J., Wang, D. and Nakov, P. (2023) 'Fake news detectors are
  biased against texts generated by large language models', *arXiv preprint* arXiv:2309.08674.
- Verma, P.K., Agrawal, P., Amorim, I. and Prodan, R. (2021) 'WELFake: Word embedding over
  linguistic features for fake news detection', *IEEE Transactions on Computational Social
  Systems*, 8(4), pp. 881-893.
- Xu, C. and Kechadi, M-T. (2024) 'An enhanced fake news detection system with fuzzy deep
  learning', *IEEE Access*, 12, pp. 88006-88021.
