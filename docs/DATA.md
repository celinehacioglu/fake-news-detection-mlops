# Data documentation

What the data are, what every field means, how each file is produced, and what we assume
about them. Last reviewed: 2026-12-06.

## 1. Sources

| Dataset | Role | Where it comes from | Licence | Version pinned by |
|---|---|---|---|---|
| WELFake (Verma et al., 2021) | Training, validation, test | [Kaggle page](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification); downloaded from Kaggle; the authors' original record is on [Zenodo](https://doi.org/10.5281/zenodo.4561253) | CC BY 4.0 | MD5 checksum in `params.yaml` |
| GossipCop (Shu et al., 2020; text version by Su et al., 2023) | External test only | [Hugging Face](https://huggingface.co/datasets/Jinyan1/GossipCop), human-written splits | Not stated by the uploader | Repository revision and MD5 in `params.yaml` |
| LIAR2 (Xu and Kechadi, 2024) | External test only | [Hugging Face](https://huggingface.co/datasets/chengxuphd/liar2), test split | Apache 2.0 | Repository revision and MD5 in `params.yaml` |

No data file is stored in git. The pipeline downloads every file and stops if a checksum does
not match.

## 2. Data dictionary

### Raw corpus: `data/raw/WELFake_Dataset.csv` (72,134 rows)

| Field | Type | Allowed values | Meaning |
|---|---|---|---|
| *(unnamed)* | integer | 0 to 72,133 | Row number written by the authors. Dropped on load. |
| `title` | text, may be missing | free text | Headline. Missing in 558 rows. |
| `text` | text, may be missing | free text | Body of the article. Missing in 39 rows. |
| `label` | integer | 0 or 1 | **0 = real, 1 = fake.** Publisher-level label: all articles of a source share it. |

### Processed splits: `data/processed/{train,val,test}.parquet` (42,868 / 8,840 / 9,128 rows)

| Field | Type | Allowed values | Meaning |
|---|---|---|---|
| `title` | text | may be empty | Headline after cleaning. This is what the model sees. |
| `text` | text | at least 200 characters | Body after cleaning. This is what the model sees. |
| `title_raw` | text | may be empty | Headline as published. Used only to measure the effect of cleaning. |
| `text_raw` | text | | Body as published. Used only to measure the effect of cleaning. |
| `label` | integer | 0 or 1 | 0 = real, 1 = fake. |

### External test sets: `data/external/{gossipcop,liar2}.parquet` (10,797 / 2,296 rows)

| Field | Type | Allowed values | Meaning |
|---|---|---|---|
| `title` | text | may be empty | Headline after cleaning. Always empty for LIAR2. |
| `text` | text | | Article body (GossipCop) or a single statement (LIAR2), after cleaning. |
| `label` | integer | 0 or 1 | 0 = real, 1 = fake. GossipCop: derived from the ratings of the fact-checking site of the same name (Shu et al., 2020). LIAR2: PolitiFact ratings "mostly false", "false" and "pants on fire" count as fake; "half true" and better count as real. |

### Prediction log: `logs/predictions.jsonl` (one line per API request)

| Field | Type | Unit or range | Meaning |
|---|---|---|---|
| `timestamp` | text | ISO 8601, UTC | When the prediction was made. |
| `word_count` | integer | words | Length of the cleaned title and body. |
| `oov_rate` | number | 0 to 1 | Share of the article's words that are not in the model's vocabulary. |
| `fake_probability` | number | 0 to 1 | The model's output. |
| `label` | text | `real` or `fake` | The decision at threshold 0.5. |

The article itself is never written to the log.

### Model metadata: `models/metadata.json`

| Field | Meaning |
|---|---|
| `model`, `settings` | The released model type and its hyperparameters. |
| `validation_metrics` | Scores on the validation split, which decided the selection. |
| `trained_at`, `git_commit`, `data_md5` | When, from which code and from which data the model was built. |
| `mlflow` | Experiment, run id, registry name, version and alias of the released model. |
| `environment` | Python and scikit-learn versions used for training. |

## 3. Lineage

Every file is produced by one script from named inputs. `dvc.yaml` holds the same information
in machine-readable form, and `dvc.lock` records the hash of each input and output.

| Output | Produced by | From | Parameters |
|---|---|---|---|
| `data/raw/WELFake_Dataset.csv` | `data/ingest.py` | Kaggle download | `data` |
| `reports/data_validation.json` | `data/validate.py` | raw corpus | `validation` |
| `data/processed/*.parquet`, `reports/data_cleaning.json` | `data/clean.py` with the rules in `text.py` | raw corpus | `clean` |
| `reports/figures/eda_*.png` | `analysis/eda.py` | processed splits | `eda` |
| `models/model.joblib`, `models/metadata.json`, `reports/train_metrics.json` | `models/train.py` | train and validation splits | `train` |
| `reports/feature_ablation.json` | `analysis/ablation.py` | train and validation splits, model metadata | `train.tfidf`, `ablation` |
| `data/external/*.parquet` | `data/external.py` with the rules in `text.py` | Hugging Face downloads, train split (to remove overlaps) | `external` |
| `reports/evaluation.json`, `reports/figures/*.png` | `models/evaluate.py` | models, all splits, external sets | `evaluate`, `train.tfidf` |
| `reports/drift_*.json` | `monitoring/drift.py` | model, validation split, the batch to check | `monitoring` |
| `logs/predictions.jsonl` | `serving/api.py` | live requests | `monitoring.prediction_log` |

Paths of scripts are relative to `src/fakenews/`.

### From raw rows to training rows

| Step | Rows left | Rows removed |
|---|---|---|
| Raw corpus | 72,134 | |
| Drop rows without text | 72,095 | 39 |
| Remove source artefacts, then drop texts under 200 characters | 69,160 | 2,935 |
| Drop duplicates (same text after normalising case and punctuation) | 60,836 | 8,324 |

The cleaned corpus is 43.8% fake. Each article is assigned to a split by a hash
of its raw text, in the proportions 70% training, 15% validation and 15% test. An article
therefore keeps its split when cleaning rules change or data are added. Because the
assignment does not look at the label, the share of fake articles differs slightly between
the splits (43.8%, 43.2% and 44.1%).

## 4. Assumptions and limitations

Each item is dated so that it can be re-checked.

| Date | Assumption or limitation | How it is handled |
|---|---|---|
| 2026-11-30 | The dataset card says `0 = fake, 1 = real`. The data say the opposite: the "(Reuters)" agency tag appears in 60.7% of label 0 and 0.04% of label 1. | We use `0 = real`. `validate.py` re-checks the direction on every run and stops the pipeline if it flips. |
| 2026-11-30 | The file is exactly the published one. | MD5 checksum verified after every download. |
| 2026-12-01 | Labels describe publishers, not articles. A true article from an unreliable site is labelled fake. | Cannot be fixed from this data. Stated in the model card; external tests use fact-checker labels. |
| 2026-12-01 | The corpus contains strings that reveal the publisher. | Removed by the rules in `text.py`. Raw text is kept next to the cleaned text so the effect can be measured. |
| 2026-12-01 | 8,456 rows are exact duplicates of another row. | Duplicates are removed before the split, so no article is in two sets. |
| 2026-12-01 | Texts under 200 characters are comments or fragments, not articles. | Dropped. 89% of them are labelled fake, so keeping them would teach the model that short means fake. |
| 2026-12-02 | The corpus is described as English. A check on the share of common English function words finds about 470 cleaned articles (0.8%) that are not English prose, mostly Russian, Spanish, German and French, and 98% of them are labelled fake. | Not filtered in this version. To the model, a text in another language looks fake; this is recorded as a known shortcut in the model card. A language filter in the cleaning stage would remove it. |
| 2026-12-02 | The cleaning rules are hand-written and incomplete. | The model's strongest terms are inspected after each training run; artefacts found there are added to the rules and recorded in the changelog. |
| 2026-12-03 | Near-duplicates (same story, small edits) survive exact deduplication. | Measured in the evaluation: 3.3% of test articles have a near-twin in training; removing them changes accuracy from 0.944 to 0.943. |
| 2026-12-03 | GossipCop "fake" means a celebrity story that the fact-checking site GossipCop rated as untrue. This is a different notion from "published by an unreliable site". | Used as a deliberately hard external test, never for training. |
| 2026-12-03 | LIAR2 has six truth levels; we draw the line between "half true" and "mostly false". | Stated here and in `external.py`. A different cut would change the LIAR2 figures. |

### What the data do not contain

- No publication date, so performance over time cannot be measured and the time range is known only from the source datasets (roughly 2015 to 2018).
- No publisher, author or URL field. Publishers can be recognised only for the sources that leave a mark in the text (Reuters, The New York Times, Breitbart).
- No topic field. The corpus is dominated by US politics; other topics are barely represented.
- No article-level fact-checks.

## References

- Shu, K., Mahudeswaran, D., Wang, S., Lee, D. and Liu, H. (2020) 'FakeNewsNet: A data repository with news content, social context, and spatiotemporal information for studying fake news on social media', *Big Data*, 8(3), pp. 171-188.
- Su, J., Zhuo, T.Y., Mansurov, J., Wang, D. and Nakov, P. (2023) 'Fake news detectors are biased against texts generated by large language models', *arXiv preprint* arXiv:2309.08674.
- Verma, P.K., Agrawal, P., Amorim, I. and Prodan, R. (2021) 'WELFake: Word embedding over linguistic features for fake news detection', *IEEE Transactions on Computational Social Systems*, 8(4), pp. 881-893.
- Xu, C. and Kechadi, M-T. (2024) 'An enhanced fake news detection system with fuzzy deep learning', *IEEE Access*, 12, pp. 88006-88021.
