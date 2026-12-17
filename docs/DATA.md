# Data documentation

This page explains which data the project uses, what each column means and how each file is
made. Last reviewed: 2026-12-18.

## 1. Where the data come from

| Dataset | Used for | Source | Licence |
|---|---|---|---|
| WELFake (Verma et al., 2021) | Training, validation and test | [Kaggle](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) | CC BY 4.0 |
| GossipCop (Shu et al., 2020; text version by Su et al., 2023) | External test only | [Hugging Face](https://huggingface.co/datasets/Jinyan1/GossipCop) | Not stated |
| LIAR2 (Xu and Kechadi, 2024) | External test only | [Hugging Face](https://huggingface.co/datasets/chengxuphd/liar2) | Apache 2.0 |

No data file is stored in git. The pipeline downloads every file and checks its MD5 checksum
from `params.yaml`. If a checksum does not match, the pipeline stops.

## 2. What the columns mean

**Raw data: `data/raw/WELFake_Dataset.csv` (72,134 rows)**

| Column | Meaning |
|---|---|
| `title` | Headline. Missing in 558 rows. |
| `text` | Body of the article. Missing in 39 rows. |
| `label` | **0 = real, 1 = fake.** The label belongs to the publisher, not to the single article. |

**Cleaned data: `data/processed/train.parquet`, `val.parquet`, `test.parquet`
(42,868 / 8,840 / 9,128 rows)**

| Column | Meaning |
|---|---|
| `title`, `text` | Headline and body after cleaning. This is what the model sees. |
| `title_raw`, `text_raw` | Headline and body as published. Kept only to measure the effect of cleaning. |
| `label` | 0 = real, 1 = fake. |

**External test sets: `data/external/gossipcop.parquet` and `liar2.parquet`
(10,797 / 2,296 rows)**

The columns are `title`, `text` and `label`. In GossipCop a story is fake if the fact-checking
site rated it as untrue. In LIAR2 the PolitiFact ratings "mostly false", "false" and "pants on
fire" count as fake.

**Prediction log: `logs/predictions.jsonl` (one line per API request)**

| Column | Meaning |
|---|---|
| `timestamp` | When the prediction was made. |
| `word_count` | Length of the cleaned article in words. |
| `oov_rate` | Share of the words that the model does not know (0 to 1). |
| `fake_probability` | The score of the model (0 to 1). |
| `label` | `real` or `fake`, decided at 0.5. |

The article itself is never written to the log.

## 3. How each file is made

Each file is made by one script. The same information is in `dvc.yaml`, and `dvc.lock` keeps
a fingerprint of every input and output. Script paths are relative to `src/fakenews/`.

| File | Made by | From |
|---|---|---|
| `data/raw/WELFake_Dataset.csv` | `data/ingest.py` | Kaggle download |
| `reports/data_validation.json` | `data/validate.py` | raw data |
| `data/processed/*.parquet` | `data/clean.py` and the rules in `text.py` | raw data |
| `reports/figures/eda_*.png` | `analysis/eda.py` | cleaned data |
| `models/model.joblib`, `models/metadata.json` | `models/train.py` | training and validation data |
| `reports/feature_ablation.json` | `analysis/ablation.py` | training and validation data |
| `data/external/*.parquet` | `data/external.py` | Hugging Face downloads |
| `reports/evaluation.json` and its figures | `models/evaluate.py` | model, all splits, external sets |
| `reports/drift_*.json` | `monitoring/drift.py` | model, validation data, the batch to check |
| `logs/predictions.jsonl` | `serving/api.py` | live requests |

**From raw rows to training rows**

| Step | Rows left | Rows removed |
|---|---|---|
| Raw data | 72,134 | |
| Drop rows without text | 72,095 | 39 |
| Remove source artefacts, drop texts under 200 characters | 69,160 | 2,935 |
| Drop duplicates | 60,836 | 8,324 |

After cleaning, 43.8% of the articles are fake. Each article goes to training (70%),
validation (15%) or test (15%) according to a hash of its text. Because of this, an article
stays in the same set when the cleaning rules or the data change.

## 4. What we assume and what is missing

- **The label direction.** The dataset page says `0 = fake`, but the data show the opposite:
  the "(Reuters)" tag appears in 60.7% of label 0 and in 0.04% of label 1. We use `0 = real`,
  and `validate.py` checks this on every run.
- **Labels describe publishers.** A true article from an unreliable site is labelled fake.
  This cannot be fixed with this data, so the external tests use fact-checker labels.
- **The text reveals the publisher.** Tags, credits and similar strings are removed by the
  rules in `text.py`. The rules are written by hand and are not complete.
- **Short texts.** Texts under 200 characters are comments or fragments. 89% of them are
  labelled fake, so keeping them would teach the model that short means fake.
- **Other languages.** About 470 cleaned articles (0.8%) are not in English and 98% of them
  are labelled fake. They are not filtered in this version.
- **Near-duplicates.** 3.3% of the test articles have a near-twin in the training data.
  Removing them changes the accuracy from 0.944 to 0.943.
- **Missing fields.** The data have no date, no publisher, no author and no topic. Therefore
  performance over time cannot be measured, and publishers can only be recognised when they
  leave a mark in the text (Reuters, The New York Times, Breitbart).

## References

- Shu, K., Mahudeswaran, D., Wang, S., Lee, D. and Liu, H. (2020) 'FakeNewsNet: A data repository with news content, social context, and spatiotemporal information for studying fake news on social media', *Big Data*, 8(3), pp. 171-188.
- Su, J., Zhuo, T.Y., Mansurov, J., Wang, D. and Nakov, P. (2023) 'Fake news detectors are biased against texts generated by large language models', *arXiv preprint* arXiv:2309.08674.
- Verma, P.K., Agrawal, P., Amorim, I. and Prodan, R. (2021) 'WELFake: Word embedding over linguistic features for fake news detection', *IEEE Transactions on Computational Social Systems*, 8(4), pp. 881-893.
- Xu, C. and Kechadi, M-T. (2024) 'An enhanced fake news detection system with fuzzy deep learning', *IEEE Access*, 12, pp. 88006-88021.
