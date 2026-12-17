# Runbook

This page explains how to run, retrain and monitor the system, and what to do when something
goes wrong. It is written for someone who is new to the project. Last reviewed: 2026-12-18.

Owner: [@celinehacioglu](https://github.com/celinehacioglu). For questions, open an issue in
the repository.

## 1. Set up

You need Python 3.12. The exact package versions are in `requirements.txt`. The full pipeline
takes about 10 minutes on a laptop and needs an internet connection once, for the downloads.

```bash
git clone https://github.com/celinehacioglu/fake-news-detection-mlops.git
cd fake-news-detection-mlops
python3.12 -m venv .venv && source .venv/bin/activate
make install
make test
```

## 2. Run

```bash
make pipeline   # download, clean, train and evaluate
make serve      # start the API at http://localhost:8000
make ui         # start the web interface at http://localhost:8501
make drift      # check the prediction log for drift
```

`make pipeline` only reruns the stages that are affected by a change. On a fresh copy of the
project it rebuilds the same reports and figures.

## 3. Retrain and release

Retrain when the data change, when the code of a stage changes, or when the drift monitor
raises an alarm and new labelled data are available.

1. **Point to the new data.** Change `data.url`, `data.md5` and `validation.expected_rows` in
   `params.yaml`.
2. **Run** `make pipeline`.
3. **The pipeline stops by itself** if a checksum is wrong, if the data do not look as
   expected, or if the best model scores below 0.90 on the validation data. In that case no
   model is released.
4. **Check the results.** Compare `reports/evaluation.json` with the previous version
   (`git diff reports/`). The test accuracy should not be clearly lower, and the results by
   publisher should not be more uneven.
5. **Record the release.** Update `MODEL_CARD.md` and `CHANGELOG.md`, commit them together
   with `params.yaml`, `dvc.lock` and `reports/`, and tag the commit.
6. **Ship.** `make docker` rebuilds the API with the new model.

Each training registers a new version in MLflow and moves the alias `production` to it.
`make mlflow` shows all runs. To go back, check out the previous tag and run the pipeline
again.

## 4. Monitoring

| What | Where to look |
|---|---|
| Is the service up? | `GET /health` |
| Which model is live? | `GET /model-info` |
| What was predicted? | `logs/predictions.jsonl` (three numbers per request, never the text) |
| Has the incoming news changed? | `make drift` writes `reports/drift_predictions.json` |

The monitor compares three numbers with the validation data: the length of the article, the
share of unknown words and the score. If the PSI of any of them is above 0.2, the status is
`drift`. With fewer than 100 predictions it gives no verdict.

**When the alarm fires**

1. Tell the reviewers that the scores are not reliable for the new articles.
2. Look at the report. A high `oov_rate` means new vocabulary or another language.
3. Label a sample of the recent articles and test the model on it.
4. If the accuracy has dropped, retrain with data from the new source (section 3).

## 5. Common problems

| Message | Cause | What to do |
|---|---|---|
| `Checksum mismatch` | The source file changed or the download was cut off | Run again. Change the checksum only if you decide to use the new data |
| Download fails | kaggle.com or huggingface.co cannot be reached | Try again later |
| `SchemaError` or `Expected ... rows` | The data have new columns or a different size | Look at the file before changing `params.yaml` |
| `Label semantics look inverted` | The labels are the other way round in the new data | Do not train. Fix the labels first |
| `Quality gate failed` | The change made the model worse | Nothing was released. Find out what changed |
| `FileNotFoundError: models/model.joblib` | The pipeline has not been run yet | `make pipeline` |
| `InconsistentVersionWarning` | scikit-learn is not the version used for training | `make install` |
| `/predict` answers 422 | The text has fewer than 20 words | This is expected |
| Drift status `insufficient_data` | Fewer than 100 predictions in the log | Wait for more requests |
