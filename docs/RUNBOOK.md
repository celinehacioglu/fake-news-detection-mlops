# Runbook

How to run, retrain, release and monitor the system, and what to do when something breaks.
Written for someone who has not worked on the project before. Last reviewed: 2026-12-05.

**Owner and contact.** Repository maintainer,
[@celinehacioglu](https://github.com/celinehacioglu). Questions and incidents: open an issue
in the repository.

## 1. Environment

| | |
|---|---|
| Python | 3.12 (training used 3.12.15) |
| Packages | Exact versions in `requirements.txt`; scikit-learn 1.9.1 |
| Developed on | macOS 26, Apple Silicon, 36 GB RAM |
| Also verified on | Linux (`python:3.12-slim` containers and the GitHub Actions runner) |
| Resources | The full pipeline takes about 10 minutes on a laptop and needs about 6 GB of free memory and 2 GB of disk |
| Network | Needed once for the downloads from zenodo.org and huggingface.co |

Set up a fresh machine:

```bash
git clone https://github.com/celinehacioglu/fake-news-detection-mlops.git
cd fake-news-detection-mlops
python3.12 -m venv .venv && source .venv/bin/activate
make install
make test
```

To change a dependency, edit `pyproject.toml` and regenerate the lock file with the command
shown in the first lines of `requirements.txt`. Commit both files together.

**What a rerun reproduces.** On a fresh clone, `make pipeline` rebuilds every report and
figure byte for byte (checked on 2026-12-03). `dvc.lock` still changes after such a run:
`models/metadata.json` records the time and the MLflow run of each training, and the model
files contain a memory address written by scikit-learn, so their hashes differ between runs
although the models are numerically identical.

## 2. Retrain and release

Retrain when the data change, when the code of a pipeline stage changes, or when the drift
monitor raises an alarm and newly labelled data are available.

1. **Point to the data.** For a new version of the corpus, set `data.url` and `data.md5` in
   `params.yaml`, and `validation.expected_rows` to the new size. The data window is whatever
   that file covers; the current one covers roughly 2015 to 2018.
2. **Run the pipeline.** `make pipeline`. Only stages affected by the change run again.
3. **Automatic checks.** The run stops by itself if
   - a download does not match its checksum (`ingest`, `external`),
   - the schema, size, class balance or label direction is wrong (`validate`),
   - the best model scores below `train.quality_gate.min_score` on the validation split
     (`train`). In that case no model is written and nothing is registered.
4. **Review before approving.** Compare `reports/evaluation.json` with the committed version
   (`git diff reports/` or `dvc metrics diff`). Approve only if
   - test accuracy is not lower than the previous release by more than the spread between
     cross-validation folds,
   - the results by publisher have not become more uneven,
   - `reports/drift_test.json` says `stable` and `reports/drift_gossipcop.json` says `drift`.
     These two files prove the monitor on data with a known answer.
5. **Record the release.** Update `MODEL_CARD.md` and `CHANGELOG.md` with the new figures and
   the reason for the change. Commit them together with `params.yaml`, `dvc.lock` and
   `reports/`. Tag the commit: `git tag v1.1.0 && git push --tags`.
6. **Ship.** `make docker` rebuilds the API image with the new model.

Training registers the model in MLflow as a new version of `fake-news-classifier` and moves
the alias `production` to it. `make mlflow` shows every run; the released one carries the tag
`released = true`, its test metrics, the evaluation report and a pointer to the model card.

**Roll back.** Check out the previous tag and run `dvc checkout` if the cache still holds
that model, otherwise `make pipeline`. Then rebuild the image.

## 3. Monitoring and alerts

| What | Where | Alert when |
|---|---|---|
| Service is up | `GET /health`; Docker health check every 30 seconds | No answer: Docker marks the container unhealthy |
| Which model is live | `GET /model-info` | – |
| Inputs and outputs of every prediction (three signals, never the text) | `logs/predictions.jsonl` | – |
| Data drift | `make drift` writes `reports/drift_predictions.json` | PSI above 0.2 on any signal: status `drift` |

The three signals are the article length, the share of words unknown to the model and the
predicted probability. The reference is the validation split. With fewer than 100 logged
predictions the status is `insufficient_data` and no verdict is given.

Run `make drift` on a schedule, for example daily with cron. To see the monitor work end to
end, start the service, run `make simulate` (it sends 300 celebrity news articles to the API)
and then `make drift`.

**When the alarm fires.**

1. Treat the scores as unreliable for the affected traffic. Tell the reviewers.
2. Look at the report: a high `oov_rate` means new vocabulary or another language; a shift in
   `fake_probability` alone means the mix of content changed.
3. Label a sample of the recent articles and evaluate the model on it.
4. If accuracy has dropped, retrain with data from the new domain (section 2). If it has not,
   record the finding in the changelog and consider a new reference.

## 4. Known failures

| Symptom | Likely cause | Fix |
|---|---|---|
| `Checksum mismatch for ...` | The source file changed, or the download was cut off | Run again. If it persists, inspect the new file. Update the checksum in `params.yaml` only after deciding to adopt the new data; that is a data change and needs a retrain and a changelog entry |
| Download fails with a network error | zenodo.org or huggingface.co is unreachable | Retry later. Verified files are kept under `data/` and are not downloaded twice |
| `SchemaError` or `Expected ... rows` in `validate` | The corpus has new columns or a different size | Inspect the file. Adjust `validation` in `params.yaml` deliberately, never to silence the check |
| `Label semantics look inverted` | The label direction flipped in a new data version | Do not train. Fix the label mapping first |
| `Quality gate failed` | The data or the code change made the model worse | No model was released; the previous version stays in the registry. Investigate the change |
| The API does not start: `FileNotFoundError: models/model.joblib` | The pipeline has not been run on this machine, or the image was built before training | `make pipeline`, then start or rebuild |
| `InconsistentVersionWarning` or an error while loading the model | scikit-learn differs from the version used for training (`models/metadata.json`, `environment`) | Install from `requirements.txt`, or retrain in the new environment |
| `/predict` answers 422 "Article too short" | The text has fewer than 20 words after cleaning | Expected behaviour; the model is unreliable on very short text |
| Drift status `insufficient_data` | Fewer than `monitoring.min_rows` predictions in the log | Wait for more traffic |
| `make mlflow` shows no runs | The UI was started without the SQLite backend | Use `make mlflow`, which passes `--backend-store-uri sqlite:///mlflow.db` |
| `docker compose up` fails on the `ui` service | The API container is not healthy yet or failed to start | `docker compose logs api` |
| GitHub Actions fails on `ruff format --check` | Code was committed without formatting | `ruff format .` and commit |

## 5. Keeping the documents alive

`README.md`, `MODEL_CARD.md`, `docs/DATA.md`, this runbook and `CHANGELOG.md` are part of the
release. Change them in the same commit as the code or data they describe, and update the
"last reviewed" date when you have checked a document against the system.
