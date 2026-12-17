# Changelog

One line per change to the data, the features, the model or the way the system is run:
what changed, why, and what it did to the metric. Newest first. Validation F1 refers to the
released model type (logistic regression) on the validation split.

| Date | Area | Change | Why | Effect |
|---|---|---|---|---|
| 2026-12-18 | Reports | All figures share one style from `src/fakenews/plotting.py`: value labels, a common axis for the two top-term panels, row percentages in the confusion matrix | The figures should read as one set and be comparable at a glance | None: `reports/evaluation.json` is unchanged, only the images differ |
| 2026-12-17 | Data | The corpus is downloaded from Kaggle instead of the authors' Zenodo record; the CSV is extracted from Kaggle's zip archive | Kaggle is the source named for the dataset; no account or token is needed | None: the file has the same MD5 checksum, so every later stage is unchanged |
| 2026-12-06 | Release | **v1.0.0**: first tagged release | Every reported figure must be traceable to one commit | The figures in the README, the model card and the report come from this tag |
| 2026-12-05 | Operations | Runbook: retraining, release checks, alerts, known failures | Someone else must be able to run and retrain the system | – |
| 2026-12-05 | Operations | Drift monitor reads the API's prediction log; the reference is the validation split; a replay tool simulates traffic | Closes the loop from serving to monitoring. Predictions on the training data are over-confident and make a poor reference | No effect on the model. Monitor verified: test split stable (highest PSI 0.002), GossipCop drift (highest PSI 1.980) |
| 2026-12-04 | Serving | API and web interface. The API applies the same cleaning rules as training and returns the terms behind each score | No difference between training and serving inputs; every score can be explained | A "(Reuters)" tag in a request does not change the prediction (covered by a test) |
| 2026-12-03 | Operations | DVC pipeline, model card, data documentation, continuous integration | Reproducible runs; documentation versioned with the code; checks on every push | – |
| 2026-12-03 | Features | Feature ablation as a pipeline stage | Evidence for the TF-IDF settings | Validation F1 0.936 as configured; 0.920 with single words only; 0.931 without sublinear scaling |
| 2026-12-03 | Evaluation | Confidence intervals, 5-fold cross-validation, results by publisher and article length, near-duplicate check, review-coverage curve | Report ranges and segments instead of a single number | Test accuracy 0.944 (95% CI 0.940 to 0.949); cross-validation 0.945 ± 0.002 |
| 2026-12-03 | Data | External test sets GossipCop and LIAR2, pinned by revision and checksum, overlaps with the training data removed | Test generalisation on sources the model has never seen | ROC-AUC 0.986 on the test split, 0.640 on GossipCop, 0.592 on LIAR2 |
| 2026-12-02 | Operations | Dependencies pinned in `requirements.txt`; Python 3.12 | The model must be loaded with the library versions it was trained with | – |
| 2026-12-02 | Model | Quality gate (validation F1 of at least 0.90). The released run is tagged in MLflow and its registry version carries the alias `production` | A failed retrain must not replace a working model; the live version must be traceable | – |
| 2026-12-02 | Model | Hyperparameter search on the validation split, four values per model. Scores within 0.002 count as a tie, and ties go to logistic regression | Settings had been fixed by hand. Differences this small are noise, and logistic regression has exact explanations | Logistic regression: C = 10 → C = 100, validation F1 0.9357 → 0.9363, a difference within noise. The best linear SVM reaches 0.9378, a tie under the 0.002 rule; Naive Bayes 0.8768 |
| 2026-12-02 | Data | Split by a hash of each article's text instead of a random shuffle | Removing three rows in cleaning reshuffled all three sets and moved validation F1 by more than a point | An article now keeps its set when rules or data change, so results stay comparable. Figures before and after this change are not comparable |
| 2026-12-02 | Features | Cleaning rules for embedded-tweet residue ("pic. twitter."), author footers ending in a colon and "entire story" markers | These terms were among the model's 20 strongest indicators and say nothing about content | Validation F1 0.9389 → 0.9363 |
| 2026-12-01 | Features | Cleaning rules for author footers ("Follow ... on Twitter.") and leftover "https:" fragments | Found among the strongest terms of a first trial model | Validation F1 0.9444 → 0.9389 |
| 2026-12-01 | Data | Cleaning stage: source artefacts removed, texts under 200 characters and duplicates dropped | One rule on the "(Reuters)" tag alone reaches 0.776 accuracy; duplicates leak between the sets | 72,134 → 60,836 rows. Validation F1 0.9595 on raw text → 0.9444 |
| 2026-11-30 | Data | Validation of the raw corpus, including the direction of the labels | The dataset card documents the labels the wrong way round | Prevents inverted metrics |
| 2026-11-30 | Data | Ingestion with checksum verification | The input must be the published file | – |

Effects of the cleaning rules were measured afterwards on one fixed split (the hash split of
2026-12-02), with the released model type and setting, so that the rows can be compared.

## Checked and not adopted

| Date | Idea | Finding |
|---|---|---|
| 2026-12-05 | Warn on single requests whose share of unknown words is unusually high | Only 34% of GossipCop articles exceed the 95th percentile of in-domain data, so most off-domain articles would pass without a warning. Drift is monitored per batch instead |
| 2026-12-02 | Larger regularisation range for the linear SVM (C = 100) | No gain: validation F1 0.9377 against 0.9378 at C = 10, and the solver no longer converges |
