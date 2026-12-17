# Changelog

This changelog was written to make the commits in this repository easier to read. It lists
the main changes to the project, newest first. Where a change moved the score, the validation
F1 of the released model type (logistic regression) is given.

## December 2026

- **18 Dec** Comments and documents shortened; one unused figure removed. No effect on the model.
- **18 Dec** Tests reduced to 33 and the traffic replay tool removed. No effect on the model.
- **18 Dec** All figures use one shared style (`src/fakenews/plotting.py`). Numbers unchanged.
- **17 Dec** The dataset is downloaded from Kaggle. Same file and checksum as before.
- **6 Dec** Release v1.0.0.
- **5 Dec** Drift monitor and runbook added. Test split stable, GossipCop flagged as drift.
- **4 Dec** API and web interface added. They use the same cleaning rules as training.
- **3 Dec** DVC pipeline, model card, data documentation and CI added.
- **3 Dec** Feature ablation added: 0.936 as configured, 0.920 with single words only.
- **3 Dec** Evaluation extended: test accuracy 0.944 (95% CI 0.940 to 0.949),
  cross-validation 0.945 ± 0.002.
- **3 Dec** External test sets added: ROC-AUC 0.640 on GossipCop and 0.592 on LIAR2.
- **2 Dec** Dependencies pinned in `requirements.txt`.
- **2 Dec** Quality gate added: a model below validation F1 0.90 is not released.
- **2 Dec** Hyperparameter search added. Scores within 0.002 count as a tie and the tie goes
  to logistic regression.
- **2 Dec** Split by a hash of each article instead of a random shuffle, so an article keeps
  its set when the rules or the data change.
- **2 Dec** More cleaning rules (tweet residue, author footers): F1 0.9389 → 0.9363.
- **1 Dec** Cleaning rules for author footers and link fragments: F1 0.9444 → 0.9389.
- **1 Dec** Cleaning stage added: 72,134 → 60,836 articles, F1 0.9595 on raw text → 0.9444.

## November 2026

- **30 Nov** Validation of the raw data, including the direction of the labels.
- **30 Nov** Ingestion with checksum verification.

## Tried and not adopted

- Warning on single requests with many unknown words: only 34% of GossipCop articles would be
  caught, so drift is checked per batch instead.
- A larger C for the linear SVM: no gain (0.9377 against 0.9378).
