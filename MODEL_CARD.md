# Model card: fake-news-classifier

A text classifier that scores English news articles by how closely their wording resembles
the unreliable sources in its training data. The card follows the structure proposed by
Mitchell et al. (2019).

| | |
|---|---|
| Version | 0.1.0 (development) |
| Model | TF-IDF features (words and two-word phrases, 100,000 terms) with logistic regression (C = 100) |
| Registry | MLflow model `fake-news-classifier`, alias `production`. The run that produced it is recorded in `models/metadata.json` (`mlflow.run_id`); that run carries the test metrics, the evaluation report and a pointer back to this card |
| Training data | WELFake after cleaning: 42,868 articles |
| Versions | Code: the commit recorded in `models/metadata.json`. Data and model: hashes in `dvc.lock`. Libraries: `requirements.txt` |
| Owner | Repository maintainer, [@celinehacioglu](https://github.com/celinehacioglu) |
| Last reviewed | 2026-12-05 |

## Intended use

**Primary use.** Triage for a fact-checking or content-review team: rank incoming articles so
that reviewers read the most suspicious ones first, and show which words drove each score.

**Intended users.** Reviewers and analysts who make the final judgement themselves.

**Out of scope.**

- Deciding on its own whether an article is true, or removing or labelling content without
  human review.
- Texts under 20 words, single claims, headlines and social media posts.
  The API rejects very short texts.
- Languages other than English, and topics far from the training data (see Limitations).

## Training data

- **Source.** WELFake (Verma et al., 2021), CC BY 4.0: 72,134 articles merged from four
  public datasets (Kaggle fake news, McIntire, Reuters/ISOT and BuzzFeed Political).
- **Time range.** The corpus has no date field. Its components were collected around the 2016
  US election, roughly 2015 to 2018, and are dominated by US politics.
- **Labels.** Assigned per publisher, not per article: everything from a source judged
  unreliable counts as fake. `0 = real`, `1 = fake`. The dataset card states the opposite; the
  pipeline verifies the direction on every run.
- **Preprocessing.** Source artefacts are removed (agency tags, publisher names in titles,
  image credits, links, handles, embedded-tweet residue), texts under 200 characters are
  dropped, and duplicates are dropped before splitting. 60,836 articles remain:
  42,868 for training, 8,840 for model selection and 9,128 for the final test.
  Details are in [docs/DATA.md](docs/DATA.md).

## Performance

All figures use the decision threshold 0.5. Ranges in brackets are 95% bootstrap confidence
intervals.

| Evaluation data | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Held-out test split** (9,128 articles) | **0.944** (0.940 to 0.949) | 0.937 (0.931 to 0.942) | 0.986 (0.984 to 0.988) |
| 5-fold cross-validation over the whole corpus, mean ± sd | 0.945 ± 0.002 | 0.938 ± 0.002 | 0.988 ± 0.001 |
| Baseline: always predict the majority class | 0.559 | – | 0.500 |
| Baseline: "contains *(Reuters)* means real", raw text | 0.776 | 0.797 | – |
| Same model trained and tested on raw text, artefacts left in | 0.966 | 0.961 | 0.995 |
| Published benchmark: the WELFake authors' own model | 0.967 | – | – |
| **GossipCop**, celebrity news (10,797 articles) | 0.513 (0.504 to 0.523) | 0.511 | 0.640 (0.630 to 0.651) |
| GossipCop baseline: majority class | 0.677 | – | 0.500 |
| **LIAR2**, short political claims (2,296 statements) | 0.581 (0.561 to 0.602) | 0.697 | 0.592 (0.570 to 0.616) |
| LIAR2 baseline: majority class | 0.576 | – | 0.500 |

The published benchmark (Verma et al., 2021) was measured on the raw corpus with the authors'
own split. It is comparable with the raw-text row above, not with the cleaned-text result.

**Results by segment (test split).**

| Segment | Articles | Accuracy |
|---|---|---|
| Real news from Reuters | 3,054 | 0.990 |
| Real news from The New York Times | 931 | 0.987 |
| Real news from Breitbart | 366 | 0.784 |
| Real news from other publishers | 750 | 0.825 |
| Fake news, all sources | 4,027 | 0.936 |
| Articles under 150 words | 1,284 | 0.961 |
| Articles of 150 to 500 words | 4,317 | 0.943 |
| Articles over 500 words | 3,527 | 0.940 |

**As a triage tool.** 44% of the test articles are fake. Of the 1,826
articles with the highest scores (the top 20%), 99.8% are fake. Reading the top
40% finds 87% of all fake articles, where a perfect ranking would find
91% and reading in random order 40%.

**Uncertainty.** The bootstrap interval reflects the size of the test split only. Retraining on
five different partitions of the corpus moves accuracy between 0.944 and
0.947, so differences of a few tenths of a point between models are noise. The model
type and its setting were chosen once, on the validation split, and kept for all five runs.

**Robustness to near-duplicates.** 299 test articles (3.3%) share a title, an
opening or an ending with a training article. Without them accuracy is 0.943
instead of 0.944.

## Limitations

- **What the model cannot see.** Facts, sources, images, dates, authors, links or anything
  else outside the words of the article. It weighs words; it does not check claims.
- **It learns style, not truth.** Its most confident mistakes are genuine articles with
  tabloid-style headlines or opinionated wording, and fake-labelled articles written like a
  wire report (`reports/evaluation.json`, `confident_errors`). The strongest indicators of
  real news are reporting verbs and weekdays ("said", "Tuesday"); the strongest indicators of
  fake news are words such as "breaking" and "watch".
- **It does not transfer to other domains.** On celebrity news its accuracy (0.513) is
  below the majority baseline (0.677), and on short political claims its ranking is
  close to chance (ROC-AUC 0.592).
- **Its scores are not calibrated elsewhere.** On GossipCop the average predicted probability
  of fake is 0.66, while 32% of the articles are fake.
- **Publisher-level labels.** The model is rewarded for recognising a publisher's house style.
  A true article from an unreliable source counts as fake in the data, and the reverse.
- **Shortcuts remain.** Cleaning removes strings that identify a publisher by their format
  (datelines, credits, title suffixes). It does not touch words inside sentences, so outlet
  names still leak: after cleaning, the word "Reuters" occurs in 14.8% of
  real and 1.6% of fake articles, and "reuters" and "breitbart" are among
  the 20 strongest indicators of real news. A fake article that names Breitbart is pulled
  towards "real". The external tests show how much of the signal is specific to this corpus.
- **Language.** About 470 of the cleaned articles (0.8%) are not in
  English, and 98% of those are labelled fake. To the model, a text in
  another language therefore looks fake. Such text is out of scope.
- **Vocabulary ages.** The training data end around 2018. New names and events are unknown to
  the model.
  The share of unknown words is one of the monitored signals.

## Ethical considerations

- **Who is affected.** Publishers and authors whose genuine articles are flagged, and readers
  who are shown fake articles that pass.
- **Errors are uneven.** Genuine articles from Breitbart and from smaller publishers are
  flagged in 21.6% and 17.5% of cases, against
  1.0% for agency reports. Acting on the score without review would penalise
  outlets for their style or political leaning rather than for their accuracy.
- **Possible misuse.** Automated removal of content, or presenting the score as a verdict on
  truth. A writer can also evade the model by imitating agency style.
- **Mitigations.** Human review is part of the intended use. The weight of every term in the
  model can be inspected (`reports/evaluation.json`, `top_terms`).
  Every prediction is returned with the words that drove it. The interface says "likely" and
  lists the limits. Very short texts are rejected.
  The drift monitor flags data the model was not built for.

## What would change this assessment

- Labelled articles from the deployment domain: the model must be re-evaluated on them before
  it is used there.
- A drift alarm (PSI above 0.2 on any monitored signal): scores should not be relied on until
  the model has been re-evaluated.
- Article-level labels from fact-checkers, in place of publisher-level labels, would allow a
  test of truthfulness rather than style.

## References

- Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E.,
  Raji, I.D. and Gebru, T. (2019) 'Model cards for model reporting', *Proceedings of the
  Conference on Fairness, Accountability, and Transparency (FAT\* '19)*, pp. 220-229.
- Verma, P.K., Agrawal, P., Amorim, I. and Prodan, R. (2021) 'WELFake: Word embedding over
  linguistic features for fake news detection', *IEEE Transactions on Computational Social
  Systems*, 8(4), pp. 881-893.
