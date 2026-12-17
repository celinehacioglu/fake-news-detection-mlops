# Model card: fake-news-classifier

This card explains what the model is for, how well it works and where it fails. It follows
the structure of Mitchell et al. (2019). Last reviewed: 2026-12-18.

## The model in short

- **What it does.** It gives an English news article a score between 0 and 1. A high score
  means the wording looks like the unreliable sources in the training data.
- **How it works.** TF-IDF features (words and two-word phrases, 100,000 terms) with logistic
  regression (C = 100).
- **Training data.** WELFake after cleaning: 42,868 articles for training.
- **Version.** 1.0.0. In MLflow it is the model `fake-news-classifier` with the alias
  `production`. The exact run is recorded in `models/metadata.json`.
- **Owner.** [@celinehacioglu](https://github.com/celinehacioglu)

## What it is for

The model helps a review team decide which articles to read first. It ranks the articles and
shows the words behind each score. A person always makes the final decision.

It should not be used:

- to decide on its own whether an article is true, or to remove content automatically,
- on very short texts (the API rejects texts under 20 words), headlines or social media posts,
- on languages other than English, or on topics far from US politics.

## Training data

- **Source.** WELFake (Verma et al., 2021), CC BY 4.0, 72,134 articles from four public
  datasets. Most of it is US political news from about 2015 to 2018.
- **Labels.** `0 = real`, `1 = fake`. A label describes the publisher, not the single article.
- **Cleaning.** Strings that reveal the publisher are removed, texts under 200 characters and
  duplicates are dropped. 60,836 articles remain: 42,868 for training, 8,840 for validation
  and 9,128 for the test. Details are in [docs/DATA.md](docs/DATA.md).

## How well it works

Ranges in brackets are 95% confidence intervals.

| Data | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Test split** (9,128 articles) | **0.944** (0.940 to 0.949) | 0.937 | 0.986 |
| 5-fold cross-validation | 0.945 ± 0.002 | 0.938 | 0.988 |
| Always answering the majority class | 0.559 | – | 0.500 |
| Rule: "contains *(Reuters)* means real" | 0.776 | 0.797 | – |
| Same model on raw text, artefacts left in | 0.966 | 0.961 | 0.995 |
| **GossipCop**, celebrity news (10,797 articles) | 0.513 | 0.511 | 0.640 |
| GossipCop, majority class | 0.677 | – | 0.500 |
| **LIAR2**, short political claims (2,296) | 0.581 | 0.697 | 0.592 |
| LIAR2, majority class | 0.576 | – | 0.500 |

**By publisher and length (test split).**

| Group | Articles | Accuracy |
|---|---|---|
| Real news from Reuters | 3,054 | 0.990 |
| Real news from The New York Times | 931 | 0.987 |
| Real news from Breitbart | 366 | 0.784 |
| Real news from other publishers | 750 | 0.825 |
| Fake news, all sources | 4,027 | 0.936 |
| Articles under 150 words | 1,284 | 0.961 |
| Articles of 150 to 500 words | 4,317 | 0.943 |
| Articles over 500 words | 3,527 | 0.940 |

**As a ranking tool.** 44% of the test articles are fake. Among the 20% with the highest
scores, 99.8% are fake. Reading the top 40% finds 87% of all fake articles; reading in random
order would find 40%.

**Near-duplicates.** 299 test articles (3.3%) share a title, an opening or an ending with a
training article. Without them the accuracy is 0.943 instead of 0.944.

## Where it fails

- **It learns style, not truth.** The model only sees words. Its strongest signs of real news
  are words like "said" and the days of the week; its strongest signs of fake news are words
  like "breaking" and "watch".
- **It does not work on other kinds of news.** On celebrity news the accuracy (0.513) is below
  the majority baseline (0.677). On short political claims it is close to chance.
- **The scores are not calibrated.** On GossipCop the average score is 0.66 although only 32%
  of the articles are fake.
- **Publisher names still help it.** After cleaning, the word "Reuters" still appears in 14.8%
  of real and 1.6% of fake articles, and "breitbart" is among the 20 strongest signs of real
  news.
- **Other languages look fake.** About 470 articles (0.8%) are not in English, and 98% of
  them are labelled fake.
- **The vocabulary gets old.** The data end around 2018, so new names and events are unknown.

## Ethics

- **Errors are not equal.** Real articles from Breitbart and from smaller publishers are
  marked as fake in 21.6% and 17.5% of cases, against 1.0% for agency reports. Acting on the
  score without review would punish publishers for their style.
- **Possible misuse.** Removing content automatically, or showing the score as a verdict on
  truth.
- **What is done about it.** A person reviews every flagged article. Every score comes with
  the words behind it. The interface says "likely" and lists the limits. The drift monitor
  warns when the incoming news is different from the training data.

## When to check the model again

- When labelled articles from a new kind of source are available.
- When the drift monitor raises an alarm (PSI above 0.2).
- When labels for single articles from fact-checkers become available.

## References

- Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E.,
  Raji, I.D. and Gebru, T. (2019) 'Model cards for model reporting', *Proceedings of the
  Conference on Fairness, Accountability, and Transparency (FAT\* '19)*, pp. 220-229.
- Verma, P.K., Agrawal, P., Amorim, I. and Prodan, R. (2021) 'WELFake: Word embedding over
  linguistic features for fake news detection', *IEEE Transactions on Computational Social
  Systems*, 8(4), pp. 881-893.
