# SpamShield — model evaluation report

## Outcome

The selected model is **Logistic Regression with TF-IDF word and two-word features**. It was selected using validation data and then evaluated on **1,032 held-out messages**.

| Metric | Held-out result | Meaning |
| --- | ---: | --- |
| Accuracy | 98.7403% | 1,019 of 1,032 messages classified correctly. |
| Spam precision | 95.2756% | 121 of 127 messages flagged as spam were labelled spam. |
| Spam recall | 94.5313% | 121 of 128 actual spam messages were detected. |
| Spam F1 | 94.9020% | Harmonic mean of spam precision and recall. |
| Average precision | 98.4252% | Summary of the precision-recall ranking across thresholds. |

These results describe the supplied SMS dataset. Model output scores have not been independently calibrated, and the experiment does not establish performance on unrelated or future traffic.

## Confusion matrix

Rows show the true label. Columns show the prediction.

| Actual label | Predicted normal / ham | Predicted spam | Total |
| --- | ---: | ---: | ---: |
| Normal / ham | 898 | 6 | 904 |
| Spam | 7 | 121 | 128 |
| Total | 905 | 127 | 1,032 |

Six normal messages were incorrectly flagged, and seven spam messages were missed. These error counts are more informative than accuracy alone for an imbalanced spam dataset.

An always-normal classifier on this same test set would have achieved **87.5969% accuracy**, but **0% spam recall and F1**. The trained model substantially improves spam detection over that baseline.

## Data preparation

| Audit item | Count |
| --- | ---: |
| Original messages | 5,572 |
| Original normal / ham messages | 4,825 |
| Original spam messages | 747 |
| Rows with trailing text fragments restored | 50 |
| Normalized duplicate messages removed | 415 |
| Rows removed for conflicting labels | 0 |
| Rows removed for invalid labels | 0 |
| Rows removed for empty messages | 0 |
| Final unique messages | 5,157 |
| Final normal / ham messages | 4,515 |
| Final spam messages | 642 |

The source file required Latin-1 decoding. Nonempty fields in trailing `Unnamed` columns were appended to their corresponding messages with commas. Unicode NFKC normalization and whitespace collapsing were applied consistently before fitting and prediction. Deduplication also ignored letter case. This accounts for the difference between 415 normalized duplicates and the earlier count of 403 exact duplicates in the two main columns.

Source SHA-256:

```text
440e6ea9fa825578abfdd7b7932ef8393d72ef86c0c33f64676705ce40b1dfc2
```

The original CSV, cleaned messages, row-level split manifest and held-out message predictions are excluded from this public repository. The checksum identifies the local source used for this experiment. Aggregate audit counts remain in [reports/metrics.json](reports/metrics.json), and [data/DATASET.md](data/DATASET.md) explains how to supply a local training dataset.

## Experimental design

The cleaned data was split with stratification and random seed 42 into 3,093 training messages, 1,032 validation messages and 1,032 test messages, approximately 60% / 20% / 20%.

Three predefined candidates were fitted on the training portion. Each had its own TF-IDF vectorizer inside a scikit-learn pipeline, so neither the validation nor the test data influenced that candidate's learned vocabulary or inverse document frequencies.

The shared TF-IDF configuration used lowercase text, Unicode accent stripping, word unigrams and bigrams, sublinear term frequency, a minimum document frequency of 1 and no stopword removal. This keeps setup lightweight and allows the model to learn useful short phrases.

The fixed classifier settings were:

| Candidate | Settings |
| --- | --- |
| Multinomial Naive Bayes | `alpha=0.5` |
| Complement Naive Bayes | `alpha=0.5` |
| Logistic Regression | `C=4.0`, `class_weight="balanced"`, `solver="liblinear"`, `max_iter=2000`, `random_state=42` |

## Candidate comparison on validation data

These scores were used to select the model. They are **validation scores**, separate from the final test results above.

| Candidate | Accuracy | Spam precision | Spam recall | Spam F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 98.4496% | 92.4812% | 95.3488% | **93.8931%** |
| Complement Naive Bayes | 98.4496% | 97.4790% | 89.9225% | 93.5484% |
| Multinomial Naive Bayes | 95.8333% | 100.0000% | 66.6667% | 80.0000% |

Selection used the highest spam F1, with spam precision as the tie-breaker. Logistic Regression had the highest validation F1. Complement Naive Bayes had higher precision but missed more spam. The Multinomial model's perfect validation precision came with low recall, illustrating why one metric alone can be misleading.

The selected pipeline was then refitted on the combined 4,125 training and validation messages and evaluated once on the test set. Parameters and the 0.50 threshold were not adjusted using test results. The shipped model is this refitted model, with the test messages still excluded from fitting.

## Reproducibility and interpretation

Training used Python 3.12.16, Pandas 2.2.3, NumPy 2.3.5, scikit-learn 1.8.0 and joblib 1.5.3. `requirements.txt` pins the dependencies used for the model and app. `train.py` implements the same data preparation, selection and reporting process, with aggregate EDA export added. Exact reproduction requires the original local CSV matching the checksum above; training on another source produces different results. Exact values, parameters and environment metadata are in [reports/metrics.json](reports/metrics.json).

The published model and evaluation JSON are unchanged from this experiment. [reports/eda_aggregates.json](reports/eda_aggregates.json) contains summaries of all 5,157 cleaned messages: class counts, length statistics, shared histogram bins and four frequent-word variants. Word tables retain at most 30 terms per class that appear in at least 10 messages of that class. These display-only summaries do not affect fitting, predictions or the exact feature explanations. Individual training messages are not browsable in the app.

The test suite verifies training splits and test-only vocabulary exclusion on synthetic data in a temporary directory. Separate original fictional cases pin the shipped model's predictions. These checks exercise implementation behavior without republishing evaluation messages; the public repository alone cannot independently reconstruct the original held-out results without the source CSV.

The model is useful as an educational SMS spam classifier. The evaluation has practical limits:

- It uses one random held-out split within the same dataset, rather than independent modern traffic.
- Exact normalized duplicates are removed, but closely related message templates may remain.
- The spam class is relatively small: 128 test messages. The percentages are point estimates from that sample.
- Spam/ham labels do not identify specific scams or establish that a message, link or sender is safe.
- Raw classifier probabilities are displayed as model scores; calibration has not been measured.

## References

- [scikit-learn: Common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- [scikit-learn: Model persistence and environment compatibility](https://scikit-learn.org/stable/model_persistence.html)
- [Streamlit: Command-line installation and launch](https://docs.streamlit.io/get-started/installation/command-line)
- [Streamlit: App testing](https://docs.streamlit.io/develop/api-reference/app-testing)
