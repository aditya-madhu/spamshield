# Dataset provenance and local training

## What is published

The repository includes the fitted model, evaluation metrics and aggregate dataset analytics. Source messages, cleaned message rows, row-level split membership, held-out message predictions and the original collection README's SMS examples are excluded. The application examples and regression inputs are original fictional prose.

[reports/eda_aggregates.json](../reports/eda_aggregates.json) contains class counts, length summaries and histogram bins, plus up to 30 frequent words per class for each display setting. A word must occur in at least 10 different messages of its class. There are no complete SMS messages, source-row identifiers, phone numbers, email addresses or complete URLs in this aggregate file. Frequent-word suppression is a display/export rule, not a formal privacy guarantee.

The unchanged TF-IDF model retains learned feature strings, including numeric terms and contact-like tokens from training. Omitting record files does **not** make that fitted artifact fully anonymized. The public copy preserves it so inference and exact feature explanations remain consistent with the reported experiment.

## Local source used for the shipped model

The project was trained on a supplied 5,572-row CSV with label column `v1`, message column `v2` and three trailing columns containing occasional fragments. The original file was used without edits before the documented cleaning procedure. It is not distributed here.

Source SHA-256:

```text
440e6ea9fa825578abfdd7b7932ef8393d72ef86c0c33f64676705ce40b1dfc2
```

The loader restored fragments in 50 rows, normalized Unicode and whitespace, and removed 415 case-insensitive exact duplicates. This produced 5,157 messages, comprising 4,515 ham and 642 spam. [MODEL_REPORT.md](../MODEL_REPORT.md) and [metrics.json](../reports/metrics.json) document the preparation and evaluation.

## Related original collection and attribution

The supplied CSV closely matches the **SMS Spam Collection** by **Tiago Almeida and José María Gómez Hidalgo**. The [official UCI dataset record](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) describes 5,574 labelled messages and identifies the dataset license as [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

Citation: Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84).

The collection's original README attributes copyright to Tiago Agostinho de Almeida and José María Gómez Hidalgo, requests acknowledgment of their paper and [project page](http://www.dt.fee.unicamp.br/~tiago/smsspamcollection/), and includes no-warranty and liability disclaimers. The full original terms accompany the [official UCI download](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip). They are linked here instead of redistributing its SMS examples.

The authors' introductory paper is *Contributions to the study of SMS spam filtering: new collection and results*, Almeida, Gómez Hidalgo and Yamakami, ACM DocEng 2011. Its link is available on the UCI record. Dataset attribution and terms apply separately from the application code; this repository claims no new license for the source dataset or endorsement by its authors.

### Provenance comparison

The official original message file was compared with the supplied CSV. After fragment reconstruction and Unicode/whitespace normalization, **4,955 label-and-message records matched exactly**, counted with multiplicity. The supplied file is not a byte-identical copy of the UCI original; its earlier conversion history and remaining differences have not been fully audited.

Original UCI `SMSSpamCollection` SHA-256:

```text
7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d
```

## Supply a local dataset

`train.py` accepts CSVs with either `v1`/`v2` or `label`/`message` columns and `ham`/`spam` labels. UTF-8 and Latin-1 encodings are supported. At least 10 distinct messages in each class are required. The loader repairs trailing `Unnamed:` fragments for the `v1`/`v2` format.

1. Keep a CSV you are authorized to use locally at `data/spam.csv`, or choose another local path.
2. Run `python train.py --data data/spam.csv --seed 42` from the repository root.
3. To preserve the bundled model, add `--output-dir experiments/run_01`.

If using the official UCI download, extract its `SMSSpamCollection` file locally and convert its tab-separated rows to the supported CSV format:

```python
from pathlib import Path
import pandas as pd

source = Path("data/SMSSpamCollection")
rows = [line.split("\t", 1) for line in source.read_text(encoding="utf-8").splitlines()]
pd.DataFrame(rows, columns=["label", "message"]).to_csv("data/spam.csv", index=False)
```

Training generates a model, exact metrics, deterministic aggregate analytics and local CSV reports. `.gitignore` excludes local source CSVs, raw UCI records and all report CSVs. Review any newly generated model and aggregates before publication; they are not automatically anonymized. The ignore rules do not cover arbitrary source paths outside `data/`.

Reproducing the shipped scores requires the original 5,572-row source with its recorded checksum, seed 42 and the pinned environment. Training on the UCI original or another CSV is a separate experiment and must be evaluated on its own results. The application and automated tests run without any local training records.
