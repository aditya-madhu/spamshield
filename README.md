# SpamShield

**An explainable SMS spam classifier built with Python and Streamlit.**

**Live app:** [spamshield-aditya-madhu.streamlit.app](https://spamshield-aditya-madhu.streamlit.app/)

SpamShield combines dataset preparation, exploratory analysis, TF-IDF features, model comparison, held-out evaluation and explanations for individual predictions. The repository includes a trained model, so the application can run immediately after installing its dependencies. No API key is required.

## Features

- Classify a message as spam or normal (`ham`) and inspect the model's spam score.
- See the actual words and phrases that pushed a prediction toward spam or normal.
- Analyze a CSV, preserve invalid rows with a reason, and download predictions.
- Explore class distribution, word frequencies, character lengths and word counts.
- Compare validation scores and inspect held-out precision, recall, F1 and the confusion matrix.
- Train with your own local dataset and verify data handling, inference, explanations and app behavior with automated tests.

## Quick start

Use **Python 3.12** and run commands from the repository root. Runtime dependency versions are pinned in [requirements.txt](requirements.txt).

### Windows

Open PowerShell or Command Prompt in the project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

If the Python launcher is unavailable, use `python -m venv .venv` after checking that `python --version` reports Python 3.12. The commands above do not require environment activation.

### macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) if the browser does not open automatically. Keep the terminal running while using the app and press **Ctrl+C** to stop it. Installing dependencies requires internet access; predictions use the bundled model.

## Using the app

| Tab | Purpose |
| --- | --- |
| **Check a message** | Paste an English SMS or choose an example, then inspect the prediction and feature explanation. |
| **Analyze a CSV** | Select a message column, analyze the rows and download results. Try [examples/messages.csv](examples/messages.csv). |
| **Explore the model** | Review dataset distributions, EDA controls, model comparison and held-out results. |

CSV uploads support **2,000 rows**, **10 MB** and **5,000 characters per message**. Blank or oversized messages remain in the output with a skipped status. The downloadable CSV includes `row`, `message`, `prediction`, `spam_score` and `status`; scores range from 0 to 1.

The application does not maintain a prediction-history database or add submitted text to training data. A hosted deployment processes input on its hosting server. This public repository contains aggregate dataset analytics; individual training messages and source-row references are excluded.

## Model results

**Selected model: TF-IDF + Logistic Regression.** These results come from **1,032 held-out messages** excluded from fitting the shipped model.

| Metric | Test result |
| --- | ---: |
| Accuracy | **98.74%** |
| Spam precision | **95.28%** |
| Spam recall | **94.53%** |
| Spam F1 | **94.90%** |

| Actual label | Predicted normal | Predicted spam |
| --- | ---: | ---: |
| Normal / ham | 898 | 6 |
| Spam | 7 | 121 |

The classifier detected 121 of 128 spam messages, missed 7, and incorrectly flagged 6 normal messages. An always-normal baseline achieved 87.60% accuracy but detected no spam.

See [MODEL_REPORT.md](MODEL_REPORT.md) for the methodology and [reports/metrics.json](reports/metrics.json) for exact results, parameters and environment metadata.

## How it works

### Data preparation and training

The local source used for the shipped model contained 5,572 messages. The loader restored fragments in 50 rows, normalized Unicode and whitespace, and removed 415 repeated messages using case-insensitive normalized text. The resulting dataset contained **5,157 unique messages: 4,515 normal and 642 spam**. See [data/DATASET.md](data/DATASET.md) for provenance and local-source instructions.

A stratified split with seed 42 creates 3,093 training, 1,032 validation and 1,032 test messages. Each candidate uses its own TF-IDF pipeline, with words and two-word phrases, fitted only on the training portion. Validation spam F1 selects among Logistic Regression, Complement Naive Bayes and Multinomial Naive Bayes; precision breaks ties.

The winner is refitted on the combined 4,125 training and validation messages before the final test evaluation. The decision threshold is 0.50. Test results were not used to tune the model. Exact metrics and split sizes remain available in [reports/metrics.json](reports/metrics.json).

### Exploratory data analysis

The dashboard reads [reports/eda_aggregates.json](reports/eda_aggregates.json), containing class counts, length summaries, shared histogram bins and word-frequency tables. Percentages within each class make lengths comparable despite class imbalance. Controls distinguish messages containing a word from repeated occurrences and show up to 30 words per class. Only words found in at least 10 messages of that class are included. Stopword filtering changes the charts only; the fitted model stays unchanged.

### Exact prediction explanations

For the shipped Logistic Regression model, each active feature contributes **TF-IDF value × learned weight**. The intercept plus all contributions equals the decision's spam log-odds. Positive values push toward spam; negative values push toward normal. The effect of features omitted from the top-feature chart is accounted for separately.

Contributions are **log-odds, not probability percentage points**. Words and phrases can overlap. Explanations describe model associations rather than proof of fraud. If no features match the learned vocabulary, the app explains that the score comes from its starting value. The displayed spam score is uncalibrated.

## Train with a local dataset

Supply your own CSV with `v1`/`v2` or `label`/`message` columns. Put it at `data/spam.csv`, or pass another path. The original project CSV is not distributed here. The related UCI collection and conversion instructions are linked in [data/DATASET.md](data/DATASET.md).

Using the project's Python environment:

```bash
python train.py --data data/spam.csv --seed 42
```

Without activation, replace `python` with `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS/Linux. Training replaces the generated model, metrics and aggregate report while retaining your source CSV. It also writes cleaned messages, split membership and test predictions as local CSVs ignored by Git. Restart Streamlit afterward. Keep message records outside public commits.

To keep a separate experiment, add `--output-dir experiments/run_01`. The app reads the main `artifacts/` and `reports/` directories; experiment output is not automatically used. Exact reproduction of the shipped metrics requires the original CSV with the documented checksum and pinned environment. A different source, including the original UCI download, produces a new experiment; update the reported results after retraining.

## Run the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Use the environment's Python executable if it is not activated. Tests cover data cleaning, split separation and vocabulary leakage using a temporary synthetic training run, plus fixed fictional inference cases, CSV handling, exact explanation arithmetic, aggregate consistency and Streamlit interactions. The shipped model is never overwritten. [GitHub Actions](.github/workflows/ci.yml) runs the suite on pushes and pull requests; no training dataset is needed for CI.

## Repository guide

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, uploads, predictions and analytics. |
| `train.py` | Training, validation-based selection and held-out evaluation. |
| `spamshield/` | Shared data preparation, inference, EDA and explanations. |
| `artifacts/model.joblib` | Fitted pipeline and its metadata. |
| `data/DATASET.md` | Dataset attribution, source checksums and local training instructions. |
| `reports/metrics.json` | Exact evaluation metrics, split sizes and model metadata. |
| `reports/eda_aggregates.json` | Aggregate analytics used by the dashboard. |
| `tests/` | Automated application and model checks. |
| `examples/messages.csv` | Fictional batch-upload examples. |

## Deploy on Streamlit Community Cloud

1. Connect the GitHub repository to [Streamlit Community Cloud](https://share.streamlit.io/).
2. Choose **Create app** and select the existing repository and branch.
3. Set the main file path to **`app.py`**.
4. In **Advanced settings**, select **Python 3.12**. No secrets are required.
5. Deploy, then verify a message, its explanation, a CSV upload and the analytics views.

Community Cloud installs `requirements.txt` and loads the committed model directly; training is not part of app startup. Keep `artifacts/`, `reports/`, `spamshield/` and `.streamlit/` in the repository. Follow the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for the current interface.

The live app is deployed from `aditya-madhu/spamshield`, branch `main`, entry point `app.py`, on Python 3.12. The deployment includes the bundled model and aggregate analytics; it does not contain the source message records.

## Dataset and limits

See [data/DATASET.md](data/DATASET.md) for provenance, checksums, comparison with the original SMS Spam Collection and attribution. Dataset terms apply separately from the application code. The unchanged fitted model retains learned words and phrases, including numeric terms; excluding message records is not a claim that the model is fully anonymized.

This educational SMS classifier does not visit links, authenticate senders or identify specific scams. A normal prediction does not guarantee safety. Evaluation uses one random split within the same dataset; closely related templates may remain after exact normalized deduplication. Results on new messages, email or other languages have not been established.

Use the pinned dependencies with the included model. If changing scikit-learn versions, retrain and evaluate in the new environment. Only load model artifacts you trust.

## References

- [Streamlit installation and launch](https://docs.streamlit.io/get-started/installation/command-line)
- [Streamlit Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [scikit-learn: avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- [scikit-learn: model persistence](https://scikit-learn.org/stable/model_persistence.html)
