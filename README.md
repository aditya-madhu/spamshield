# SpamShield

**Explainable SMS spam detection with Python and Streamlit.**

[![Tests](https://github.com/aditya-madhu/spamshield/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/aditya-madhu/spamshield/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Streamlit 1.68.0](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)](requirements.txt)
[![scikit-learn 1.8.0](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)](requirements.txt)

### [Open the live app → spamshield-sms.streamlit.app](https://spamshield-sms.streamlit.app/)

[Screenshots](#screenshots) · [How it works](#how-it-works) · [Model results](#model-results) · [Quick start](#quick-start) · [Dataset and limits](#dataset-and-limits)

Check a message, inspect the words and phrases influencing its prediction, or analyze a CSV. SpamShield brings the complete ML workflow into one application: data preparation, exploratory analysis, TF-IDF features, model comparison, held-out evaluation, and exact feature explanations.

The repository includes the trained pipeline and aggregate analytics. **Run the app without retraining or API keys.**

## Screenshots

### Message prediction and explanation

![SpamShield classifying a fictional promotional message and showing the word and phrase contributions behind its prediction](docs/images/prediction-explanation.jpg)

*A fictional prize-promotion example receives a 99.0% model spam score. The contribution chart shows the matched words and phrases behind that score; it is not a verified probability of fraud.*

### Aggregate analytics dashboard

![SpamShield analytics dashboard with held-out metrics, a confusion matrix, class distribution, and validation model comparison](docs/images/analytics-dashboard.jpg)

*Held-out test metrics, a confusion matrix, class balance, and validation model comparison in the live app. Dataset charts use aggregate summaries; individual training messages are excluded.*

## Features

| Capability | What you can do |
| --- | --- |
| **Message classification** | Check an English SMS and inspect its spam score. `ham` means a normal message. |
| **Exact explanations** | See the learned words and phrases contributing to a prediction, with their signed effects. |
| **CSV analysis** | Choose a message column, analyze multiple rows, and download predictions with a status for every row. |
| **Interactive analytics** | Explore class balance, message lengths, word frequencies, model comparisons, and the confusion matrix. |
| **Reproducible workflow** | Train on a local dataset, inspect saved evaluation metrics, and run automated checks. |

The three app tabs are **Check a message**, **Analyze a CSV**, and **Explore the model**. Try the supplied [fictional example CSV](examples/messages.csv) to explore batch analysis.

### Check a CSV before a batch upload

Save this example as a UTF-8 file named `sample.csv`. In **Analyze a CSV**, upload the file and select `message` as the text column.

```csv
id,message
1,"Please bring milk, bread and tea."
2,""
3,"The meeting starts at noon."
```

The quotes around the first message keep its commas inside one field. Expect two analyzed rows and one skipped row. In the downloaded results, the second row should have the status `Skipped: empty message`. If an upload reports more fields than the header, check for unquoted commas before splitting the file into smaller batches.

**Upload limits:** 2,000 rows · 10 MB · 5,000 characters per message. Empty or oversized messages remain in the results with a skipped status. The download contains `row`, `message`, `prediction`, `spam_score`, and `status`; scores range from 0 to 1.

## How it works

```mermaid
flowchart TB
    CSV["Local labeled SMS CSV"] --> Clean["Repair, normalize, deduplicate"]
    Clean --> Select["Train and select on validation"]
    Select --> Refit["Refit on train + validation"]
    Refit --> Model["Saved TF-IDF + Logistic Regression"]
    Refit --> Metrics["Held-out test evaluation"]
    Clean --> EDA["Aggregate EDA summaries"]

    subgraph App["Streamlit application"]
        Input["Message or CSV upload"] --> Predict["Prediction + exact explanation"]
        Dashboard["Analytics dashboard"]
    end

    Model --> Predict
    Metrics --> Dashboard
    EDA --> Dashboard
```

### Training and evaluation

The supplied local dataset contained **5,572 messages**. Preparation restored fragments in 50 rows, normalized Unicode and whitespace, and removed 415 case-insensitive duplicate messages. The result was **5,157 unique messages: 4,515 normal and 642 spam**.

A stratified split with seed 42 creates **3,093 training**, **1,032 validation**, and **1,032 test** messages. Three separate TF-IDF pipelines compare Logistic Regression, Complement Naive Bayes, and Multinomial Naive Bayes. Each vocabulary and its IDF values are learned from the training portion during comparison.

Validation spam F1 selects the winner, with precision breaking ties. The winning pipeline is refitted on the **4,125 training and validation messages**, then evaluated once on the held-out test set. The threshold is fixed at **0.50**. Test results are not used for selection or tuning. [Read the model report →](MODEL_REPORT.md)

### Explanations and analytics

For the shipped Logistic Regression model, each active feature contributes **TF-IDF value × learned weight**. The intercept plus all contributions equals the prediction's spam log-odds. Positive contributions push toward spam; negative contributions push toward normal. Contributions are not probability percentage points, and overlapping phrases are separate features. The model score is **uncalibrated**.

The dashboard reads [aggregate EDA reports](reports/eda_aggregates.json). Shared histogram bins and percentages within each class allow fair comparison despite class imbalance. Word-frequency controls distinguish messages containing a word from repeated occurrences. They show up to 30 words per class, restricted to words found in at least 10 messages of that class. Stopword controls affect charts only.

## Model results

**Selected pipeline: TF-IDF + Logistic Regression.** Results below use **1,032 held-out messages** that were excluded from fitting the shipped model.

| Accuracy | Spam precision | Spam recall | Spam F1 |
| ---: | ---: | ---: | ---: |
| **98.74%** | **95.28%** | **94.53%** | **94.90%** |

### Confusion matrix

| Actual label | Predicted normal | Predicted spam |
| --- | ---: | ---: |
| Normal / ham | 898 | 6 |
| Spam | 7 | 121 |

The model detected **121 of 128 spam messages**, missed 7, and incorrectly flagged 6 normal messages. An always-normal baseline reached 87.60% accuracy but detected no spam. These results describe this dataset, rather than guaranteed performance on new messages.

[Full methodology](MODEL_REPORT.md) · [Exact metrics and parameters](reports/metrics.json)

## Quick start

Use **Python 3.12**. Clone the repository, then run commands from its root:

```bash
git clone https://github.com/aditya-madhu/spamshield.git
cd spamshield
```

Alternatively, choose **Code → Download ZIP** on GitHub, extract it, and open a terminal in the extracted project folder.

### Windows

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

If the Python launcher is unavailable, use `python -m venv .venv` after checking that `python --version` reports Python 3.12.

### macOS / Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) if the browser does not open automatically. Keep the terminal running; press **Ctrl+C** to stop the app. These commands do not require activating the environment. Dependency installation needs internet access; inference uses the bundled model.

## Train with a local dataset

Provide a CSV with `v1`/`v2` or `label`/`message` columns at `data/spam.csv`, or specify another path. The original project CSV is excluded from this public repository. [Dataset provenance and source instructions](data/DATASET.md) include its checksum and details of the related UCI collection.

Using the project's Python environment:

```bash
python train.py --data data/spam.csv --seed 42
```

Without activation, replace `python` with `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS/Linux. Training updates the model, metrics, and aggregate report, and writes record-level reports locally. CSV files in `data/`, CSV reports in `reports/`, and files under `experiments/` are ignored by Git. Keep other source datasets and record-level output directories outside the repository or add explicit ignore rules. Restart Streamlit after training.

For a separate experiment, add `--output-dir experiments/run_01`. The app continues to read its main `artifacts/` and `reports/` directories. Exact reproduction requires the original source checksum and pinned environment. Different data, including the original UCI download, creates a new experiment; evaluate it and update the documented results before replacing the shipped model.

## Run the tests

**Windows PowerShell**

If you followed the Windows setup above, run these commands from the repository root. This keeps pytest and the trained model dependencies in the same environment as the app.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

**macOS or Linux with the virtual environment activated**

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Use the environment's Python executable if it is not activated. The suite covers cleaning and split separation on synthetic data, vocabulary leakage checks, fictional inference cases, CSV handling, exact explanation arithmetic, aggregate consistency, and Streamlit interactions. It does not overwrite the shipped model or require the original dataset.

[GitHub Actions](https://github.com/aditya-madhu/spamshield/actions/workflows/ci.yml) runs the suite on pushes and pull requests. The badge at the top reflects the current workflow status.

## Repository guide

| Path | Purpose |
| --- | --- |
| [`app.py`](app.py) | Streamlit interface, predictions, CSV uploads, and analytics. |
| [`train.py`](train.py) | Training, validation-based selection, evaluation, and report generation. |
| [`spamshield/`](spamshield/) | Shared preparation, inference, EDA, and explanation logic. |
| [`artifacts/model.joblib`](artifacts/model.joblib) | Fitted pipeline and metadata. |
| [`reports/`](reports/) | Exact evaluation metrics and aggregate analytics. |
| [`tests/`](tests/) | Model, data, explanation, and application checks. |
| [`examples/messages.csv`](examples/messages.csv) | Original fictional messages for batch demonstrations. |
| [`docs/images/`](docs/images/) | Screenshots of the live application. |
| [`data/DATASET.md`](data/DATASET.md) | Attribution, source checksums, and local training instructions. |

## Deploy on Streamlit Community Cloud

The live deployment is [spamshield-sms.streamlit.app](https://spamshield-sms.streamlit.app/).

| Setting | Value |
| --- | --- |
| Repository | `aditya-madhu/spamshield` |
| Branch | `main` |
| Main file | `app.py` |
| Python | `3.12` |
| Secrets | None required |

To deploy your own copy, connect the repository in [Streamlit Community Cloud](https://share.streamlit.io/), choose **Create app**, set the values above, and select Python 3.12 under **Advanced settings**. Verify a prediction, its explanation, a CSV upload, and the analytics views after deployment.

Community Cloud installs [requirements.txt](requirements.txt) and loads the committed model; training does not run at startup. Keep `artifacts/`, `reports/`, `spamshield/`, and `.streamlit/` with the application. See the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for the current interface.

## Dataset and limits

- **Published data:** The repository contains aggregate statistics and fictional examples. Individual training messages, source-row references, and message-level evaluation exports are excluded. Attribution and source comparisons are documented in [data/DATASET.md](data/DATASET.md); dataset terms apply separately from the application code.
- **Model vocabulary:** The fitted model retains learned words and phrases, including numeric terms. Excluding full message records does not make the artifact fully anonymized.
- **Submitted messages:** The application does not maintain a prediction-history database or add inputs to training data. A hosted deployment processes inputs on its hosting server.
- **Scope:** This educational model was evaluated on English SMS data using one random split. Near-duplicate templates may remain after exact normalized deduplication. Performance on email, other languages, and new scam campaigns has not been established.
- **Interpretation:** The app does not visit links or authenticate senders. A normal prediction does not establish safety; feature explanations describe the model's associations rather than proof of fraud.
- **Reproducibility:** Use the pinned dependencies with the bundled model. If changing scikit-learn versions, retrain and evaluate in the new environment. Only load model artifacts you trust.

## References

- [SMS Spam Collection — UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- [Streamlit installation and launch](https://docs.streamlit.io/get-started/installation/command-line)
- [Streamlit Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [scikit-learn: avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- [scikit-learn: model persistence](https://scikit-learn.org/stable/model_persistence.html)
