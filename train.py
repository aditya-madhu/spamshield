"""Train three text models, select on validation data, and evaluate once.

Run ``python train.py --data path/to/local.csv`` from the project directory.
Existing generated model and report files will be replaced; the source dataset
is never modified. Message-level outputs are local files ignored by Git.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from spamshield.eda import build_eda_aggregates
from spamshield.model import SCHEMA_VERSION, load_dataset

ROOT = Path(__file__).resolve().parent


def make_candidates(seed: int) -> dict[str, Pipeline]:
    """Fixed candidates; no choices are made using the held-out test set."""
    classifiers = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Complement Naive Bayes": ComplementNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            C=4.0, class_weight="balanced", solver="liblinear",
            max_iter=2000, random_state=seed,
        ),
    }
    return {
        name: Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
                sublinear_tf=True, min_df=1,
            )),
            ("classifier", classifier),
        ])
        for name, classifier in classifiers.items()
    }


def evaluate(pipeline: Pipeline, messages: pd.Series, labels: pd.Series) -> tuple[dict, np.ndarray, np.ndarray]:
    spam_index = list(pipeline.classes_).index("spam")
    scores = pipeline.predict_proba(messages)[:, spam_index]
    predictions = np.where(scores >= 0.5, "spam", "ham")
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label="spam", zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "average_precision": float(average_precision_score(labels.eq("spam"), scores)),
    }, predictions, scores


def train(dataset: Path, output_dir: Path, seed: int = 42) -> dict:
    data, audit = load_dataset(dataset)
    if set(data["label"]) != {"ham", "spam"} or data["label"].value_counts().min() < 10:
        raise ValueError("Training requires at least 10 distinct ham and 10 distinct spam messages.")

    indices = data.index.to_numpy()
    trainval_indices, test_indices = train_test_split(
        indices, test_size=0.2, stratify=data["label"], random_state=seed,
    )
    train_indices, validation_indices = train_test_split(
        trainval_indices, test_size=0.25,
        stratify=data.loc[trainval_indices, "label"], random_state=seed,
    )
    assert not (set(train_indices) & set(validation_indices))
    assert not (set(trainval_indices) & set(test_indices))
    assert len(set(train_indices) | set(validation_indices) | set(test_indices)) == len(data)

    candidates = make_candidates(seed)
    comparisons = []
    for name, pipeline in candidates.items():
        pipeline.fit(data.loc[train_indices, "message"], data.loc[train_indices, "label"])
        validation_metrics, _, _ = evaluate(
            pipeline, data.loc[validation_indices, "message"], data.loc[validation_indices, "label"],
        )
        comparisons.append({"model": name, **validation_metrics})
        print(f"{name}: validation spam F1={validation_metrics['f1']:.4f}", flush=True)

    ranked = sorted(comparisons, key=lambda x: (x["f1"], x["precision"]), reverse=True)
    winner_name = ranked[0]["model"]
    winner = candidates[winner_name]
    winner.fit(data.loc[trainval_indices, "message"], data.loc[trainval_indices, "label"])

    # This is the only evaluation of candidates on the held-out test set.
    test_labels = data.loc[test_indices, "label"]
    test_metrics, test_predictions, test_scores = evaluate(
        winner, data.loc[test_indices, "message"], test_labels,
    )
    matrix = confusion_matrix(test_labels, test_predictions, labels=["ham", "spam"])
    test_metrics.update({
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": ["ham", "spam"],
        "support": {label: int(test_labels.eq(label).sum()) for label in ["ham", "spam"]},
        "classification_report": classification_report(
            test_labels, test_predictions, labels=["ham", "spam"],
            output_dict=True, zero_division=0,
        ),
    })
    source_rows = audit.pop("source_row_indices")
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_name": winner_name,
        "positive_label": "spam",
        "decision_threshold": 0.5,
        "score_note": "Raw model probability, not independently calibrated and not a guarantee of safety.",
        "data": audit,
        "split": {
            "seed": seed,
            "train_rows": len(train_indices),
            "validation_rows": len(validation_indices),
            "test_rows": len(test_indices),
            "refit_rows": len(trainval_indices),
            "strategy": "Stratified 60% train / 20% validation / 20% test after deduplication. Select on validation, then refit on train + validation; test is never fitted.",
        },
        "selection": {
            "metric": "spam_f1", "tie_break": "spam_precision",
            "candidates": ranked, "winner": winner_name,
            "vectorizer": {
                "type": "TF-IDF", "analyzer": "word", "ngram_range": [1, 2],
                "lowercase": True, "strip_accents": "unicode", "sublinear_tf": True,
                "min_df": 1, "stop_words": None,
            },
            "candidate_parameters": {
                "Multinomial Naive Bayes": {"alpha": 0.5},
                "Complement Naive Bayes": {"alpha": 0.5},
                "Logistic Regression": {"C": 4.0, "class_weight": "balanced", "solver": "liblinear", "max_iter": 2000},
            },
        },
        "test": test_metrics,
        "baseline": {
            "name": "Always predict ham on the same held-out test set",
            "accuracy": float(test_labels.eq("ham").mean()),
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
        },
        "environment": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "notes": [
            "Only the supplied dataset was used. Its original provenance and license have not been independently verified.",
            "All message fragments in nonempty trailing Unnamed columns were retained before cleaning.",
            "Case-insensitive exact duplicates were removed before splitting. Near duplicates may still exist.",
            "The TF-IDF vocabulary and IDF values are learned only from the training portion at each fit.",
            "Candidate parameters and the 0.5 decision threshold were fixed before test evaluation.",
            "The shipped model is fitted on training + validation rows, preserving the reported test set as unseen data.",
            "Test metrics describe this SMS dataset and may not represent new scam, multilingual or email traffic.",
            "Model scores are uncalibrated. A ham prediction does not establish that a message or link is safe.",
        ],
    }
    artifacts = output_dir / "artifacts"
    reports = output_dir / "reports"
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    joblib.dump({"schema_version": SCHEMA_VERSION, "pipeline": winner, "metadata": metrics}, artifacts / "model.joblib", compress=3)
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (reports / "eda_aggregates.json").write_text(
        json.dumps(build_eda_aggregates(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    data.to_csv(reports / "cleaned_dataset.csv", index=False)
    pd.DataFrame(ranked).to_csv(reports / "model_comparison.csv", index=False)
    pd.DataFrame(matrix, index=["actual_ham", "actual_spam"], columns=["predicted_ham", "predicted_spam"]).to_csv(reports / "confusion_matrix.csv", index_label="actual_class")

    assignments = {int(idx): name for name, subset in [
        ("train", train_indices), ("validation", validation_indices), ("test", test_indices),
    ] for idx in subset}
    pd.DataFrame({
        "cleaned_row_index": data.index,
        "source_row_index": source_rows,
        "source_csv_record_number": np.array(source_rows) + 2,
        "split": [assignments[idx] for idx in data.index],
        "label": data["label"],
    }).to_csv(reports / "split_manifest.csv", index=False)
    pd.DataFrame({
        "cleaned_row_index": test_indices,
        "source_row_index": [source_rows[i] for i in test_indices],
        "message": data.loc[test_indices, "message"].to_numpy(),
        "actual": test_labels.to_numpy(),
        "prediction": test_predictions,
        "spam_score": test_scores,
    }).to_csv(reports / "test_predictions.csv", index=False)
    print(f"Selected: {winner_name}", flush=True)
    print(f"Held-out test: n={len(test_indices)}, accuracy={test_metrics['accuracy']:.4f}, spam precision={test_metrics['precision']:.4f}, recall={test_metrics['recall']:.4f}, F1={test_metrics['f1']:.4f}", flush=True)
    print(f"Confusion matrix [ham, spam]: {matrix.tolist()}", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "spam.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Provide a local dataset with --data path/to/local.csv. See data/DATASET.md for the supported formats.")
    train(args.data, args.output_dir, args.seed)
