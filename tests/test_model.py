"""Checks for data integrity and the shipped model's inference contract."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spamshield.model import (
    MAX_MESSAGE_LENGTH, load_bundle, load_dataset, normalize_message, predict_messages,
)
from train import train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bundle():
    return load_bundle(ROOT / "artifacts" / "model.joblib")


def test_fragments_preserved_and_duplicates_and_conflicts_removed(tmp_path):
    path = tmp_path / "sample.csv"
    pd.DataFrame({
        "v1": ["ham", "ham", "spam", "ham", "ham", "unknown", "ham"],
        "v2": ["Café", "  café  ", "CONFLICT", "conflict", "Hello", "ignored", "  "],
        "Unnamed: 2": ["", "", "", "", "friend", "", ""],
        "Unnamed: 3": ["", "", "", "", "see you", "", ""],
    }).to_csv(path, index=False, encoding="latin-1")
    frame, audit = load_dataset(path)
    assert frame.message.tolist() == ["Café", "Hello,friend,see you"]
    assert audit["source_encoding"] == "latin-1"
    assert audit["repaired_rows"] == 1
    assert audit["duplicate_rows_removed"] == 1
    assert audit["conflicting_label_rows_removed"] == 2
    assert audit["invalid_label_rows_removed"] == 1
    assert audit["empty_message_rows_removed"] == 1


def test_split_manifest_covers_unique_cleaned_messages(tmp_path):
    # Exercise the real training path using fictional messages kept in a temp directory.
    # Each signature is unique, so test-only vocabulary leakage is observable.
    rows = [
        {"label": label, "message": f"{text} {label}token{chr(97 + index)}"}
        for label, text in [
            ("ham", "Please bring a notebook for the study group"),
            ("spam", "WINNER claim a free cash prize and exclusive reward"),
        ]
        for index in range(24)
    ]
    rows.append({"label": "ham", "message": rows[0]["message"].upper()})
    source = tmp_path / "synthetic.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    output = tmp_path / "training"
    metrics = train(source, output, seed=42)
    data = pd.read_csv(output / "reports" / "cleaned_dataset.csv", keep_default_na=False)
    split = pd.read_csv(output / "reports" / "split_manifest.csv")
    assert set(split.cleaned_row_index) == set(data.index)
    assert split.cleaned_row_index.is_unique
    assert split.source_row_index.is_unique
    assert data.message.map(lambda s: normalize_message(s).casefold()).is_unique
    assert metrics["data"]["duplicate_rows_removed"] == 1
    assert metrics["data"]["cleaned_rows"] == 48
    assert split.source_csv_record_number.tolist() == (split.source_row_index + 2).tolist()
    for name in ("train", "validation", "test"):
        assert (split.split == name).sum() == metrics["split"][name + "_rows"]
        assert set(split.loc[split.split == name, "label"]) == {"ham", "spam"}
    fitted = load_bundle(output / "artifacts" / "model.joblib")
    vocabulary = fitted["pipeline"].named_steps["tfidf"].vocabulary_
    for row in split.itertuples(index=False):
        signature = data.loc[row.cleaned_row_index, "message"].split()[-1]
        assert (signature in vocabulary) == (row.split != "test")
    stored = pd.read_csv(output / "reports" / "test_predictions.csv", keep_default_na=False)
    actual = predict_messages(fitted, stored.message.tolist())
    assert actual.prediction.tolist() == stored.prediction.tolist()
    np.testing.assert_allclose(actual.spam_score, stored.spam_score, rtol=1e-12, atol=1e-12)
    aggregates = json.loads((output / "reports" / "eda_aggregates.json").read_text())
    assert aggregates["cleaned_rows"] == len(data)
    assert {row["label"]: row["messages"] for row in aggregates["class_distribution"]} == metrics["data"]["class_counts"]


def test_inference_matches_shipped_synthetic_regression_cases(bundle):
    # Original fictional cases pin serialization, normalization and class ordering.
    messages = [
        "Please save a quiet table for our lunch after the workshop.",
        "WINNER! A free cash prize is waiting. Claim your exclusive reward now!",
        "The library book is in the kitchen beside the blue notebook.",
        "URGENT! You have won a bonus prize. Reply now to claim free tickets.",
        "  Can we meet after the   practice session?\n",
        "qzxvzzq qqqzzzxv",
        "ＦＲＥＥ reward claim winner",
    ]
    expected_scores = [
        0.20577403045682213, 0.9897932467186273, 0.12741995653318972,
        0.9967045541886261, 0.04523843814995665, 0.11307968457514209,
        0.9662478000883704,
    ]
    actual = predict_messages(bundle, messages)
    assert actual.message.tolist() == [normalize_message(message) for message in messages]
    assert actual.prediction.tolist() == ["ham", "spam", "ham", "spam", "ham", "ham", "spam"]
    np.testing.assert_allclose(actual.spam_score, expected_scores, rtol=1e-12, atol=1e-12)
    assert actual.spam_score.between(0, 1).all()
    assert (actual.prediction == "spam").equals(actual.spam_score >= 0.5)


@pytest.mark.parametrize("messages", [
    [""], [" \n \t "], [None], ["x" * (MAX_MESSAGE_LENGTH + 1)],
    ["\ufb03" * 2000], "a bare string",
])
def test_invalid_messages_rejected(bundle, messages):
    with pytest.raises(ValueError):
        predict_messages(bundle, messages)


def test_empty_batch_has_known_schema(bundle):
    result = predict_messages(bundle, [])
    assert result.empty
    assert list(result.columns) == ["message", "prediction", "spam_score"]


def test_evaluation_counts_explain_reported_metrics():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    test = metrics["test"]
    (tn, fp), (fn, tp) = test["confusion_matrix"]
    assert tn + fp + fn + tp == metrics["split"]["test_rows"]
    assert test["accuracy"] == pytest.approx((tn + tp) / (tn + fp + fn + tp))
    assert test["precision"] == pytest.approx(tp / (tp + fp))
    assert test["recall"] == pytest.approx(tp / (tp + fn))
