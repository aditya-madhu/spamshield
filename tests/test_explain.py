"""Faithfulness checks for exact linear text explanations."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from spamshield.explain import explain_message
from spamshield.model import load_bundle

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def shipped_bundle():
    return load_bundle(ROOT / "artifacts" / "model.joblib")


def make_bundle(classifier):
    """Tiny labelled examples exercise model equations without touching reports."""
    texts = [
        "meet lunch home tomorrow", "meeting plans dinner tonight",
        "please bring milk home", "see you at the station",
        "free prize claim winner", "cash bonus prize claim", "win lottery free cash",
    ]
    labels = ["ham"] * 4 + ["spam"] * 3
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", classifier),
    ]).fit(texts, labels)
    return {"pipeline": pipeline, "metadata": {"decision_threshold": 0.5}}


@pytest.mark.parametrize("classifier", [
    LogisticRegression(solver="liblinear", random_state=42),
    MultinomialNB(alpha=0.5), ComplementNB(alpha=0.5), ComplementNB(alpha=0.5, norm=True),
])
@pytest.mark.parametrize("reverse_classes", [False, True])
def test_exact_score_for_all_candidates_and_positive_class_orders(classifier, reverse_classes):
    bundle = make_bundle(copy.deepcopy(classifier))
    pipeline = bundle["pipeline"]
    if reverse_classes:
        # Simulate a valid binary model whose positive-probability column is first.
        pipeline[-1].classes_ = pipeline[-1].classes_[::-1]
    result = explain_message(bundle, "free prize claim but bring milk home", max_features=3)
    expected = pipeline.predict_proba([result["message"]])[0, list(pipeline.classes_).index("spam")]
    assert result["spam_score"] == pytest.approx(expected, abs=1e-12)
    assert expit(result["log_odds"]) == pytest.approx(expected, abs=1e-12)
    assert result["intercept"] + result["shown_feature_contribution"] + result["remaining_contribution"] == pytest.approx(result["log_odds"])
    assert result["feature_count"] > len(result["top_features"]) == 3
    assert sum(row["contribution"] for row in result["top_features"]) == pytest.approx(result["shown_feature_contribution"])
    assert result["prediction"] == ("spam" if expected >= 0.5 else "ham")
    json.dumps(result, allow_nan=False)


def test_shipped_model_explanation_is_exact_and_truncation_does_not_change_score(shipped_bundle):
    text = "WINNER! You have won a FREE cash prize. Call now to claim your reward!"
    short = explain_message(shipped_bundle, text, max_features=3)
    full = explain_message(shipped_bundle, text, max_features=1000)
    assert short["spam_score"] == full["spam_score"]
    assert short["log_odds"] == full["log_odds"]
    assert full["remaining_contribution"] == pytest.approx(0.0, abs=1e-12)
    assert expit(full["intercept"] + sum(row["contribution"] for row in full["top_features"])) == pytest.approx(full["spam_score"], abs=1e-12)
    assert short["top_features"] == full["top_features"][:3]
    assert all(row["direction"] == ("spam" if row["contribution"] > 0 else "ham" if row["contribution"] < 0 else "neutral") for row in full["top_features"])


def test_no_known_features_is_explained_as_intercept_only(shipped_bundle):
    result = explain_message(shipped_bundle, "qzxvqzxvqzxv")
    assert result["has_known_features"] is False
    assert result["feature_count"] == 0
    assert result["top_features"] == []
    assert result["total_feature_contribution"] == 0.0
    assert result["remaining_contribution"] == 0.0
    assert result["spam_score"] == pytest.approx(expit(result["intercept"]))


@pytest.mark.parametrize("message", ["", " \n\t ", None, "x" * 5001, "\ufb03" * 2000])
def test_explanation_uses_shared_input_validation(shipped_bundle, message):
    with pytest.raises(ValueError):
        explain_message(shipped_bundle, message)


@pytest.mark.parametrize("max_features", [0, -1, 1.5, True])
def test_invalid_feature_limits_are_clear(shipped_bundle, max_features):
    with pytest.raises(ValueError, match="positive integer"):
        explain_message(shipped_bundle, "free prize", max_features=max_features)


def test_unsupported_classifier_fails_without_misleading_explanation():
    with pytest.raises(ValueError, match="supported"):
        explain_message(make_bundle(BernoulliNB()), "free prize")
