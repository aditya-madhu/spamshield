"""Exact feature contributions for the project's linear text classifiers.

For each present TF-IDF feature, the contribution is its TF-IDF value times
its spam-versus-ham weight. The intercept and every feature contribution add
to the log-odds used to calculate the model's raw spam probability. This is
an explanation of the fitted model, not evidence that its conclusion is true.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from spamshield.model import predict_messages


def _spam_linear_terms(classifier: object) -> tuple[np.ndarray, float]:
    """Return weights and intercept oriented toward the spam class.

    MultinomialNB includes class log priors. For two classes, ComplementNB's
    scikit-learn scoring rule uses its learned complement weights without a
    class-prior term. Subtracting the ham class score from the spam class
    score gives the log-odds normalized by predict_proba in both NB models.
    """
    classes = list(classifier.classes_)
    if len(classes) != 2 or set(classes) != {"ham", "spam"}:
        raise ValueError("Explanations require the two classes ham and spam.")
    spam_index, ham_index = classes.index("spam"), classes.index("ham")

    if isinstance(classifier, LogisticRegression):
        if classifier.coef_.shape[0] != 1:
            raise ValueError("Only binary Logistic Regression explanations are supported.")
        direction = 1.0 if spam_index == 1 else -1.0
        return (
            direction * classifier.coef_[0],
            float(direction * classifier.intercept_[0]),
        )
    if isinstance(classifier, ComplementNB):
        return (
            classifier.feature_log_prob_[spam_index]
            - classifier.feature_log_prob_[ham_index],
            0.0,
        )
    if isinstance(classifier, MultinomialNB):
        return (
            classifier.feature_log_prob_[spam_index]
            - classifier.feature_log_prob_[ham_index],
            float(classifier.class_log_prior_[spam_index]
                  - classifier.class_log_prior_[ham_index]),
        )
    raise ValueError(
        "Exact explanations are supported for Logistic Regression, "
        "Multinomial Naive Bayes and Complement Naive Bayes."
    )


def explain_message(bundle: dict, message: str, max_features: int = 12) -> dict:
    """Explain a message using the fitted pipeline, without refitting anything.

    The returned dictionary contains only JSON-compatible values. Features
    are sorted by absolute contribution, with stable alphabetical tie breaks.
    A feature can be a word or a two-word phrase. Word and phrase features may
    overlap; contributions therefore must not be treated as independent
    changes in percentage probability.

    ``intercept + shown_feature_contribution + remaining_contribution``
    equals ``log_odds``. Its sigmoid equals ``spam_score`` within numerical
    precision. ``remaining_contribution`` accounts for present features not
    included in the top list. Input validation is shared with prediction.
    """
    if isinstance(max_features, bool) or not isinstance(max_features, Integral) or max_features < 1:
        raise ValueError("max_features must be a positive integer.")

    prediction = predict_messages(bundle, [message]).iloc[0]
    pipeline = bundle["pipeline"]
    if (
        not isinstance(pipeline, Pipeline)
        or len(pipeline.steps) != 2
        or not isinstance(pipeline.steps[0][1], TfidfVectorizer)
    ):
        raise ValueError(
            "Exact explanations require a two-step TF-IDF and supported classifier pipeline."
        )
    vectorizer, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    weights, intercept = _spam_linear_terms(classifier)
    normalized = str(prediction["message"])
    features = vectorizer.transform([normalized]).tocsr().getrow(0)
    feature_names = vectorizer.get_feature_names_out()
    values = features.data
    indices = features.indices
    contributions = values * weights[indices]
    total = float(np.sum(contributions))
    log_odds = float(intercept + total)
    spam_score = float(prediction["spam_score"])

    # Fail clearly if a future estimator or pipeline variant changes the math.
    if not np.isclose(float(expit(log_odds)), spam_score, rtol=1e-8, atol=1e-10):
        raise ValueError("The feature explanation could not reproduce this model's score.")

    rows = [
        {
            "feature": str(feature_names[index]),
            "tfidf": float(value),
            "weight": float(weights[index]),
            "contribution": float(contribution),
            "direction": "spam" if contribution > 0 else "ham" if contribution < 0 else "neutral",
        }
        for index, value, contribution in zip(indices, values, contributions)
    ]
    rows.sort(key=lambda row: (-abs(row["contribution"]), row["feature"]))
    top = rows[:int(max_features)]
    shown = float(sum(row["contribution"] for row in top))
    return {
        "message": normalized,
        "classifier": classifier.__class__.__name__,
        "explanation_kind": "exact_linear_log_odds",
        "prediction": str(prediction["prediction"]),
        "spam_score": spam_score,
        "decision_threshold": float(bundle.get("metadata", {}).get("decision_threshold", 0.5)),
        "intercept": float(intercept),
        "log_odds": log_odds,
        "total_feature_contribution": total,
        "shown_feature_contribution": shown,
        "remaining_contribution": float(total - shown),
        "feature_count": int(features.nnz),
        "has_known_features": bool(features.nnz),
        "top_features": top,
        "note": (
            "Contributions explain this model's score in log-odds, not percentage points. "
            "Positive values push toward spam; negative values push toward normal (ham). "
            "Words and phrases may overlap. These are learned associations, not proof of fraud."
        ),
    }
