"""Descriptive SMS statistics used by the dashboard and report exports.

These functions inspect the already-cleaned dataset. Their display-only
tokenization and stopword choices never affect model fitting or prediction.
"""

from __future__ import annotations

from collections import Counter
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from spamshield.model import normalize_message

LABELS = ("ham", "spam")
WORD_PATTERN = re.compile(r"(?u)\b[^\W\d_]{2,}\b")
LENGTH_COLUMNS = ["label", "characters", "words"]
FREQUENCY_COLUMNS = ["label", "word", "count", "documents", "message_share"]
SUMMARY_COLUMNS = [
    "label", "messages", "mean_characters", "median_characters", "p90_characters",
    "max_characters", "mean_words", "median_words", "p90_words", "max_words",
]
AGGREGATE_SCHEMA_VERSION = 1
AGGREGATE_TOP_WORDS = 30
AGGREGATE_MIN_DOCUMENTS = 10


def _messages(data: pd.DataFrame) -> pd.DataFrame:
    if not {"label", "message"}.issubset(data.columns):
        raise ValueError("EDA data must contain label and message columns.")
    selected = data.loc[data["label"].isin(LABELS), ["label", "message"]].copy()
    selected["message"] = selected["message"].fillna("").astype(str)
    return selected


def class_distribution(data: pd.DataFrame) -> pd.DataFrame:
    """Return message counts and proportions, including empty classes."""
    messages = _messages(data)
    counts = messages["label"].value_counts()
    total = len(messages)
    return pd.DataFrame([
        {"label": label, "messages": int(counts.get(label, 0)),
         "share": float(counts.get(label, 0) / total) if total else 0.0}
        for label in LABELS
    ])


def message_lengths(data: pd.DataFrame) -> pd.DataFrame:
    """Measure normalized characters and whitespace-separated word counts.

    Characters include spaces and punctuation. Words count nonempty groups
    separated by whitespace; a number or link counts as one such group.
    """
    messages = _messages(data)
    text = messages["message"].map(normalize_message)
    return pd.DataFrame({
        "label": messages["label"].to_numpy(),
        "characters": text.str.len().to_numpy(dtype=int),
        "words": text.str.split().str.len().to_numpy(dtype=int),
    }, columns=LENGTH_COLUMNS)


def length_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive length statistics, omitting classes with no rows."""
    lengths = message_lengths(data)
    rows = []
    for label in LABELS:
        group = lengths.loc[lengths["label"] == label]
        if group.empty:
            continue
        record = {"label": label, "messages": len(group)}
        for key in ("characters", "words"):
            record.update({
                f"mean_{key}": float(group[key].mean()),
                f"median_{key}": float(group[key].median()),
                f"p90_{key}": float(group[key].quantile(0.9)),
                f"max_{key}": int(group[key].max()),
            })
        rows.append(record)
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def length_histogram(data: pd.DataFrame, metric: str = "characters", bins: int = 30) -> pd.DataFrame:
    """Return shared integer-width bins and within-class proportions."""
    columns = ["label", "bin_start", "bin_end", "messages", "share"]
    if metric not in {"characters", "words"}:
        raise ValueError("metric must be 'characters' or 'words'.")
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    lengths = message_lengths(data)
    if lengths.empty:
        return pd.DataFrame(columns=columns)
    maximum = int(lengths[metric].max())
    width = max(1, int(np.ceil((maximum + 1) / bins)))
    edges = np.arange(0, maximum + width + 1, width)
    rows = []
    for label in LABELS:
        values = lengths.loc[lengths["label"] == label, metric]
        if values.empty:
            continue
        counts, _ = np.histogram(values, bins=edges)
        rows.extend({
            "label": label, "bin_start": int(start), "bin_end": int(end),
            "messages": int(count), "share": float(count / len(values)),
        } for start, end, count in zip(edges[:-1], edges[1:], counts))
    return pd.DataFrame(rows, columns=columns)


def word_frequencies(
    data: pd.DataFrame,
    top_n: int = 15,
    remove_stopwords: bool = True,
    count_mode: str = "messages",
) -> pd.DataFrame:
    """Rank alphabetic words separately within ham and spam.

    ``messages`` counts each word at most once per message; ``occurrences``
    counts repetitions too. ``message_share`` always uses document frequency
    divided by the number of messages in that class, on a 0–1 scale.
    Words have two or more letters. Numeric-only tokens are excluded.
    """
    if count_mode not in {"messages", "occurrences"}:
        raise ValueError("count_mode must be 'messages' or 'occurrences'.")
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    return _rank_word_frequencies(data, top_n, remove_stopwords, count_mode)


def _rank_word_frequencies(
    data: pd.DataFrame,
    top_n: int,
    remove_stopwords: bool,
    count_mode: str,
    minimum_documents: int = 1,
) -> pd.DataFrame:
    """Count first, suppress uncommon terms, then rank within each class."""
    messages = _messages(data)
    rows = []
    for label in LABELS:
        group = messages.loc[messages["label"] == label, "message"]
        occurrences: Counter[str] = Counter()
        documents: Counter[str] = Counter()
        for message in group:
            words = WORD_PATTERN.findall(normalize_message(message).casefold())
            if remove_stopwords:
                words = [word for word in words if word not in ENGLISH_STOP_WORDS]
            occurrences.update(words)
            documents.update(set(words))
        counts = documents if count_mode == "messages" else occurrences
        eligible = ((word, count) for word, count in counts.items()
                    if documents[word] >= minimum_documents)
        ranked = sorted(eligible, key=lambda item: (-item[1], item[0]))[:top_n]
        rows.extend({
            "label": label, "word": word, "count": int(count),
            "documents": int(documents[word]),
            "message_share": float(documents[word] / len(group)),
        } for word, count in ranked)
    return pd.DataFrame(rows, columns=FREQUENCY_COLUMNS)


def build_eda_aggregates(data: pd.DataFrame) -> dict:
    """Build deterministic dashboard summaries without individual SMS records.

    Word tables retain at most 30 words per class and only words present in
    at least 10 messages of that class. This is a display/export rule, not
    model preprocessing or a formal anonymity guarantee.
    """
    messages = _messages(data)
    frequencies = {}
    for count_mode in ("messages", "occurrences"):
        frequencies[count_mode] = {
            name: _rank_word_frequencies(
                messages, AGGREGATE_TOP_WORDS, remove_stopwords, count_mode,
                minimum_documents=AGGREGATE_MIN_DOCUMENTS,
            ).to_dict(orient="records")
            for name, remove_stopwords in (
                ("stopwords_hidden", True), ("stopwords_included", False),
            )
        }
    return {
        "schema_version": AGGREGATE_SCHEMA_VERSION,
        "cleaned_rows": len(messages),
        "class_distribution": class_distribution(messages).to_dict(orient="records"),
        "length_summary": length_summary(messages).to_dict(orient="records"),
        "length_histograms": {
            metric: length_histogram(messages, metric).to_dict(orient="records")
            for metric in ("characters", "words")
        },
        "word_frequencies": frequencies,
        "methodology": {
            "max_words_per_class": AGGREGATE_TOP_WORDS,
            "minimum_documents_per_word": AGGREGATE_MIN_DOCUMENTS,
            "scope": "Descriptive summaries of all cleaned, labeled messages; not model fitting.",
            "lengths": "Unicode and whitespace normalized; characters include punctuation and spaces; words are whitespace-separated groups.",
            "histograms": "Shared integer-width bins; shares use the number of messages within each class.",
            "words": "Case-folded alphabetic tokens with at least two letters. Numeric-only tokens are excluded. Stopword removal uses scikit-learn's English list and affects only display.",
            "word_counts": "Messages mode counts each word once per message; occurrences mode counts repetitions. message_share always uses document frequency divided by class size.",
            "publication": "Only class summaries, histogram bins and frequent-word counts are stored. Individual messages and source-row identifiers are omitted; rare-word suppression is not a formal anonymity guarantee.",
        },
    }


def aggregate_word_frequencies(
    report: dict,
    top_n: int = 15,
    remove_stopwords: bool = True,
    count_mode: str = "messages",
) -> pd.DataFrame:
    """Read the requested display variant from a versioned aggregate report."""
    if (not isinstance(top_n, int) or isinstance(top_n, bool)
            or not 1 <= top_n <= AGGREGATE_TOP_WORDS):
        raise ValueError(f"top_n must be an integer from 1 to {AGGREGATE_TOP_WORDS}.")
    if not isinstance(remove_stopwords, bool):
        raise ValueError("remove_stopwords must be a boolean.")
    if count_mode not in {"messages", "occurrences"}:
        raise ValueError("count_mode must be 'messages' or 'occurrences'.")
    if (not isinstance(report, dict)
            or type(report.get("schema_version")) is not int
            or report["schema_version"] != AGGREGATE_SCHEMA_VERSION):
        raise ValueError("Unsupported EDA aggregate report schema.")
    variant = "stopwords_hidden" if remove_stopwords else "stopwords_included"
    try:
        records = report["word_frequencies"][count_mode][variant]
    except (KeyError, TypeError) as exc:
        raise ValueError("EDA aggregate report is missing the requested word table.") from exc
    if (not isinstance(records, list)
            or any(not isinstance(row, dict) or set(row) != set(FREQUENCY_COLUMNS)
                   for row in records)):
        raise ValueError("EDA aggregate word table has invalid columns.")
    frame = pd.DataFrame(records, columns=FREQUENCY_COLUMNS)
    if frame.empty:
        return frame
    if (not frame["label"].isin(LABELS).all()
            or not frame["word"].map(
                lambda word: isinstance(word, str) and WORD_PATTERN.fullmatch(word) is not None
            ).all()):
        raise ValueError("EDA aggregate word table contains invalid labels or words.")
    try:
        numeric = frame[["count", "documents", "message_share"]].apply(pd.to_numeric)
        valid = (
            np.isfinite(numeric.to_numpy()).all()
            and numeric["documents"].ge(AGGREGATE_MIN_DOCUMENTS).all()
            and numeric["count"].ge(numeric["documents"]).all()
            and numeric["count"].mod(1).eq(0).all()
            and numeric["documents"].mod(1).eq(0).all()
            and numeric["message_share"].between(0, 1).all()
            and (count_mode != "messages"
                 or numeric["count"].eq(numeric["documents"]).all())
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("EDA aggregate word table has invalid counts.") from exc
    if not valid or frame.duplicated(["label", "word"]).any():
        raise ValueError("EDA aggregate word table has invalid counts or duplicate words.")
    frame[["count", "documents", "message_share"]] = numeric
    return frame.groupby("label", sort=False).head(top_n).reset_index(drop=True)
