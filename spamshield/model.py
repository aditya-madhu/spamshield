"""Data preparation and inference shared by training and the Streamlit app.

The model is a scikit-learn Pipeline containing the fitted TF-IDF vectorizer
and classifier. Never load a joblib file from an untrusted source.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Iterable
import unicodedata

import joblib
import numpy as np
import pandas as pd

MAX_MESSAGE_LENGTH = 5000
SCHEMA_VERSION = 1


def normalize_message(message: str) -> str:
    """Normalize Unicode compatibility forms and collapse whitespace.

    Case, digits, punctuation, links and stopwords are retained here. TF-IDF
    lowercases its own features. The same function is used during inference.
    """
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", message)).strip()


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read, repair and deduplicate the supplied labelled SMS dataset.

    ``v1/v2`` and ``label/message`` column pairs are supported. Nonempty
    ``Unnamed: ...`` fields following v2 are message fragments, joined with
    commas before normalization. Duplicate keys ignore case and whitespace;
    all rows in groups that have conflicting labels are excluded.
    """
    path = Path(path)
    encoding = "utf-8"
    try:
        raw = pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
    except UnicodeDecodeError:
        encoding = "latin-1"
        raw = pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)

    if {"v1", "v2"}.issubset(raw.columns):
        label_col, message_col = "v1", "v2"
        message_position = raw.columns.get_loc(message_col)
        fragment_columns = [
            col for col in raw.columns[message_position + 1 :]
            if str(col).startswith("Unnamed:")
        ]
    elif {"label", "message"}.issubset(raw.columns):
        label_col, message_col = "label", "message"
        fragment_columns = []
    else:
        raise ValueError("Dataset must contain v1/v2 or label/message columns.")

    labels = raw[label_col].str.strip().str.casefold()
    repaired = pd.Series(False, index=raw.index)
    messages = raw[message_col].copy()
    for column in fragment_columns:
        nonempty = raw[column].str.strip().ne("")
        repaired |= nonempty
        messages.loc[nonempty] = messages.loc[nonempty] + "," + raw.loc[nonempty, column]

    data = pd.DataFrame({
        "label": labels,
        "message": messages.map(normalize_message),
        "_source_row_index": raw.index,
    })
    valid_label = data["label"].isin(["ham", "spam"])
    invalid_count = int((~valid_label).sum())
    data = data.loc[valid_label].copy()
    nonempty = data["message"].str.len().gt(0)
    empty_count = int((~nonempty).sum())
    data = data.loc[nonempty].copy()
    data["_key"] = data["message"].str.casefold()

    label_counts = data.groupby("_key")["label"].nunique()
    conflicting_keys = set(label_counts[label_counts > 1].index)
    conflicts = data["_key"].isin(conflicting_keys)
    conflict_count = int(conflicts.sum())
    data = data.loc[~conflicts].copy()
    duplicate_count = int(data.duplicated("_key").sum())
    data = data.drop_duplicates("_key", keep="first").reset_index(drop=True)
    source_rows = [int(x) for x in data["_source_row_index"]]
    data = data[["label", "message"]]

    audit = {
        "source_filename": path.name,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_encoding": encoding,
        "raw_rows": len(raw),
        "cleaned_rows": len(data),
        "repaired_rows": int(repaired.sum()),
        "duplicate_rows_removed": duplicate_count,
        "conflicting_label_rows_removed": conflict_count,
        "invalid_label_rows_removed": invalid_count,
        "empty_message_rows_removed": empty_count,
        "original_class_counts": {k: int(v) for k, v in labels.value_counts().items()},
        "class_counts": {k: int(v) for k, v in data["label"].value_counts().items()},
        "deduplication": "NFKC normalization, collapsed whitespace and case-insensitive message text; conflicting groups removed before duplicates.",
        "source_row_indices": source_rows,
    }
    return data, audit


def load_bundle(path: str | Path) -> dict:
    """Load the trusted bundled model and check its public contract."""
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict) or bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported model bundle. Retrain with python train.py.")
    pipeline = bundle.get("pipeline")
    if pipeline is None or not hasattr(pipeline, "predict_proba"):
        raise ValueError("Model bundle does not contain a probability classifier.")
    if set(pipeline.classes_) != {"ham", "spam"}:
        raise ValueError("Model must contain ham and spam classes.")
    return bundle


def predict_messages(bundle: dict, messages: Iterable[str]) -> pd.DataFrame:
    """Return normalized messages, labels and raw (uncalibrated) spam scores.

    Invalid input raises ValueError instead of silently treating blank or
    truncated content as ham. No input text is written to disk by this function.
    """
    if isinstance(messages, (str, bytes)):
        raise ValueError("Pass a list of messages, not one string.")
    items = list(messages)
    if not items:
        return pd.DataFrame({
            "message": pd.Series(dtype="str"),
            "prediction": pd.Series(dtype="str"),
            "spam_score": pd.Series(dtype="float64"),
        })
    invalid_types = [i for i, msg in enumerate(items) if not isinstance(msg, str)]
    if invalid_types:
        raise ValueError(f"Messages must be text; invalid row indices: {invalid_types[:10]}.")
    normalized = [normalize_message(msg) for msg in items]
    empty = [i for i, msg in enumerate(normalized) if not msg]
    if empty:
        raise ValueError(f"Messages cannot be empty; invalid row indices: {empty[:10]}.")
    long = [i for i, msg in enumerate(items) if len(msg) > MAX_MESSAGE_LENGTH]
    long += [i for i, msg in enumerate(normalized) if len(msg) > MAX_MESSAGE_LENGTH]
    if long:
        raise ValueError(
            f"Messages must be at most {MAX_MESSAGE_LENGTH:,} characters; "
            f"invalid row indices: {sorted(set(long))[:10]}."
        )
    pipeline = bundle["pipeline"]
    spam_index = list(pipeline.classes_).index("spam")
    scores = pipeline.predict_proba(normalized)[:, spam_index]
    threshold = float(bundle.get("metadata", {}).get("decision_threshold", 0.5))
    return pd.DataFrame({
        "message": normalized,
        "prediction": np.where(scores >= threshold, "spam", "ham"),
        "spam_score": scores,
    })
