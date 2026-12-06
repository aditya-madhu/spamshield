"""Regression checks for honest EDA counts and the new dashboard flows."""
import json
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import select_message_text
from spamshield.eda import (
    AGGREGATE_MIN_DOCUMENTS, AGGREGATE_TOP_WORDS, FREQUENCY_COLUMNS,
    aggregate_word_frequencies, build_eda_aggregates, class_distribution,
    length_histogram, length_summary, message_lengths, word_frequencies,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def dataset():
    return pd.DataFrame({
        "label": ["ham", "ham", "spam", "spam"],
        "message": ["Tea tea now", "Tea tomorrow", "FREE free cash 123", "Free prize"],
    })


def test_word_counts_distinguish_occurrences_from_documents(dataset):
    documents = word_frequencies(dataset, count_mode="messages", remove_stopwords=False)
    occurrences = word_frequencies(dataset, count_mode="occurrences", remove_stopwords=False)
    doc_free = documents.query("label == 'spam' and word == 'free'").iloc[0]
    occurrence_free = occurrences.query("label == 'spam' and word == 'free'").iloc[0]
    assert doc_free["count"] == 2
    assert occurrence_free["count"] == 3
    assert occurrence_free["documents"] == 2
    assert doc_free["message_share"] == 1.0
    assert "123" not in occurrences.word.tolist()


def test_stopword_filter_only_changes_display_counts(dataset):
    before = dataset.copy(deep=True)
    unfiltered = word_frequencies(dataset, remove_stopwords=False)
    filtered = word_frequencies(dataset, remove_stopwords=True)
    assert "now" in unfiltered.word.tolist()
    assert "now" not in filtered.word.tolist()
    pd.testing.assert_frame_equal(dataset, before)


def test_lengths_share_normalization_and_use_explicit_word_definition():
    data = pd.DataFrame({"label": ["ham", "ham"], "message": [" A  B\n", "\ufb03 123"]})
    lengths = message_lengths(data)
    assert lengths.characters.tolist() == [3, 7]
    assert lengths.words.tolist() == [2, 2]
    summary = length_summary(data).iloc[0]
    assert summary.mean_characters == 5
    assert summary.median_characters == 5
    assert summary.max_characters == 7


def test_histogram_covers_each_message_with_shared_bins(dataset):
    histogram = length_histogram(dataset, metric="characters", bins=4)
    assert histogram.groupby("label").messages.sum().to_dict() == {"ham": 2, "spam": 2}
    for label in ("ham", "spam"):
        assert histogram.loc[histogram.label == label, "share"].sum() == pytest.approx(1.0)
    normal_edges = histogram.loc[histogram.label == "ham", ["bin_start", "bin_end"]].values.tolist()
    spam_edges = histogram.loc[histogram.label == "spam", ["bin_start", "bin_end"]].values.tolist()
    assert normal_edges == spam_edges


def test_empty_dataset_returns_valid_empty_analyses():
    empty = pd.DataFrame(columns=["label", "message"])
    assert length_summary(empty).empty
    assert length_histogram(empty).empty
    assert word_frequencies(empty).empty
    assert class_distribution(empty).messages.tolist() == [0, 0]
    assert class_distribution(empty).share.tolist() == [0.0, 0.0]


def test_aggregate_builder_preserves_counts_and_suppresses_rare_words():
    # Repeating one unusual token many times must not make it publishable.
    messages = ["Tea now welcome"] * 12 + ["Free free prize now"] * 12
    messages[0] += " raremarker" * 100 + " 123"
    data = pd.DataFrame({"label": ["ham"] * 12 + ["spam"] * 12, "message": messages})
    before = data.copy(deep=True)
    report = build_eda_aggregates(data)
    assert report == build_eda_aggregates(data.sample(frac=1, random_state=7))
    pd.testing.assert_frame_equal(data, before)
    assert report["schema_version"] == 1
    assert report["cleaned_rows"] == 24
    assert report["methodology"]["minimum_documents_per_word"] == 10
    assert report["methodology"]["max_words_per_class"] == 30
    assert report["length_summary"] == length_summary(data).to_dict(orient="records")
    for metric in ("characters", "words"):
        assert report["length_histograms"][metric] == length_histogram(
            data, metric,
        ).to_dict(orient="records")
    documents = aggregate_word_frequencies(report, remove_stopwords=False)
    occurrences = aggregate_word_frequencies(
        report, remove_stopwords=False, count_mode="occurrences",
    )
    doc_free = documents.query("label == 'spam' and word == 'free'").iloc[0]
    occurrence_free = occurrences.query("label == 'spam' and word == 'free'").iloc[0]
    assert doc_free["count"] == doc_free["documents"] == 12
    assert occurrence_free["count"] == 24
    assert occurrence_free["documents"] == 12
    assert occurrence_free["message_share"] == 1.0
    assert "now" in documents.word.tolist()
    assert "now" not in aggregate_word_frequencies(report).word.tolist()
    serialized = json.dumps(report, sort_keys=True, allow_nan=False)
    assert "raremarker" not in serialized
    assert '"word": "123"' not in serialized
    assert all(message not in serialized for message in data.message)
    assert "source_row_index" not in serialized
    assert "cleaned_row_index" not in serialized


def test_aggregate_builder_handles_empty_data_without_nan():
    report = build_eda_aggregates(pd.DataFrame(columns=["label", "message"]))
    assert report["cleaned_rows"] == 0
    assert report["length_summary"] == []
    assert report["length_histograms"] == {"characters": [], "words": []}
    for mode in ("messages", "occurrences"):
        for remove_stopwords in (True, False):
            result = aggregate_word_frequencies(
                report, count_mode=mode, remove_stopwords=remove_stopwords,
            )
            assert result.empty
            assert result.columns.tolist() == FREQUENCY_COLUMNS
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("options", [
    {"top_n": 0}, {"top_n": 31}, {"top_n": True},
    {"remove_stopwords": "yes"}, {"count_mode": "unknown"},
])
def test_aggregate_reader_rejects_invalid_display_options(options):
    with pytest.raises(ValueError):
        aggregate_word_frequencies({"schema_version": 1}, **options)


def test_aggregate_reader_rejects_wrong_schema_and_raw_record_columns():
    with pytest.raises(ValueError, match="schema"):
        aggregate_word_frequencies({"schema_version": 2})
    with pytest.raises(ValueError, match="missing"):
        aggregate_word_frequencies({"schema_version": 1})
    report = {"schema_version": 1, "word_frequencies": {
        "messages": {"stopwords_hidden": [{"message": "An individual record"}]},
    }}
    with pytest.raises(ValueError, match="columns"):
        aggregate_word_frequencies(report)


def test_shipped_aggregates_match_record_counts_and_support_all_controls():
    report = json.loads((ROOT / "reports" / "eda_aggregates.json").read_text())
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    counts = metrics["data"]["class_counts"]
    assert set(report) == {
        "schema_version", "cleaned_rows", "class_distribution", "length_summary",
        "length_histograms", "word_frequencies", "methodology",
    }
    assert report["cleaned_rows"] == sum(counts.values())
    assert {row["label"]: row["messages"] for row in report["class_distribution"]} == counts
    assert {row["label"]: row["messages"] for row in report["length_summary"]} == counts
    for metric in ("characters", "words"):
        histogram = pd.DataFrame(report["length_histograms"][metric])
        assert histogram.groupby("label").messages.sum().to_dict() == counts
        for label in ("ham", "spam"):
            assert histogram.loc[histogram.label == label, "share"].sum() == pytest.approx(1)
    for mode in ("messages", "occurrences"):
        for remove_stopwords in (True, False):
            full = aggregate_word_frequencies(
                report, AGGREGATE_TOP_WORDS, remove_stopwords, mode,
            )
            assert full.columns.tolist() == FREQUENCY_COLUMNS
            assert full.groupby("label").size().le(AGGREGATE_TOP_WORDS).all()
            assert full.documents.ge(AGGREGATE_MIN_DOCUMENTS).all()
            assert full.word.str.fullmatch(r"[^\W\d_]{2,}").all()
            for row in full.itertuples():
                assert row.message_share == pytest.approx(row.documents / counts[row.label])
            for top_n in (5, 10, 15, 20, 25, 30):
                selected = aggregate_word_frequencies(report, top_n, remove_stopwords, mode)
                pd.testing.assert_frame_equal(
                    selected, full.groupby("label", sort=False).head(top_n).reset_index(drop=True),
                )


def test_batch_v2_reconstructs_fragments_without_changing_other_columns():
    frame = pd.DataFrame({
        "v2": ["hello", "prize"], "Unnamed: 2": ["friend", ""],
        "Unnamed: 3": ["call me", ""], "notes": ["ignored", "ignored"],
    })
    selected, repaired = select_message_text(frame, "v2")
    assert selected.tolist() == ["hello,friend,call me", "prize"]
    assert repaired == 1
    assert frame.v2.tolist() == ["hello", "prize"]
    notes, repaired = select_message_text(frame, "notes")
    assert notes.tolist() == ["ignored", "ignored"]
    assert repaired == 0


def test_eda_controls_and_explanations_render_without_errors():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert not any(expander.label == "Explore the labeled dataset" for expander in app.expander)
    app.radio(key="eda_length_measure").set_value("Words").run()
    app.radio(key="eda_count_mode").set_value("Total word occurrences").run()
    app.checkbox(key="eda_remove_stopwords").uncheck().run()
    app.select_slider(key="eda_top_n").set_value(30).run()
    assert not app.exception
    app.button(key="example_prize").click().run()
    app.button(key="FormSubmitter:message_form-Check message").click().run()
    assert not app.exception
    assert any("What influenced this prediction?" in text.value for text in app.markdown)
    app.text_area(key="message_input").set_value("qzxvzzq qqqzzzxv")
    app.button(key="FormSubmitter:message_form-Check message").click().run()
    assert not app.exception
    assert any("learned vocabulary" in message.value for message in app.warning)
