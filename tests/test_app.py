"""Meaningful app and CSV regressions, using Streamlit's headless test API."""
import io
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import analyze_batch, export_predictions_csv, read_uploaded_csv
from spamshield.model import load_bundle

ROOT = Path(__file__).resolve().parents[1]


def test_csv_roundtrip_preserves_blank_literal_na_and_comma_text():
    frame = read_uploaded_csv(b'message\n"hello, friend"\nNA\n000123\n\n')
    assert frame.message.tolist() == ["hello, friend", "NA", "000123", ""]
    with pytest.raises(ValueError, match="more fields"):
        read_uploaded_csv(b'message\nhello, friend\nhello again\n')


def test_batch_keeps_invalid_rows_and_export_sanitizes_only_download():
    bundle = load_bundle(ROOT / "artifacts" / "model.joblib")
    messages = pd.Series(["Lunch at one?", "", "x" * 5001, "\ufb03" * 2000, "=1+1"])
    result = analyze_batch(bundle, messages)
    assert len(result) == len(messages)
    assert result.message.tolist() == messages.tolist()
    assert result.loc[[0, 4], "status"].eq("Analyzed").all()
    assert result.loc[[1, 2, 3], "status"].str.startswith("Skipped:").all()
    assert result.loc[[1, 2, 3], "prediction"].isna().all()
    assert result.loc[[1, 2, 3], "spam_score"].isna().all()
    downloaded = pd.read_csv(io.BytesIO(export_predictions_csv(result)), keep_default_na=False)
    assert downloaded.iloc[4].message == "'=1+1"
    assert result.iloc[4].message == "=1+1"


def test_csv_limits_fail_before_prediction():
    with pytest.raises(ValueError, match="2,000"):
        read_uploaded_csv(("message\n" + "hello\n" * 2001).encode())
    with pytest.raises(ValueError, match="empty"):
        read_uploaded_csv(b"")


def test_streamlit_initial_state_blank_input_and_real_prediction():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Check a message", "Analyze a CSV", "Explore the model",
    ]
    app.button(key="FormSubmitter:message_form-Check message").click().run()
    assert not app.exception
    assert any("Enter a message" in item.value for item in app.warning)
    app.button(key="example_prize").click().run()
    app.button(key="FormSubmitter:message_form-Check message").click().run()
    assert not app.exception
    assert any("Prediction: Spam" == item.value for item in app.warning)
    app.button(key="example_everyday").click().run()
    app.button(key="FormSubmitter:message_form-Check message").click().run()
    assert not app.exception
    assert any("Prediction: Normal (ham)" == item.value for item in app.success)
    app.button(key="clear_message").click().run()
    assert app.text_area(key="message_input").value == ""
    assert "single_result" not in app.session_state
