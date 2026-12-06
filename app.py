"""SpamShield's Streamlit interface. Run with: python -m streamlit run app.py."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from spamshield.eda import SUMMARY_COLUMNS, aggregate_word_frequencies
from spamshield.explain import explain_message
from spamshield.model import MAX_MESSAGE_LENGTH, load_bundle, normalize_message, predict_messages


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
REPORT_PATH = ROOT / "reports" / "metrics.json"
EDA_REPORT_PATH = ROOT / "reports" / "eda_aggregates.json"
MAX_BATCH_ROWS = 2_000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
EXAMPLES = {
    "Everyday message": "Please save a quiet table for our lunch after the workshop.",
    "Prize promotion": "WINNER! A free cash prize is waiting. Claim your exclusive reward now!",
}


@st.cache_resource(show_spinner="Loading the trained model...")
def get_bundle(path: str, modified_ns: int) -> dict:
    """Cache the trusted bundled model, refreshing when its file changes."""
    return load_bundle(Path(path))


@st.cache_data(show_spinner=False)
def get_report(path: str, modified_ns: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_length_analysis(path: str, modified_ns: int, metric: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    report = get_report(path, modified_ns)
    return (
        pd.DataFrame(report["length_histograms"][metric],
                     columns=["label", "bin_start", "bin_end", "messages", "share"]),
        pd.DataFrame(report["length_summary"], columns=SUMMARY_COLUMNS),
    )


@st.cache_data(show_spinner=False)
def get_word_analysis(path: str, modified_ns: int, top_n: int,
                      remove_stopwords: bool, count_mode: str) -> pd.DataFrame:
    return aggregate_word_frequencies(
        get_report(path, modified_ns), top_n=top_n,
        remove_stopwords=remove_stopwords, count_mode=count_mode,
    )


def read_uploaded_csv(contents: bytes) -> pd.DataFrame:
    """Read bounded CSV text without turning literal NA or numbers into nulls."""
    if not contents:
        raise ValueError("This file is empty. Upload a CSV with a text column.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise ValueError("Please upload a CSV smaller than 10 MB.")
    try:
        frame = pd.read_csv(
            io.BytesIO(contents), encoding="utf-8-sig", dtype=str,
            keep_default_na=False, skip_blank_lines=False, nrows=MAX_BATCH_ROWS + 1,
        )
    except UnicodeDecodeError:
        frame = pd.read_csv(
            io.BytesIO(contents), encoding="latin-1", dtype=str,
            keep_default_na=False, skip_blank_lines=False, nrows=MAX_BATCH_ROWS + 1,
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("No columns were found. Add a header such as message.") from exc
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError(
            "Some rows contain more fields than the header. Put messages containing "
            "commas inside double quotes, then upload the CSV again."
        )
    if frame.empty:
        raise ValueError("This CSV has a header but no messages to analyze.")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"Please use at most {MAX_BATCH_ROWS:,} rows per upload.")
    return frame


def analyze_batch(bundle: dict, messages: pd.Series) -> pd.DataFrame:
    """Preserve one output row per input, with explicit row-level validation."""
    values = messages.fillna("").astype(str).tolist()
    result = pd.DataFrame({
        "row": range(1, len(values) + 1),
        "message": values,
        "prediction": pd.Series([None] * len(values), dtype="object"),
        "spam_score": pd.Series([float("nan")] * len(values), dtype="float64"),
        "status": ["Not analyzed"] * len(values),
    })
    valid_indices = []
    for index, message in enumerate(values):
        normalized = normalize_message(message)
        if not normalized:
            result.at[index, "status"] = "Skipped: empty message"
        elif max(len(message), len(normalized)) > MAX_MESSAGE_LENGTH:
            result.at[index, "status"] = (
                f"Skipped: over {MAX_MESSAGE_LENGTH:,} characters after normalization"
            )
        else:
            valid_indices.append(index)
    if valid_indices:
        predictions = predict_messages(bundle, [values[i] for i in valid_indices])
        result.loc[valid_indices, "prediction"] = predictions["prediction"].to_numpy()
        result.loc[valid_indices, "spam_score"] = predictions["spam_score"].to_numpy()
        result.loc[valid_indices, "status"] = "Analyzed"
    return result


def select_message_text(frame: pd.DataFrame, column: str) -> tuple[pd.Series, int]:
    """Restore the original dataset's spillover fields when v2 is selected."""
    messages = frame[column].fillna("").astype(str).copy()
    repaired = pd.Series(False, index=frame.index)
    if column == "v2":
        position = frame.columns.get_loc(column)
        for fragment_column in frame.columns[position + 1:]:
            if not str(fragment_column).startswith("Unnamed:"):
                continue
            fragment = frame[fragment_column].fillna("").astype(str)
            present = fragment.str.strip().ne("")
            messages.loc[present] += "," + fragment.loc[present]
            repaired |= present
    return messages, int(repaired.sum())


def export_predictions_csv(results: pd.DataFrame) -> bytes:
    """Escape formula-leading spreadsheet cells without changing model input."""
    exported = results.copy()

    def safe_cell(value: object) -> object:
        if isinstance(value, str) and (
            value.lstrip().startswith(("=", "+", "-", "@"))
            or value.startswith(("\t", "\r", "\n"))
        ):
            return "'" + value
        return value

    for column in exported.select_dtypes(include="object").columns:
        exported[column] = exported[column].map(safe_cell)
    return exported.to_csv(index=False, float_format="%.6f").encode("utf-8-sig")


def use_example(name: str) -> None:
    st.session_state["message_input"] = EXAMPLES.get(name, "")
    st.session_state.pop("single_result", None)


def add_styles() -> None:
    # Static presentation only: no user content is interpolated into this HTML.
    st.markdown(
        """
        <style>
        .block-container {max-width: 1160px; padding-top: 2.3rem; padding-bottom: 3rem;}
        h1, h2, h3 {letter-spacing: -0.035em;}
        h1 {font-size: clamp(2rem, 4vw, 3.1rem) !important; line-height: 1.15 !important;}
        div[data-testid="stMetric"] {background: white; border: 1px solid #E2E8F0;
            border-radius: 14px; padding: 1rem 1.15rem;}
        div[data-testid="stMetricLabel"] {color: #59677B;}
        div[data-testid="stMetricValue"] {font-size: 1.8rem; font-weight: 650;}
        div[data-testid="stTabs"] button[role="tab"] {font-weight: 600; padding: .6rem .3rem;}
        .brand {display: flex; align-items: center; gap: .65rem; margin-bottom: 1.6rem;}
        .brand-mark {background: #0D827E; color: #fff; border-radius: 11px; padding: .45rem .55rem;
            font-size: .9rem; font-weight: 750; letter-spacing: -.04em;}
        .brand-name {font-size: 1.1rem; font-weight: 750; letter-spacing: -.03em;}
        .eyebrow {color: #0D827E; font-weight: 700; font-size: .74rem; letter-spacing: .13em;
            text-transform: uppercase; margin-bottom: .5rem;}
        .hero-subtitle {font-size: 1.05rem; line-height: 1.6; color: #59677B;
            max-width: 670px; margin-top: -.25rem; margin-bottom: 1.8rem;}
        .section-intro {color: #59677B; line-height: 1.6; margin-bottom: 1.1rem;}
        .footer-note {border-top: 1px solid #E2E8F0; color: #65738A; font-size: .8rem;
            margin-top: 2rem; padding-top: 1.1rem; line-height: 1.6;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_explanation(explanation: dict) -> None:
    st.markdown("#### What influenced this prediction?")
    if not explanation["has_known_features"]:
        st.warning(
            "None of this message's words or phrases match the model's learned vocabulary. "
            "The score comes from the model's starting value; there is no matched-text evidence "
            "to explain this prediction."
        )
    else:
        features = pd.DataFrame(explanation["top_features"])
        if not features.empty:
            features["effect"] = features["direction"].map({
                "spam": "Toward spam", "ham": "Toward normal", "neutral": "Neutral",
            })
            st.write(
                "These matched words and phrases had the largest effects on the model's score. "
                "Bars to the right push toward spam; bars to the left push toward normal."
            )
            chart = alt.Chart(features).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("contribution:Q", title="Contribution to the model's internal score"),
                y=alt.Y("feature:N", sort=features["feature"].tolist(), title=None),
                color=alt.Color(
                    "effect:N", title=None,
                    scale=alt.Scale(
                        domain=["Toward spam", "Toward normal", "Neutral"],
                        range=["#C65B31", "#0D827E", "#65738A"],
                    ),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=[
                    alt.Tooltip("feature:N", title="Word or phrase"),
                    alt.Tooltip("effect:N", title="Direction"),
                    alt.Tooltip("contribution:Q", title="Contribution", format="+.4f"),
                ],
            ).properties(height=max(160, 25 * len(features)))
            zero = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(color="#64748B").encode(x="zero:Q")
            st.altair_chart(chart + zero, width="stretch")
            st.caption(
                "Contributions are exact changes in the model's log-odds score, not percentage points. "
                "Words and overlapping two-word phrases are separate features. These associations "
                "explain the model's calculation; they do not prove that a message is fraudulent."
            )

    with st.expander("See the explanation calculation"):
        st.write(
            "Each contribution is the message's TF-IDF feature value multiplied by that feature's "
            "learned weight. Adding every contribution to the model's starting value gives its "
            "total log-odds score. A total of zero corresponds to a 50% model spam score."
        )
        equation = pd.DataFrame({
            "Component": ["Starting value (intercept)", "Features shown above",
                          "All remaining matched features", "Total log-odds"],
            "Value": [explanation["intercept"], explanation["shown_feature_contribution"],
                      explanation["remaining_contribution"], explanation["log_odds"]],
        })
        st.dataframe(
            equation, hide_index=True, width="stretch",
            column_config={"Value": st.column_config.NumberColumn(format="%+.6f")},
        )
        st.caption(
            f"Showing {len(explanation['top_features'])} of {explanation['feature_count']} "
            "matched features. All matched features are included in the total calculation."
        )
        st.download_button(
            "Download this explanation (JSON)",
            data=json.dumps(explanation, indent=2).encode("utf-8"),
            file_name="spamshield_explanation.json", mime="application/json",
            key="download_explanation",
        )


def render_single_checker(bundle: dict) -> None:
    st.subheader("Give a message a second look")
    st.write("Paste an English text message to see which class the trained model predicts.")
    st.caption("Try an example, or add your own message. Examples are not precomputed results.")
    examples = st.columns([1, 1, 0.65, 1.35])
    with examples[0]:
        st.button("Everyday message", key="example_everyday", on_click=use_example,
                  args=("Everyday message",), width="stretch")
    with examples[1]:
        st.button("Prize promotion", key="example_prize", on_click=use_example,
                  args=("Prize promotion",), width="stretch")
    with examples[2]:
        st.button("Clear", key="clear_message", on_click=use_example,
                  args=("",), width="stretch")

    with st.form("message_form", border=True):
        message = st.text_area(
            "Message to check", key="message_input", height=175,
            placeholder="Type or paste a message here...",
            max_chars=MAX_MESSAGE_LENGTH,
            help=f"Up to {MAX_MESSAGE_LENGTH:,} characters. The model was trained on short SMS messages.",
        )
        submitted = st.form_submit_button("Check message", type="primary", width="stretch")

    if submitted:
        st.session_state.pop("single_result", None)
        if not message.strip():
            st.warning("Enter a message before checking it.")
        elif len(message) > MAX_MESSAGE_LENGTH:
            st.warning(f"Please shorten the message to {MAX_MESSAGE_LENGTH:,} characters or fewer.")
        else:
            try:
                prediction = predict_messages(bundle, [message]).iloc[0].to_dict()
                st.session_state["single_result"] = prediction
            except ValueError as exc:
                st.error(str(exc))

    prediction = st.session_state.get("single_result")
    if prediction is not None:
        score = float(prediction["spam_score"])
        is_spam = prediction["prediction"] == "spam"
        explanation = None
        explanation_error = None
        try:
            explanation = explain_message(bundle, prediction["message"])
        except ValueError as exc:
            explanation_error = str(exc)
        with st.container(border=True):
            if is_spam:
                st.warning("Prediction: Spam")
            else:
                st.success("Prediction: Normal (ham)")
            if explanation is not None and not explanation["has_known_features"]:
                st.write("This is the model's starting prediction for text it cannot represent with known features.")
            elif is_spam:
                st.write("The matched text features produce a score on the spam side of the decision threshold.")
            else:
                st.write("The matched text features produce a score on the normal side of the decision threshold.")
            st.metric("Model spam score", f"{score:.1%}")
            st.progress(score)
            st.caption(
                "This is an uncalibrated model score, not a verified probability of fraud. "
                "A normal prediction does not establish that a message or link is safe."
            )
            with st.expander("Message analyzed"):
                st.text(prediction["message"])
        if explanation is not None:
            render_explanation(explanation)
        else:
            st.info(f"An exact feature explanation is unavailable for this model: {explanation_error}")

    with st.expander("How to read a prediction"):
        st.markdown(
            "**Spam** means the model score is at least 50%. **Ham** is the dataset's name "
            "for a normal message.\n\n"
            "The model learned patterns from labeled SMS examples. It can make mistakes, "
            "especially on newer scams, unfamiliar languages, or messages unlike those examples. "
            "It does not inspect websites or verify a sender's identity."
        )


def render_batch_checker(bundle: dict) -> None:
    st.subheader("Check a collection of messages")
    st.write("Upload a CSV, choose its message column, and download a result for every row.")
    st.caption(f"Up to {MAX_BATCH_ROWS:,} rows · 10 MB · {MAX_MESSAGE_LENGTH:,} characters per message")
    template = pd.DataFrame({"message": list(EXAMPLES.values())})
    st.download_button(
        "Download example CSV", data=template.to_csv(index=False).encode("utf-8"),
        file_name="spamshield_example_messages.csv", mime="text/csv", key="download_template",
    )
    upload = st.file_uploader("Choose a CSV file", type=["csv"], key="batch_upload")
    if upload is None:
        st.info("Your CSV needs a header row and a column containing the message text.")
        return
    contents = upload.getvalue()
    try:
        frame = read_uploaded_csv(contents)
    except (ValueError, pd.errors.ParserError, UnicodeError) as exc:
        st.error(f"Could not read this CSV: {exc}")
        return
    preferred = next((col for col in ["message", "text", "v2"] if col in frame.columns), frame.columns[0])
    column = st.selectbox(
        "Which column contains the messages?", list(frame.columns),
        index=list(frame.columns).index(preferred), key="message_column",
    )
    messages, repaired_count = select_message_text(frame, column)
    if repaired_count:
        st.caption(
            f"Recovered text from trailing Unnamed columns for {repaired_count:,} messages, "
            "using the same reconstruction as the training loader."
        )
    with st.expander(f"Preview input · {len(frame):,} rows", expanded=False):
        st.dataframe(frame.head(10), hide_index=True, width="stretch")

    fingerprint = hashlib.sha256(contents + column.encode("utf-8")).hexdigest()
    if st.button("Analyze all messages", type="primary", key="analyze_batch", width="stretch"):
        with st.spinner("Checking the messages..."):
            try:
                st.session_state["batch_results"] = analyze_batch(bundle, messages)
                st.session_state["batch_fingerprint"] = fingerprint
            except ValueError as exc:
                st.error(str(exc))
                st.session_state.pop("batch_results", None)
    results = st.session_state.get("batch_results")
    if results is None or st.session_state.get("batch_fingerprint") != fingerprint:
        return

    summary = st.columns(3)
    summary[0].metric("Predicted spam", f"{(results['prediction'] == 'spam').sum():,}")
    summary[1].metric("Predicted normal", f"{(results['prediction'] == 'ham').sum():,}")
    summary[2].metric("Rows skipped", f"{(results['status'] != 'Analyzed').sum():,}")
    display = results.copy()
    display["spam_score"] = display["spam_score"] * 100
    st.dataframe(
        display, hide_index=True, width="stretch",
        column_config={
            "row": st.column_config.NumberColumn("Input row", format="%d"),
            "message": st.column_config.TextColumn("Message", width="large"),
            "prediction": "Prediction",
            "spam_score": st.column_config.NumberColumn("Model spam score (%)", format="%.1f"),
            "status": "Status",
        },
    )
    st.download_button(
        "Download predictions", data=export_predictions_csv(results),
        file_name="spamshield_predictions.csv", mime="text/csv", key="download_predictions",
        type="primary",
    )
    st.caption(
        "Empty and oversized messages stay in the output with a status explaining why they were skipped. "
        "Scores in the CSV run from 0 to 1 and are uncalibrated. Formula-like text is prefixed "
        "with an apostrophe in the download so spreadsheets treat it as text."
    )


def render_eda() -> None:
    if not EDA_REPORT_PATH.exists():
        st.info("The aggregate analytics report is missing. Restore reports/eda_aggregates.json or regenerate it with a local training dataset.")
        return
    path, modified = str(EDA_REPORT_PATH), EDA_REPORT_PATH.stat().st_mtime_ns
    st.divider()
    st.markdown("### Explore patterns in the messages")
    st.write(
        "These charts use aggregate summaries of the cleaned dataset. They describe all its "
        "messages and are separate from the training and test evaluation above."
    )

    st.markdown("#### How long are the messages?")
    length_choice = st.radio(
        "Measure message length", ["Characters", "Words"], horizontal=True,
        key="eda_length_measure",
    )
    metric = "characters" if length_choice == "Characters" else "words"
    histogram, summary = get_length_analysis(path, modified, metric)
    if histogram.empty:
        st.info("No labeled messages are available for length analysis.")
    else:
        histogram["class"] = histogram["label"].map({"ham": "Normal (ham)", "spam": "Spam"})
        chart = alt.Chart(histogram).mark_bar(opacity=0.55).encode(
            x=alt.X("bin_start:Q", bin="binned", title=f"{length_choice} per message"),
            x2="bin_end:Q",
            y=alt.Y("share:Q", stack=None, title="Share of each class",
                    axis=alt.Axis(format=".0%")),
            color=alt.Color(
                "class:N", title=None,
                scale=alt.Scale(domain=["Normal (ham)", "Spam"], range=["#0D827E", "#C65B31"]),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[
                alt.Tooltip("class:N", title="Class"),
                alt.Tooltip("bin_start:Q", title="From (inclusive)", format="d"),
                alt.Tooltip("bin_end:Q", title="To (exclusive)", format="d"),
                alt.Tooltip("messages:Q", title="Messages", format=","),
                alt.Tooltip("share:Q", title="Share of class", format=".1%"),
            ],
        ).properties(height=290)
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Each class is scaled to 100%, so you can compare its shape despite the larger number "
            "of normal messages. Characters include spaces and punctuation after normalization. "
            "Words are whitespace-separated groups, including numbers and links."
        )
        display = summary[["label", "messages", f"mean_{metric}", f"median_{metric}",
                           f"p90_{metric}", f"max_{metric}"]].copy()
        display.columns = ["Class", "Messages", "Mean", "Median", "90th percentile", "Maximum"]
        display["Class"] = display["Class"].map({"ham": "Normal (ham)", "spam": "Spam"})
        st.dataframe(
            display, hide_index=True, width="stretch",
            column_config={key: st.column_config.NumberColumn(format="%.1f")
                           for key in ["Mean", "Median", "90th percentile"]},
        )
        st.caption(f"Statistics are in {metric}. The 90th percentile marks the length below which 90% of that class falls.")

    st.markdown("#### Which words appear most often?")
    controls = st.columns([1, 1.2])
    top_n = controls[0].select_slider(
        "Words per class", options=[5, 10, 15, 20, 25, 30], value=15, key="eda_top_n",
    )
    remove_stopwords = controls[1].checkbox(
        "Hide common English stop words", value=True, key="eda_remove_stopwords",
    )
    count_choice = st.radio(
        "Count words by", ["Messages containing a word", "Total word occurrences"],
        horizontal=True, key="eda_count_mode",
    )
    count_mode = "messages" if count_choice == "Messages containing a word" else "occurrences"
    frequencies = get_word_analysis(path, modified, top_n, remove_stopwords, count_mode)
    count_title = "Messages containing word" if count_mode == "messages" else "Word occurrences"
    normal_col, spam_col = st.columns(2)
    for container, label, title, color in [
        (normal_col, "ham", "Normal messages (ham)", "#0D827E"),
        (spam_col, "spam", "Spam messages", "#C65B31"),
    ]:
        with container:
            st.markdown(f"**{title}**")
            subset = frequencies[frequencies["label"] == label]
            if subset.empty:
                st.info("No words match the current display settings.")
            else:
                chart = alt.Chart(subset).mark_bar(color=color, cornerRadiusEnd=3).encode(
                    x=alt.X("count:Q", title=count_title),
                    y=alt.Y("word:N", sort=subset["word"].tolist(), title=None),
                    tooltip=[
                        alt.Tooltip("word:N", title="Word"),
                        alt.Tooltip("count:Q", title=count_title, format=","),
                        alt.Tooltip("documents:Q", title="Messages containing word", format=","),
                        alt.Tooltip("message_share:Q", title="Share of class containing word", format=".1%"),
                    ],
                ).properties(height=max(180, 21 * len(subset)))
                st.altair_chart(chart, width="stretch")
    st.caption(
        "A word counts once per message in the first mode, and every repetition in the second. "
        "Only alphabetic words with two or more letters are counted; numeric-only tokens are excluded. "
        "The public report includes only words found in at least ten messages of that class. "
        "Class sizes differ, so hover for the share of that class containing a word. "
        "The stopword filter changes these charts only; it does not change the model."
    )
    exports = st.columns(2)
    exports[0].download_button(
        "Download length statistics", data=summary.to_csv(index=False).encode("utf-8"),
        file_name="spamshield_length_statistics.csv", mime="text/csv", key="download_lengths",
    )
    exports[1].download_button(
        "Download displayed word counts", data=frequencies.to_csv(index=False).encode("utf-8"),
        file_name="spamshield_word_frequencies.csv", mime="text/csv", key="download_words",
    )


def render_model_explorer(report: dict) -> None:
    test = report["test"]
    data = report["data"]
    split = report["split"]
    st.subheader("What the model learned — and how it did")
    st.write(
        f"**{report['model_name']}** was selected using validation results, then evaluated "
        f"on **{split['test_rows']:,} held-out messages**."
    )
    metrics = st.columns(4)
    for column, label, key, help_text in [
        (metrics[0], "Test accuracy", "accuracy", "Share of all held-out messages classified correctly."),
        (metrics[1], "Spam precision", "precision", "Of messages flagged as spam, how many were actually spam?"),
        (metrics[2], "Spam recall", "recall", "Of all actual spam messages, how many did the model find?"),
        (metrics[3], "Spam F1", "f1", "A combined measure of spam precision and recall."),
    ]:
        column.metric(label, f"{test[key]:.1%}", help=help_text)
    st.caption(
        f"Always predicting normal would score {report['baseline']['accuracy']:.1%} accuracy "
        "on this test set. Precision and recall reveal what that headline number misses."
    )

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("#### Test-set predictions")
        confusion = pd.DataFrame(
            test["confusion_matrix"], index=["Actual normal", "Actual spam"],
            columns=["Predicted normal", "Predicted spam"],
        )
        st.dataframe(confusion, width="stretch")
        tn, fp = test["confusion_matrix"][0]
        fn, tp = test["confusion_matrix"][1]
        st.caption(
            f"{fp} normal messages were flagged as spam; {fn} spam messages were missed. "
            f"Correct predictions: {tn} normal and {tp} spam."
        )
    with right:
        st.markdown("#### Messages in the cleaned dataset")
        balance = pd.DataFrame({
            "Class": ["Normal (ham)", "Spam"],
            "Messages": [data["class_counts"].get("ham", 0), data["class_counts"].get("spam", 0)],
        })
        st.bar_chart(balance, x="Class", y="Messages", color="#0D827E", height=230)

    st.markdown("#### Model comparison")
    comparison = pd.DataFrame(report["selection"]["candidates"])
    comparison = comparison[["model", "precision", "recall", "f1", "accuracy"]].copy()
    comparison["Selected"] = comparison["model"] == report["selection"]["winner"]
    for key in ["precision", "recall", "f1", "accuracy"]:
        comparison[key] = comparison[key] * 100
    st.dataframe(
        comparison, hide_index=True, width="stretch",
        column_config={
            "model": "Model",
            "precision": st.column_config.NumberColumn("Spam precision (%)", format="%.2f"),
            "recall": st.column_config.NumberColumn("Spam recall (%)", format="%.2f"),
            "f1": st.column_config.NumberColumn("Spam F1 (%)", format="%.2f"),
            "accuracy": st.column_config.NumberColumn("Accuracy (%)", format="%.2f"),
        },
    )
    st.caption(
        "These are validation scores. The best spam F1 score determines the winner; "
        "spam precision breaks a tie. The test set is reserved for the final evaluation above."
    )

    render_eda()

    with st.expander("Data preparation and evaluation details"):
        audit = pd.DataFrame({
            "Step": ["Original rows", "Rows with recovered message fragments", "Duplicate rows removed",
                     "Conflicting-label rows removed", "Invalid-label rows removed",
                     "Empty-message rows removed", "Messages after cleaning"],
            "Rows": [data.get(key, 0) for key in [
                "raw_rows", "repaired_rows", "duplicate_rows_removed",
                "conflicting_label_rows_removed", "invalid_label_rows_removed",
                "empty_message_rows_removed", "cleaned_rows",
            ]],
        })
        st.dataframe(audit, hide_index=True, width="stretch")
        st.write(
            f"Initial split: {split['train_rows']:,} training, {split['validation_rows']:,} validation, "
            f"and {split['test_rows']:,} test messages. The selected model was then refitted on "
            f"the combined {split['refit_rows']:,} training and validation messages."
        )
        st.write(
            "Duplicate messages were removed before splitting. The TF-IDF text representation "
            "was learned only from each model's training portion. The final model did not train "
            "on the held-out test messages."
        )
        for note in report.get("notes", []):
            st.write(f"• {note}")
        st.download_button(
            "Download full evaluation (JSON)", data=json.dumps(report, indent=2).encode("utf-8"),
            file_name="spamshield_evaluation.json", mime="application/json", key="download_evaluation",
        )

def main() -> None:
    st.set_page_config(page_title="SpamShield · SMS spam detector", page_icon="🛡️", layout="wide")
    add_styles()
    st.markdown(
        '<div class="brand"><span class="brand-mark">SS</span>'
        '<span class="brand-name">SpamShield</span></div>'
        '<div class="eyebrow">A closer look at your inbox</div>',
        unsafe_allow_html=True,
    )
    st.title("Check a message. Understand the signal.")
    st.markdown(
        '<p class="hero-subtitle">A simple spam detector trained on labeled SMS messages. '
        'Check one message, analyze a CSV, and explore the evidence behind the model.</p>',
        unsafe_allow_html=True,
    )
    if not MODEL_PATH.exists():
        st.warning("The trained model is missing. Train it once to start checking messages.")
        st.code("python train.py --data data/spam.csv", language="bash")
        st.info("Use a local training dataset as described in data/DATASET.md, then refresh this page.")
        st.stop()
    try:
        bundle = get_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
        report = (
            get_report(str(REPORT_PATH), REPORT_PATH.stat().st_mtime_ns)
            if REPORT_PATH.exists() else bundle["metadata"]
        )
    except Exception as exc:
        st.error("The bundled model or report could not be loaded.")
        st.write("Install the project requirements, then restore the bundled model or rebuild it with a local dataset. See data/DATASET.md.")
        with st.expander("Technical details"):
            st.code(str(exc))
        st.stop()

    overview = st.columns(3)
    overview[0].metric("Messages after cleaning", f"{report['data']['cleaned_rows']:,}")
    overview[1].metric("Held-out test accuracy", f"{report['test']['accuracy']:.1%}")
    overview[2].metric("Held-out spam recall", f"{report['test']['recall']:.1%}")
    st.write("")
    check_tab, batch_tab, model_tab = st.tabs(["Check a message", "Analyze a CSV", "Explore the model"])
    with check_tab:
        render_single_checker(bundle)
    with batch_tab:
        render_batch_checker(bundle)
    with model_tab:
        render_model_explorer(report)
    st.markdown(
        '<div class="footer-note">Built for learning with English SMS data. '
        'Predictions can be wrong. This app does not save message history or add your messages to its training data.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
