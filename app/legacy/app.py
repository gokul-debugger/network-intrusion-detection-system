"""Cloud-safe adapter around the unchanged original notebook models."""

import logging
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS
from src.dashboard_inputs import demo_log, parse_log_upload, safe_csv
from src.legacy_dashboard import CLASSES, load_legacy_bundle
from src.web_traffic import requests_per_minute, summarize_traffic, top_values


@st.cache_resource
def release():
    return load_legacy_bundle()


st.set_page_config(page_title="Intrusion Monitor | Original edition", layout="wide")
st.title("Network Intrusion Detection System")
st.caption("ORIGINAL EDITION | NSL-KDD | HistGradientBoosting notebook models")
st.info("Historical benchmark demonstration, not a production intrusion detection system.")
try:
    bundle = release()
except Exception:
    logging.getLogger(__name__).exception("Original-model release initialization failed")
    st.error("The original-model release could not be loaded. Check deployment dependencies and assets.")
    st.stop()

model_tab, traffic_tab = st.tabs(["NSL-KDD Model Demo", "Web Traffic Demo"])
with model_tab:
    examples = bundle.examples
    selected = st.selectbox("Example connection", range(len(examples)),
                            format_func=lambda index: f"Row {index} - actual: {examples.loc[index, 'attack_category']}")
    row = examples.loc[[selected], FEATURE_COLUMNS]
    prediction = bundle.predict(row).iloc[0]
    left, right = st.columns(2)
    with left:
        st.subheader("Binary Detection")
        st.metric("Prediction", "Attack" if prediction.binary_prediction else "Normal")
        st.caption(f"Actual: {'Attack' if examples.loc[selected, 'binary_label'] else 'Normal'}")
        probabilities = pd.DataFrame({"class": ["Normal", "Attack"],
                                      "probability": [prediction.binary_p_0, prediction.binary_p_1]})
        st.bar_chart(probabilities, x="class", y="probability")
    with right:
        st.subheader("Attack Category")
        st.metric("Prediction", prediction.multiclass_prediction.upper())
        st.caption(f"Actual category: {examples.loc[selected, 'attack_category']} | Attack type: {examples.loc[selected, 'attack_type']}")
        probabilities = pd.DataFrame({"class": CLASSES["multiclass"],
                                      "probability": [prediction[f"multiclass_p_{label}"] for label in CLASSES["multiclass"]]})
        st.bar_chart(probabilities, x="class", y="probability")
    with st.expander("Connection Features"):
        st.dataframe(row.T.rename(columns={selected: "value"}).astype(str), width="stretch")
    st.download_button("Download comparison inputs", safe_csv(examples[FEATURE_COLUMNS]),
                       file_name="original_demo_connections.csv", mime="text/csv", icon=":material/download:")
    st.caption("Ten original demonstration rows, not an accuracy sample. U2R is not represented.")

with traffic_tab:
    st.subheader("Web Access-Log Demo")
    st.caption("Synthetic requests only. Original rule scoring, not model predictions or live website monitoring.")
    if st.button("Refresh demo traffic", icon=":material/refresh:"):
        st.session_state["legacy_log_seed"] = st.session_state.get("legacy_log_seed", 42) + 1
    traffic, _ = parse_log_upload(demo_log(seed=st.session_state.get("legacy_log_seed", 42)))
    summary = summarize_traffic(traffic)
    columns = st.columns(4)
    for column, label, value in zip(columns, ["Requests", "Unique IPs", "Error Rate", "High Risk"],
                                     [summary["requests"], summary["unique_ips"], f"{summary['error_rate']:.1%}", summary["high_risk_requests"]]):
        column.metric(label, value)
    left, right = st.columns(2)
    with left:
        st.subheader("Requests Per Minute")
        st.line_chart(requests_per_minute(traffic), x="minute", y="requests")
        st.subheader("Top IPs")
        st.dataframe(top_values(traffic, "ip"), hide_index=True, width="stretch")
    with right:
        st.subheader("Risk Levels")
        st.bar_chart(top_values(traffic, "risk_level"), x="risk_level", y="count")
        st.subheader("Suspicious Paths")
        st.dataframe(traffic.loc[traffic.is_suspicious_path,
                                 ["timestamp", "ip", "method", "path", "status", "risk_score"]].tail(15),
                     hide_index=True, width="stretch")

with st.sidebar:
    st.subheader("Original edition")
    st.caption("The original models and decision policy are preserved. This hosted adapter has no server file controls.")
    st.link_button("Original source", "https://github.com/gokul-debugger/network-intrusion-detection-system/tree/legacy/nsl-kdd",
                   icon=":material/code:")
