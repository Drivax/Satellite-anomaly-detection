"""Local viewer for completed real OPS-SAT experiments."""
from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="OPS-SAT Telemetry anomaly review", layout="wide")
st.title("OPS-SAT - Telemetry anomaly review")
st.caption("Real ESA spacecraft telemetry. Offline classification of complete annotated segments.")
out = ROOT / "outputs" / "opssat"
if not (out / "manifest.json").exists():
    st.info("Run the experiment first: python -m src.opssat.run")
    st.stop()
manifest = json.loads((out / "manifest.json").read_text())
st.warning("Selected excerpts, not a continuous mission stream. These results do not establish early warning, false alerts per day or deployment readiness.")
summary = pd.read_csv(out / "summary.csv")
predictions = pd.read_csv(out / "predictions.csv")
protocol = st.sidebar.selectbox("Evaluation", ["official", "chronological"])
features = st.sidebar.selectbox("Features", ["full", "shape"])
st.sidebar.caption("Official: provider split. Chronological: January fit, June test, separate calibration.")
view = summary[(summary.protocol == protocol) & (summary.feature_set == features)]
st.subheader("Measured performance")
st.dataframe(view[["model", "average_precision", "recall", "false_positive_rate", "f1"]].set_index("model").style.format("{:.3f}"))
st.caption("Five training-seed means. Threshold target: 5% of normal calibration segments. Test rates may differ.")
st.image(str(out / "figures" / "performance.png"))
st.subheader("Review a real segment")
model = st.selectbox("Detector", sorted(predictions.model.unique()))
seed = st.selectbox("Training seed", sorted(predictions.seed.unique()))
rows = predictions[(predictions.protocol == protocol) & (predictions.feature_set == features)
                   & (predictions.model == model) & (predictions.seed == seed)].copy()
kind = st.radio("Cases", ["All", "Missed anomalies", "False alerts", "Detected anomalies"], horizontal=True)
if kind == "Missed anomalies":
    rows = rows[rows.anomaly.eq(1) & rows.prediction.eq(0)]
elif kind == "False alerts":
    rows = rows[rows.anomaly.eq(0) & rows.prediction.eq(1)]
elif kind == "Detected anomalies":
    rows = rows[rows.anomaly.eq(1) & rows.prediction.eq(1)]
st.caption(f"{len(rows)} segments in this view")
if len(rows):
    sid = st.selectbox("Segment", rows.segment.tolist())
    row = rows[rows.segment.eq(sid)].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Annotation", "Anomalous" if row.anomaly else "Normal")
    c2.metric("Decision", "Alert" if row.prediction else "No alert")
    c3.metric("Score / threshold", f"{row.score:.4g} / {row.threshold:.4g}")
    path = ROOT / "data" / "opssat" / "segments.csv"
    if path.exists():
        @st.cache_data
        def raw_segments(path_string):
            return pd.read_csv(path_string)
        raw = raw_segments(str(path))
        raw = raw[raw.segment.eq(sid)].sort_values("timestamp")
        st.plotly_chart(px.line(raw, x="timestamp", y="value", title=f"{row.channel} / Segment {sid}"), width="stretch")
        st.caption("Native recorded values; sensor type and units are not inferred from channel codes.")
    else:
        st.info("Download the pinned data to inspect the raw signal.")
st.subheader("Sensitivity and provenance")
st.image(str(out / "figures" / "robustness.png"))
st.caption("These are feature-space sensitivities, not physical fault simulations.")
st.json({"dataset_doi": manifest["data"]["doi"], "license": manifest["data"]["license"],
         "segments": manifest["segments"], "completed_utc": manifest["completed_utc"],
         "source_files_hashed": len(manifest["source_sha256"])})
st.download_button("Download report", (out / "REPORT.md").read_text(encoding="utf-8"), file_name="OPS-SAT-report.md")
