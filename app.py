import pandas as pd
import streamlit as st
from thermodiag.data import make_demo_data, validate_frame
from thermodiag.modeling import fit_experiment

st.set_page_config(page_title="Thermodynamic Fault Diagnosis", layout="wide")
st.title("Diesel Engine Thermodynamic Fault Diagnosis")
st.caption("Research benchmark. Built-in scenarios are synthetic and are not field measurements.")
upload = st.sidebar.file_uploader("Upload mapped engine CSV", type=["csv"])
try:
    data = validate_frame(pd.read_csv(upload)) if upload else make_demo_data()
    with st.spinner("Training run-grouped diagnosis and severity models..."):
        result = fit_experiment(data)
    a, b, c = st.columns(3)
    a.metric("Macro F1", f"{result['macro_f1']:.3f}")
    b.metric("Noise stress Macro F1", f"{result['noise_macro_f1']:.3f}")
    c.metric("Severity MAE", f"{result['severity_mae']:.2f}")
    st.subheader("Class-wise metrics")
    st.dataframe(pd.DataFrame(result["classification_report"]).T, use_container_width=True)
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(result["confusion_matrix"], index=result["labels"], columns=result["labels"]))
    st.subheader("Most influential model features")
    st.bar_chart(pd.DataFrame(result["feature_importance"][:12], columns=["feature", "importance"]).set_index("feature"))
    st.subheader("Held-out run predictions")
    st.dataframe(result["predictions"].head(500), use_container_width=True)
except Exception as exc:
    st.error(str(exc))
