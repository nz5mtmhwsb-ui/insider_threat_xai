import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os
import sys

# Ensure root folder is accessible
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.feature_engineering import preprocess_and_split

st.set_page_config(page_title="Insider Threat XAI", layout="wide")

st.title("Insider Threat Detection & XAI Dashboard")
st.markdown("An Explainable AI framework for identifying and interpreting malicious corporate behavior.")


@st.cache_resource
def load_resources():
    model_path = "outputs/models/insider_threat_model.pkl"
    model = joblib.load(model_path)
    _, X_test, _, y_test = preprocess_and_split()
    explainer = shap.TreeExplainer(model)
    return model, X_test, y_test, explainer


try:
    model, X_test, y_test, explainer = load_resources()
    st.sidebar.success("Model & Data Loaded Successfully")
except Exception as e:
    st.error(f"Error loading model resources: {e}")
    st.stop()

# Sidebar - Record Selection
st.sidebar.header("User Log Selector")
sample_index = st.sidebar.number_input(
    "Select Log Record Index",
    min_value=0,
    max_value=len(X_test) - 1,
    value=0,
    step=1
)

# Extract selected record
selected_sample = X_test.iloc[[sample_index]]
actual_label = y_test.iloc[sample_index]
prediction_prob = model.predict_proba(selected_sample)[0][1]
prediction_class = int(prediction_prob > 0.5)

# Display Key Metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(
        label="Threat Assessment",
        value="MALICIOUS THREAT" if prediction_class == 1 else "NORMAL ACTIVITY"
    )
with col2:
    st.metric(
        label="Threat Probability Score",
        value=f"{prediction_prob * 100:.2f}%"
    )
with col3:
    st.metric(
        label="Actual Ground Truth Label",
        value="Malicious (1)" if actual_label == 1 else "Normal (0)"
    )

st.divider()

# Explainability Section
st.subheader("Explainable AI (XAI) Attribution for Selected Log")

shap_values_sample = explainer(selected_sample)

fig, ax = plt.subplots(figsize=(8, 4))
if len(shap_values_sample.shape) == 3:
    shap.plots.waterfall(shap_values_sample[0, :, 1], show=False)
else:
    shap.plots.waterfall(shap_values_sample[0], show=False)

st.pyplot(fig)

st.divider()

# Summary Plot
st.subheader("Global Feature Importance Summary")
if os.path.exists("outputs/figures/shap_summary.png"):
    st.image("outputs/figures/shap_summary.png", caption="Top Features Driving Model Predictions Across All Samples")