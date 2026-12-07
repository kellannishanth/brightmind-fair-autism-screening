# ASD_Streamlit_App.py
# --------------------------------------------------
# Streamlit UI for ASD screening using trained model.
# - DOES NOT train or analyse bias.
# - Only loads best_model.joblib and encoders.joblib
# --------------------------------------------------

import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

MODEL_PATH = Path("best_model.joblib")
ENCODERS_PATH = Path("encoders.joblib")

st.set_page_config(
    page_title="ASD Screening",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #f7fbff; }
    .card { background: white; padding: 18px; border-radius: 12px; box-shadow: 0 4px 18px rgba(20,40,80,0.06); }
    .muted {color:#6b7280}
    .large {font-size:20px; font-weight:600}
    .kpi {font-size:28px; font-weight:700}
    </style>
    """,
    unsafe_allow_html=True,
)

# Helpers
@st.cache_data
def load_pickle_file(uploaded_file, default_path):
    if uploaded_file is not None:
        return joblib.load(uploaded_file)
    else:
       if default_path.exists():
            with open(default_path, "rb") as f:
                return joblib.load(f)
       return None


def safe_transform_label(enc, val):
    try:
        return enc.transform([val])[0]
    except Exception:
        # Try to extend classes dynamically
        try:
            enc.classes_ = np.append(enc.classes_, val)
            return enc.transform([val])[0]
        except Exception:
            return 0


# Sidebar: upload model/encoders if desired
with st.sidebar:
    st.header("ASD Screening — Model")
    st.write(
        "Upload your trained model and encoders (optional). "
        "If not provided, the app will try to load `best_model.joblib` and `encoders.joblib` from this folder."
    )
    uploaded_model = st.file_uploader("Upload model (.pkl)", type=["pkl"])
    uploaded_encoders = st.file_uploader("Upload encoders (.pkl)", type=["pkl"])
    st.markdown("---")
    st.markdown(
        "**Privacy**: Inputs are processed within this session. "
        "Avoid real personal data unless you control the deployment."
    )

# Load model & encoders
model = load_pickle_file(uploaded_model, MODEL_PATH)
encoders = load_pickle_file(uploaded_encoders, ENCODERS_PATH)

col1, col2 = st.columns([3, 1])
with col1:
    st.title("Autism Spectrum Traits — Screening Tool")
    st.markdown(
        "A professional interface for quick ASD trait screening. "
        "**This is NOT a diagnostic tool.**"
    )
    st.markdown(
        "<div class='muted'>Use the form to enter answers. Results are probabilistic estimates "
        "from a trained ML model.</div>",
        unsafe_allow_html=True,
    )
with col2:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/8/82/Medicine_symbol.svg",
        width=64,
    )

st.markdown("---")

if model is None:
    st.error(
        "No model found. Please place `best_model.joblib` in this folder "
        "or upload a model in the sidebar."
    )

# Friendly labels for the A1–A10 questions
question_map = {
    "A1_Score": "Avoids eye contact",
    "A2_Score": "Prefers to be alone",
    "A3_Score": "Repeats words or actions",
    "A4_Score": "Difficulty with social interactions",
    "A5_Score": "Delayed speech or language",
    "A6_Score": "Unusual sensory response",
    "A7_Score": "Resistance to change",
    "A8_Score": "Unusual interests",
    "A9_Score": "Unusual emotional response",
    "A10_Score": "Difficulty understanding others' feelings",
}

left_col, right_col = st.columns([2, 1])

with left_col:
    with st.form("asd_form", clear_on_submit=False):
        st.subheader("Step 1 — Basic info & questionnaire")
        info_cols = st.columns([1, 1, 1])
        age = info_cols[0].number_input("Age", min_value=1, max_value=120, value=25)
        gender_ui = info_cols[1].selectbox(
            "Gender", options=["Male", "Female", "Other", "Prefer not to say"]
        )
        jaundice_ui = info_cols[2].selectbox(
            "Jaundice at birth?", options=["No", "Yes"]
        )

        st.markdown("---")
        st.markdown(
            "<div class='large'>ASD-related questions</div>", unsafe_allow_html=True
        )

        answers = {}
        q_cols = st.columns(2)
        for i, q in enumerate([f"A{n}_Score" for n in range(1, 11)]):
            label = question_map.get(q, q)
            with q_cols[i % 2]:
                answers[q] = st.radio(
                    label,
                    options=["No", "Sometimes", "Yes"],
                    index=0,
                    key=q,
                )

        submitted = st.form_submit_button("Evaluate")

with right_col:
    st.subheader("Result & explanation")
    result_card = st.empty()
    with st.expander("How this result should be used"):
        st.write(
            "This app provides an automated screening estimate for ASD traits. "
            "It is not a clinical diagnosis. If you are concerned about the results, "
            "consult a qualified clinician."
        )

if submitted and model is not None:
    # Building feature row
    row = {}

    # Age
    row["age"] = age

    # Gender encoding in same style as training
    if gender_ui == "Male":
        row["gender"] = "m"
    elif gender_ui == "Female":
        row["gender"] = "f"
    else:
        # fall back to one category
        row["gender"] = "m"

    row["jaundice"] = "yes" if jaundice_ui == "Yes" else "no"

    # Fixed/default values for other categorical features
    row["used_app_before"] = "no"
    row["austim"] = "no"
    row["ethnicity"] = "White"
    row["relation"] = "Self"
    row["contry_of_res"] = "United States"

    # Map questionnaire answers to numeric scale (0, 0.5, 1)
    map_ans = {"No": 0.0, "Sometimes": 0.5, "Yes": 1.0}
    for k, v in answers.items():
        row[k] = map_ans.get(v, 0.0)

    # Compute "result" as total score
    row["result"] = sum(row[f"A{n}_Score"] for n in range(1, 11))

    X_input = pd.DataFrame([row])

    # Ensure columns align with model
    if hasattr(model, "feature_names_in_"):
        # Reorder and/or add missing cols
        for col in model.feature_names_in_:
            if col not in X_input.columns:
                # If some feature not in UI, fill with 0
                X_input[col] = 0
        X_input = X_input[model.feature_names_in_]

    # Apply encoders for categorical columns
    if encoders is not None and isinstance(encoders, dict):
        for col in X_input.columns:
            if col in encoders:
                enc = encoders[col]
                X_input[col] = X_input[col].apply(
                    lambda v: safe_transform_label(enc, v)
                )
    else:
        # Fallback: try numeric conversion
        for col in X_input.columns:
            try:
                X_input[col] = pd.to_numeric(X_input[col])
            except Exception:
                pass

    # Predict probability
    prob_pos = None
    pred_label = None
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_input)
            if hasattr(model, "classes_") and (1 in model.classes_):
                pos_idx = list(model.classes_).index(1)
            else:
                pos_idx = 1
            prob_pos = float(probs[0][pos_idx])
            pred_label = int(model.predict(X_input)[0])
        else:
            pred_label = int(model.predict(X_input)[0])
            prob_pos = 0.9 if pred_label == 1 else 0.1
    except Exception as e:
        st.exception(e)
        st.error(
            "Prediction failed — the uploaded model may expect different feature names."
        )

    if prob_pos is not None:
        if prob_pos < 0.33:
            level = "Low likelihood of ASD traits"
            color = "#10b981"
        elif prob_pos < 0.66:
            level = "Moderate likelihood of ASD traits"
            color = "#f59e0b"
        else:
            level = "Higher likelihood of ASD traits"
            color = "#ef4444"

        with result_card.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='kpi' style='color:{color};'>{prob_pos:.2%}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div class='muted'>Estimated probability of ASD traits — "
                f"<b>{level}</b></div>",
                unsafe_allow_html=True,
            )

            fig, ax = plt.subplots(figsize=(3, 3))
            sizes = [prob_pos, 1 - prob_pos]
            wedges, _ = ax.pie(
                sizes, startangle=90, wedgeprops=dict(width=0.4)
            )
            ax.add_artist(Circle((0, 0), 0.2, color="white"))
            ax.set_aspect("equal")
            ax.set_title("Probability")
            st.pyplot(fig)

            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.write("**Model output (for export/debug):**")
        st.write(
            {
                "predicted_label": int(pred_label),
                "predicted_probability": float(prob_pos),
            }
        )

        out = X_input.copy()
        out["predicted_label"] = int(pred_label)
        out["predicted_probability"] = float(prob_pos)
        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download result (CSV)",
            csv,
            file_name="asd_screening_result.csv",
            mime="text/csv",
        )
