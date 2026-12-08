
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "spam_classifier.pkl"
RESULTS_PATH = BASE_DIR / "models" / "model_results.csv"

st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="wide"
)


@st.cache_resource
def load_model():
    saved_data = joblib.load(MODEL_PATH)
    vectorizer = saved_data["vectorizer"]
    model = saved_data["model"]
    return vectorizer, model


@st.cache_data
def load_results():
    return pd.read_csv(RESULTS_PATH)


vectorizer, model = load_model()
results = load_results()

st.title("📧 Email Spam Classifier")
st.write(
    "An Email Spam Detection System Using Machine Learning"
)

st.divider()

st.subheader("Model Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Selected Algorithm", "Logistic Regression")

with col2:
    best_accuracy = results["Accuracy"].max() * 100
    st.metric("Model Accuracy", f"{best_accuracy:.2f}%")

st.divider()

st.subheader("Test Your Email")

email_text = st.text_area(
    "Enter your email message below:",
    height=200,
    placeholder="Paste your email content here..."
)

if st.button("Check Email", type="primary", width="stretch"):

    if email_text.strip():

        transformed_text = vectorizer.transform([email_text])

        prediction = model.predict(transformed_text)[0]

        probabilities = model.predict_proba(transformed_text)[0]

        ham_probability = probabilities[0] * 100
        spam_probability = probabilities[1] * 100

        st.divider()

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("🚨 SPAM EMAIL DETECTED")
        else:
            st.success("✅ LEGITIMATE EMAIL (HAM)")

        st.subheader("Prediction Probabilities")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Legitimate Email (HAM)",
                f"{ham_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Spam Email",
                f"{spam_probability:.2f}%"
            )

    else:
        st.warning("Please enter an email message.")

st.divider()

st.subheader("Model Performance Comparison")

st.dataframe(
    results,
    width="stretch",
    hide_index=True
)

st.divider()

st.caption(
    "Email Spam Classifier | Machine Learning Project"
)
