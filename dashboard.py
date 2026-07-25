"""
Day 9: Streamlit dashboard for the Multimodal Clinical Risk Prediction system.

IMPORTANT: The FastAPI server (app.py) must already be running before you
start this — this dashboard is a separate process that calls the API over
HTTP, it does not load the model itself.

Run with:
    streamlit run dashboard.py
"""

import base64
import json

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Clinical Risk Prediction", layout="wide")
st.title("Multimodal Clinical Risk Prediction")
st.caption(
    "Fuses tabular vitals/labs with chest X-ray imaging to produce a risk "
    "score, explainability visualization, and auto-generated summary."
)

# -----------------------------
# Sidebar: tabular inputs
# -----------------------------
st.sidebar.header("Patient Vitals & Labs")

age = st.sidebar.number_input("Age", min_value=1, max_value=120, value=55)
sex = st.sidebar.selectbox("Sex", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
cp = st.sidebar.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3])
trestbps = st.sidebar.number_input("Resting BP (trestbps)", min_value=50, max_value=250, value=130)
chol = st.sidebar.number_input("Cholesterol (chol)", min_value=100, max_value=600, value=250)
fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 (fbs)", options=[0, 1])
restecg = st.sidebar.selectbox("Resting ECG (restecg)", options=[0, 1, 2])
thalach = st.sidebar.number_input("Max Heart Rate (thalach)", min_value=50, max_value=250, value=150)
exang = st.sidebar.selectbox("Exercise Induced Angina (exang)", options=[0, 1])
oldpeak = st.sidebar.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.5, step=0.1)
slope = st.sidebar.selectbox("Slope", options=[0, 1, 2])
ca = st.sidebar.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3])
thal = st.sidebar.selectbox("Thal", options=[0, 1, 2, 3])

# -----------------------------
# Main area: image upload
# -----------------------------
st.subheader("Chest X-Ray")
uploaded_image = st.file_uploader("Upload a chest X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    st.image(uploaded_image, caption="Uploaded X-ray", width=300)

run_button = st.button("Run Risk Assessment", type="primary", disabled=(uploaded_image is None))

# -----------------------------
# Call the API and display results
# -----------------------------
if run_button and uploaded_image is not None:
    tabular_data = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
    }

    with st.spinner("Running fusion model..."):
        try:
            response = requests.post(
                API_URL,
                data={"tabular_json": json.dumps(tabular_data)},
                files={"image": (uploaded_image.name, uploaded_image.getvalue(), uploaded_image.type)},
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
        except requests.exceptions.ConnectionError:
            st.error(
                "Could not reach the API server. Make sure app.py is "
                "running (uvicorn app:app --port 8000) in a separate terminal."
            )
            st.stop()
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()

    st.success("Assessment complete")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Risk Assessment")
        risk_label = result["risk_label"]
        prob = result["probability_critical"]

        if risk_label == "Critical":
            st.metric("Risk Level", "Critical", delta=f"{prob:.1%} probability", delta_color="inverse")
        else:
            st.metric("Risk Level", "Low", delta=f"{(1 - prob):.1%} confidence", delta_color="normal")

        st.progress(prob if risk_label == "Critical" else (1 - prob))
        st.write(result["summary"])

    with col2:
        st.subheader("Grad-CAM: Model Attention")
        gradcam_bytes = base64.b64decode(result["gradcam_overlay_base64"])
        st.image(gradcam_bytes, caption="Regions the model focused on for this prediction", width=350)

    st.divider()
    st.caption(
        "This tool is a portfolio/demo project and is NOT a medical device. "
        "Tabular and imaging data are drawn from separate public datasets and "
        "synthetically paired for demonstration purposes — see project README "
        "for full methodology and limitations."
    )
