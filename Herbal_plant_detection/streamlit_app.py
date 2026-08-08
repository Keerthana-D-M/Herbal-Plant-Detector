# streamlit_app.py
import streamlit as st
import numpy as np
import joblib
import cv2
from PIL import Image
from utils.feature_utils import extract_features_from_bgr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import os

st.set_page_config(page_title="HerbDetect", layout="wide", initial_sidebar_state="expanded")

MODEL_DIR = "models"
FEATURE_DIR = "features"

@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(MODEL_DIR, "herbal_svm_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    le = joblib.load(os.path.join(FEATURE_DIR, "label_encoder.pkl"))
    pca_path = os.path.join(MODEL_DIR, "pca.pkl")
    pca = joblib.load(pca_path) if os.path.exists(pca_path) else None
    return model, scaler, le, pca

st.markdown("""
<style>
.reportview-container {background: linear-gradient(180deg, #f6fff2, #ffffff);}
.header {
    display:flex; align-items:center; gap:12px;
}
.logo {
    width:64px; height:64px; border-radius:12px; background:linear-gradient(90deg,#2b8a3e,#66c07f); display:flex; align-items:center; justify-content:center; color:white; font-weight:700; font-size:28px;
}
.card { background:white; border-radius:12px; padding:16px; box-shadow:0 6px 20px rgba(0,0,0,0.06); }
</style>
""", unsafe_allow_html=True)

col1, col2 = st.columns([2,1])
with col1:
    st.markdown("<div class='header'><div class='logo'>🌿</div><div><h1>HerbDetect</h1><p style='margin:0'>Herbal Plant Detection — SVM (HOG+LBP+Color)</p></div></div>", unsafe_allow_html=True)
with col2:
    st.write("")

model, scaler, label_enc, pca = None, None, None, None
try:
    model, scaler, label_enc, pca = load_model()
except Exception as e:
    st.error("Model artifacts not found in /models. Run training first. Error: " + str(e))

st.sidebar.title("Options")
show_dashboard = st.sidebar.checkbox("Show model dashboard", value=True)
upload = st.sidebar.file_uploader("Upload an image", type=["jpg","jpeg","png"])

if upload:
    image = Image.open(upload).convert("RGB")
    st.image(image, caption="Uploaded image", width=320)
    img_arr = np.array(image)[:, :, ::-1]  # RGB -> BGR
    feats = extract_features_from_bgr(img_arr)
    feats_scaled = scaler.transform(feats.reshape(1, -1))
    if pca is not None:
        feats_scaled = pca.transform(feats_scaled)
    pred = model.predict(feats_scaled)[0]
    probs = model.predict_proba(feats_scaled)[0] if hasattr(model, "predict_proba") else None
    label = label_enc.inverse_transform([pred])[0]
    st.success(f"Predicted: **{label}**")
    if probs is not None:
        top_idx = probs.argmax()
        st.write(f"Confidence: **{probs[top_idx]*100:.2f}%**")

    # nice info card
    st.markdown(f"""
    <div class="card">
        <h3 style="margin-top:0">{label.replace('_',' ').title()}</h3>
        <p><strong>Scientific:</strong> {label.replace('_',' ').title()}</p>
        <p><strong>Uses:</strong> Add medicinal uses for each class in models/plant_info.json for richer results.</p>
    </div>
    """, unsafe_allow_html=True)

if show_dashboard:
    if os.path.exists(os.path.join(FEATURE_DIR, "X_features.npy")) and os.path.exists(os.path.join(FEATURE_DIR, "y_labels.npy")):
        X = np.load(os.path.join(FEATURE_DIR, "X_features.npy"))
        y = np.load(os.path.join(FEATURE_DIR, "y_labels.npy"))
        y_pred = None
        try:
            X_scaled = scaler.transform(X)
            if pca is not None:
                X_proc = pca.transform(X_scaled)
            else:
                X_proc = X_scaled
            y_pred = model.predict(X_proc)
            acc = accuracy_score(y, y_pred)
            st.metric("Overall Accuracy", f"{acc*100:.2f}%")
            # confusion matrix
            cm = confusion_matrix(y, y_pred)
            fig, ax = plt.subplots(figsize=(8,6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
            st.pyplot(fig)
            # class distribution
            unique, counts = np.unique(y, return_counts=True)
            import pandas as pd
            df = pd.DataFrame({"label": unique, "count": counts})
            fig2 = px.bar(df, x="label", y="count", title="Samples per class")
            st.plotly_chart(fig2, use_container_width=True)
        except Exception as e:
            st.error("Dashboard generation failed: " + str(e))
    else:
        st.info("Run generate_features.py first to produce feature arrays.")
