# app.py (cleaned, fixed & stable)

from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash
import os
import uuid
import joblib
import numpy as np
import cv2
from werkzeug.utils import secure_filename
from utils.feature_utils import extract_features_from_bgr
from PIL import Image

# -----------------------------------
# PATHS
# -----------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURE_DIR = os.path.join(BASE_DIR, "features")

ALLOWED_EXT = {"png", "jpg", "jpeg"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = "replace-with-secret"

# Lazy-loaded artifacts
model = None
scaler = None
label_enc = None
pca = None


# -----------------------------------
# LOAD ARTIFACTS
# -----------------------------------
def load_artifacts():
    global model, scaler, label_enc, pca

    if model and scaler and label_enc:
        return True

    try:
        model_path = os.path.join(MODEL_DIR, "herbal_svm_model.pkl")
        scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
        pca_path = os.path.join(MODEL_DIR, "pca.pkl")

        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            print("❌ Missing model/scaler.")
            return False

        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        # possible label encoder locations
        encoder_candidates = [
            os.path.join(FEATURE_DIR, "label_encoder.pkl"),
            os.path.join(MODEL_DIR, "label_encoder.pkl"),
            os.path.join(FEATURE_DIR, "classes.pkl"),
            os.path.join(MODEL_DIR, "classes.pkl"),
        ]

        label_path = next((p for p in encoder_candidates if os.path.exists(p)), None)

        if label_path is None:
            print("❌ No label encoder found.")
            return False

        label_enc = joblib.load(label_path)

        # Load PCA if exists
        pca = joblib.load(pca_path) if os.path.exists(pca_path) else None

        print("✅ Artifacts loaded successfully:")
        print(f"   - Model: {model.__class__.__name__}")
        print(f"   - Scaler loaded")
        print(f"   - Label encoder: {label_path}")
        print(f"   - PCA: {'Loaded' if pca else 'Not used'}")

        return True

    except Exception as e:
        print("❌ Error loading artifacts:", e)
        return False


# -----------------------------------
# HELPERS
# -----------------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# -----------------------------------
# ROUTES
# -----------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "image" not in request.files:
        flash("No file uploaded.")
        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":
        flash("No selected file.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Allowed file types: png, jpg, jpeg")
        return redirect(url_for("index"))

    # Save image
    safe_name = secure_filename(file.filename)
    unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
    save_path = os.path.join(UPLOAD_FOLDER, unique_name)

    try:
        file.save(save_path)
    except Exception as e:
        print("❌ Image save error:", e)
        flash("Could not save file.")
        return redirect(url_for("index"))

    # Load model & tools
    if not load_artifacts():
        flash("Model files missing. Check server logs.")
        return redirect(url_for("index"))

    # Read and preprocess image
    img_bgr = cv2.imread(save_path)
    if img_bgr is None:
        flash("Image cannot be read. Try another image.")
        return redirect(url_for("index"))

    # Extract features
    try:
        feats = extract_features_from_bgr(img_bgr)
        feats = np.array(feats).reshape(1, -1)
        print(f"DEBUG: Extracted Feature Shape: {feats.shape}")
    except Exception as e:
        print("❌ Feature extraction error:", e)
        flash("Feature extraction failed.")
        return redirect(url_for("index"))

    # Scale
    try:
        feats_scaled = scaler.transform(feats)
        print(f"DEBUG: Scaled Feature Shape: {feats_scaled.shape}")
    except Exception as e:
        print("❌ Scaler error:", e)
        flash("Scaling failed. Model mismatch.")
        return redirect(url_for("index"))

    # PCA (optional)
    if pca:
        try:
            feats_scaled = pca.transform(feats_scaled)
        except:
            flash("PCA dimension mismatch.")
            return redirect(url_for("index"))

    # Predict
    try:
        pred_raw = model.predict(feats_scaled)[0]
        print(f"DEBUG: Raw Prediction Index: {pred_raw}")
    except Exception as e:
        print("❌ Prediction error:", e)
        flash("Model could not predict.")
        return redirect(url_for("index"))

    # Confidence
    conf = None
    if hasattr(model, "predict_proba"):
        try:
            conf = float(np.max(model.predict_proba(feats_scaled)))
        except:
            pass

    # Decode label
    try:
        if isinstance(pred_raw, str):
            label = pred_raw
        elif hasattr(label_enc, "inverse_transform"):
            label = label_enc.inverse_transform([pred_raw])[0]
        else:
            label = label_enc[int(pred_raw)]
    except Exception:
        label = "Unknown_Plant"

    if not label or label.strip() == "":
        label = "Unknown_Plant"

    info = {
        "scientific_name": label.replace("_", " ").title()
        if label != "Unknown_Plant" else "Unknown Plant",
        "uses": "Medicinal uses (add detailed descriptions later).",
        "notes": "Auto-generated summary."
    }

    return render_template(
        "result.html",
        image_url=url_for("uploaded_file", filename=unique_name),
        prediction=label,
        confidence=conf,
        info=info
    )


# -----------------------------------
# FIX FOR YOUR ERROR
# -----------------------------------
@app.route("/predict", methods=["POST"])
def predict_proxy():
    return upload()      # <-- This line fixes your 404 error


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/dashboard")
def dashboard():
    metrics_path = os.path.join("static", "generated", "metrics.json")
    cm_path = os.path.join("static", "generated", "confusion_matrix.png")

    if not os.path.exists(metrics_path):
        flash("Run evaluate_model.py to generate metrics.")
        return redirect(url_for("index"))

    return render_template("dashboard.html",
                           metrics_file=metrics_path,
                           cm_image=cm_path)


if __name__ == "__main__":
    app.run(debug=True)