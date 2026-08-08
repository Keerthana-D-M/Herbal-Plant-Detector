# evaluate_model.py
# Uses features and trained model to generate charts and a simple HTML dashboard data file

import numpy as np
import joblib
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

MODEL_DIR = "models"
FEATURE_DIR = "features"

# Load model + encoder
model = joblib.load(f"{MODEL_DIR}/herbal_svm_model.pkl")
le = joblib.load(f"{MODEL_DIR}/label_encoder.pkl")

# Load data
X = np.load(f"{FEATURE_DIR}/X_features.npy")
y = np.load(f"{FEATURE_DIR}/y_labels.npy")

# Predict
# Load preprocessing models
scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
pca = joblib.load(f"{MODEL_DIR}/pca.pkl")

# Apply same transforms as training
X_scaled = scaler.transform(X)
X_pca = pca.transform(X_scaled)

# Predict using SVM
y_pred = model.predict(X_pca)

# Convert labels back to class names
target_names = le.classes_

# Classification report
report = classification_report(
    y, y_pred,
    target_names=target_names,
    digits=2
)

print("\n========== CLASSIFICATION REPORT ==========\n")
print(report)

# Summary metrics
accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, average="weighted", zero_division=0)
recall = recall_score(y, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y, y_pred, average="weighted", zero_division=0)

print("========== SUMMARY METRICS ==========\n")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1-Score : {f1 * 100:.2f}%")
