# train_svm.py
import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, accuracy_score

FEATURE_DIR = "features"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading features...")
X = np.load(os.path.join(FEATURE_DIR, "X_features.npy"))
y = np.load(os.path.join(FEATURE_DIR, "y_labels.npy"))

# 🟢 FIX: load the correct encoder saved by generate_feature.py
le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
print("Loaded encoder classes:", le.classes_)

print("Original feature dim:", X.shape)

# scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

USE_PCA = True
PCA_COMPONENTS = 300

if USE_PCA:
    print("Applying PCA...")
    pca = PCA(n_components=min(PCA_COMPONENTS, X_scaled.shape[1]), random_state=42)
    X_reduced = pca.fit_transform(X_scaled)
else:
    pca = None
    X_reduced = X_scaled

X_train, X_test, y_train, y_test = train_test_split(
    X_reduced, y, test_size=0.2, random_state=42, stratify=y
)

param_grid = [
    {"C": [1, 5], "kernel": ["linear"]},
    {"C": [1, 5], "kernel": ["rbf"], "gamma": ["scale", 0.01]}
]

svc = SVC(probability=True, class_weight="balanced")
grid = GridSearchCV(svc, param_grid, cv=3, n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

best = grid.best_estimator_

y_pred = best.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(best, os.path.join(MODEL_DIR, "herbal_svm_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
if pca is not None:
    joblib.dump(pca, os.path.join(MODEL_DIR, "pca.pkl"))

print("Saved everything correctly.")
