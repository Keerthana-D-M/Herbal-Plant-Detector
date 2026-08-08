import os
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder
from utils.feature_utils import extract_features_from_bgr
import joblib

DATASET_DIR = "dataset"

FEATURE_DIR = "features"
MODEL_DIR = "models"

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

OUTPUT_X = os.path.join(FEATURE_DIR, "X_features.npy")
OUTPUT_Y = os.path.join(FEATURE_DIR, "y_labels.npy")
OUTPUT_ENCODER = os.path.join(MODEL_DIR, "label_encoder.pkl")

all_features = []
all_labels = []

print("🔍 Scanning dataset...")

# Sort folders for deterministic ordering
folders = sorted([f.path for f in os.scandir(DATASET_DIR) if f.is_dir()])

if not folders:
    print("❌ No subfolders found inside dataset/. Fix folder structure.")
    exit()

for folder in folders:
    label = os.path.basename(folder)
    print(f"\n🌿 Processing class: {label}")

    files = sorted(os.listdir(folder))

    for file in files:
        img_path = os.path.join(folder, file)

        if not img_path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ Could not read: {img_path}")
            continue

        features = extract_features_from_bgr(img)
        if features is None:
            print(f"⚠️ Feature extraction failed: {img_path}")
            continue

        # Ensure feature vector is 1D
        features = np.array(features).flatten()

        all_features.append(features)
        all_labels.append(label)

print("\n📌 Summary:")
print("Total images processed:", len(all_labels))

if len(all_features) == 0:
    print("❌ No images processed. Check folder structure.")
    exit()

# Convert to numpy arrays
X = np.array(all_features)
print("Feature matrix shape:", X.shape)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(np.array(all_labels))

# Save outputs
np.save(OUTPUT_X, X)
np.save(OUTPUT_Y, y)
joblib.dump(label_encoder, OUTPUT_ENCODER)

print("\n✅ Features saved successfully!")
print(f"📁 Saved X to: {OUTPUT_X}")
print(f"📁 Saved y to: {OUTPUT_Y}")
print(f"📁 Saved encoder to: {OUTPUT_ENCODER}")
print("Encoder classes:", label_encoder.classes_)
