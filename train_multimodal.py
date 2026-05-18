"""
Train a unified Multimodal Pneumonia Detection Model.

This script trains TWO sub-models (CSV + Image) and wraps them in a single
PneumoniaMultimodalModel class that is saved as one file:
    models/multimodal_model.pkl

Usage:
    # CSV-only training (no X-ray data directory needed):
    python train_multimodal.py

    # Full training with image data:
    python train_multimodal.py --data_dir /path/to/chest_xray
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, 'models')
CSV_PATH   = os.path.join(BASE_DIR, 'pneumonia_dataset.csv')
IMG_SIZE   = (64, 64)
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Shared constants ───────────────────────────────────────────────────────────
CAT_COLS = ['Gender', 'Cough', 'Fever', 'Shortness_of_breath',
            'Chest_pain', 'Fatigue', 'Confusion', 'Crackles',
            'Xray', 'Sputum_color']
NUM_COLS = ['Age', 'Oxygen_saturation', 'WBC_count', 'Temperature']
FEATURE_COLS = CAT_COLS + NUM_COLS


# ══════════════════════════════════════════════════════════════════════════════
# Multimodal wrapper  (this is the single object saved to disk)
# ══════════════════════════════════════════════════════════════════════════════
class PneumoniaMultimodalModel:
    """
    A single model object that handles BOTH input modalities:
      - CSV row (clinical data)  → csv_model + csv_encoders
      - Image file path          → image_model (Pipeline with scaler)

    Usage after loading with joblib.load():
        result = model.predict_csv(feature_dict_or_dataframe_row)
        result = model.predict_image(pil_image_or_path)
    Each returns: {'prediction': str, 'confidence': float,
                   'pneumonia_prob': float, 'normal_prob': float}
    """

    def __init__(self):
        self.csv_model    = None
        self.csv_encoders = None   # dict[col] -> LabelEncoder
        self.csv_features = None   # ordered list of feature column names
        self.image_model  = None   # sklearn Pipeline (scaler + clf)
        self.img_size     = IMG_SIZE

    # ── CSV helpers ────────────────────────────────────────────────────────────
    def _encode_csv_row(self, row: dict) -> np.ndarray:
        """Turn a raw feature dict into a model-ready numpy row."""
        out = {}
        for col in CAT_COLS:
            val = str(row.get(col, 'Unknown'))
            le  = self.csv_encoders.get(col)
            if le:
                try:
                    out[col] = le.transform([val])[0]
                except ValueError:
                    out[col] = 0
            else:
                out[col] = 0
        for col in NUM_COLS:
            try:
                out[col] = float(row.get(col, 0))
            except (ValueError, TypeError):
                out[col] = 0.0
        return np.array([[out[c] for c in self.csv_features]])

    def predict_csv(self, row: dict) -> dict:
        X     = self._encode_csv_row(row)
        proba = self.csv_model.predict_proba(X)[0]
        pred  = self.csv_model.predict(X)[0]
        return {
            'prediction':    'Pneumonia' if pred == 1 else 'Normal',
            'confidence':    round(float(max(proba)) * 100, 1),
            'pneumonia_prob': round(float(proba[1]) * 100, 1),
            'normal_prob':   round(float(proba[0]) * 100, 1),
        }

    # ── Image helpers ──────────────────────────────────────────────────────────
    def _extract_image_features(self, img_array: np.ndarray) -> list:
        h, w = self.img_size
        feats = [
            img_array.mean(), img_array.std(),
            np.percentile(img_array, 25), np.percentile(img_array, 75),
            np.percentile(img_array, 10), np.percentile(img_array, 90),
        ]
        for r0, r1, c0, c1 in [(0, h//2, 0, w//2), (0, h//2, w//2, w),
                                (h//2, h, 0, w//2), (h//2, h, w//2, w)]:
            quad = img_array.reshape(h, w)[r0:r1, c0:c1]
            feats.append(quad.mean())
            feats.append(quad.std())
        return feats + list(img_array)

    def _load_image(self, img_input) -> np.ndarray:
        """Accept a file path string or a PIL Image."""
        if isinstance(img_input, str):
            img = Image.open(img_input).convert('L').resize(self.img_size)
        else:
            img = img_input.convert('L').resize(self.img_size)
        return np.array(img).flatten() / 255.0

    def predict_image(self, img_input) -> dict:
        arr   = self._load_image(img_input)
        feats = self._extract_image_features(arr)
        X     = np.array([feats])
        proba = self.image_model.predict_proba(X)[0]
        pred  = self.image_model.predict(X)[0]
        return {
            'prediction':    'Pneumonia' if pred == 1 else 'Normal',
            'confidence':    round(float(max(proba)) * 100, 1),
            'pneumonia_prob': round(float(proba[1]) * 100, 1),
            'normal_prob':   round(float(proba[0]) * 100, 1),
        }


# ══════════════════════════════════════════════════════════════════════════════
# Training helpers
# ══════════════════════════════════════════════════════════════════════════════
def train_csv_submodel(model_obj: PneumoniaMultimodalModel):
    print("\n── Training CSV sub-model ────────────────────────────────────────")
    df = pd.read_csv(CSV_PATH)
    print(f"   Dataset: {df.shape[0]} rows × {df.shape[1]} cols")
    print(f"   Label distribution:\n{df['Diagnosis'].value_counts()}")

    df = df.drop(columns=['PatientID'], errors='ignore')
    df.replace('-', np.nan, inplace=True)
    df['Diagnosis'] = (df['Diagnosis'] == 'Yes').astype(int)

    encoders = {}
    for col in CAT_COLS:
        df[col] = df[col].fillna('Unknown')
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())

    X = df[FEATURE_COLS].values
    y = df['Diagnosis'].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=42, stratify=y)
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=4,
                                      learning_rate=0.1, random_state=42)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    print(f"   Accuracy: {acc:.4f}")
    print(classification_report(y_te, clf.predict(X_te),
                                 target_names=['Normal', 'Pneumonia']))

    model_obj.csv_model    = clf
    model_obj.csv_encoders = encoders
    model_obj.csv_features = FEATURE_COLS
    print("   ✓ CSV sub-model trained")


def load_images_from_folder(folder, label, max_per_class=1000):
    images, labels = [], []
    for fname in os.listdir(folder)[:max_per_class]:
        fpath = os.path.join(folder, fname)
        try:
            img = Image.open(fpath).convert('L').resize(IMG_SIZE)
            arr = np.array(img).flatten() / 255.0
            images.append(arr)
            labels.append(label)
        except Exception:
            continue
    return images, labels


def train_image_submodel(model_obj: PneumoniaMultimodalModel, data_dir: str):
    print("\n── Training Image sub-model ──────────────────────────────────────")
    train_normal    = os.path.join(data_dir, 'train', 'NORMAL')
    train_pneumonia = os.path.join(data_dir, 'train', 'PNEUMONIA')

    print("   Loading images …")
    n_imgs, n_labels = load_images_from_folder(train_normal,    0)
    p_imgs, p_labels = load_images_from_folder(train_pneumonia, 1)
    all_imgs   = n_imgs   + p_imgs
    all_labels = n_labels + p_labels
    print(f"   Normal: {len(n_imgs)}  |  Pneumonia: {len(p_imgs)}")

    print("   Extracting features …")
    X_feat = []
    for img in all_imgs:
        arr   = img.reshape(IMG_SIZE[0], IMG_SIZE[1])
        feats = model_obj._extract_image_features(img)
        X_feat.append(feats)
    X = np.array(X_feat)
    y = np.array(all_labels)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=42, stratify=y)
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf',    RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42))
    ])
    pipe.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, pipe.predict(X_te))
    print(f"   Accuracy: {acc:.4f}")
    print(classification_report(y_te, pipe.predict(X_te),
                                 target_names=['Normal', 'Pneumonia']))

    model_obj.image_model = pipe
    print("   ✓ Image sub-model trained")


# ══════════════════════════════════════════════════════════════════════════════
# Entry-point
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train the unified PneumoniaMultimodalModel')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Path to chest_xray dataset (train/NORMAL, train/PNEUMONIA)')
    args = parser.parse_args()

    mm = PneumoniaMultimodalModel()

    # Always train the CSV sub-model (dataset is bundled)
    train_csv_submodel(mm)

    # Train image sub-model only when a data directory is supplied
    if args.data_dir:
        if not os.path.isdir(args.data_dir):
            print(f"ERROR: {args.data_dir!r} is not a directory", file=sys.stderr)
            sys.exit(1)
        train_image_submodel(mm, args.data_dir)
    else:
        # Re-use the existing image_model.pkl if available
        existing = os.path.join(MODEL_DIR, 'image_model.pkl')
        if os.path.exists(existing):
            print("\n── Loading existing image_model.pkl ─────────────────────────────")
            mm.image_model = joblib.load(existing)
            print("   ✓ Image sub-model loaded from existing file")
        else:
            print("\n⚠  No --data_dir supplied and no existing image_model.pkl found.")
            print("   The multimodal model will only handle CSV inputs.")

    # Save unified model
    out_path = os.path.join(MODEL_DIR, 'multimodal_model.pkl')
    joblib.dump(mm, out_path)
    print(f"\n✓ Unified multimodal model saved → {out_path}")
    print("  CSV sub-model  :", "✓ trained" if mm.csv_model    else "✗ missing")
    print("  Image sub-model:", "✓ trained" if mm.image_model  else "✗ missing")
