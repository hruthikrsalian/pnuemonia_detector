"""
Train pneumonia detection model from chest X-ray images.

Usage:
    python train_image_model.py --data_dir /path/to/chest_xray

The chest_xray directory should have:
    chest_xray/
        train/
            NORMAL/
            PNEUMONIA/
        test/
            NORMAL/
            PNEUMONIA/

Download with: kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
"""
import os
import sys
import numpy as np
import joblib
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

IMG_SIZE = (64, 64)  # Resize for feature extraction
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def load_images_from_folder(folder, label, max_per_class=500):
    """Load images, convert to grayscale, flatten as features."""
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


def extract_features(img_array):
    """Extract simple statistical features from image array."""
    from scipy import stats as sc_stats
    features = []
    # Global stats
    features.extend([
        img_array.mean(),
        img_array.std(),
        np.percentile(img_array, 25),
        np.percentile(img_array, 75),
        np.percentile(img_array, 10),
        np.percentile(img_array, 90),
    ])
    # Quadrant means (spatial info)
    h, w = IMG_SIZE
    for qr in [(0, h//2, 0, w//2), (0, h//2, w//2, w),
               (h//2, h, 0, w//2), (h//2, h, w//2, w)]:
        r0, r1, c0, c1 = qr
        quad = img_array.reshape(h, w)[r0:r1, c0:c1]
        features.append(quad.mean())
        features.append(quad.std())
    return features


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to chest_xray dataset folder')
    args = parser.parse_args()

    train_normal = os.path.join(args.data_dir, 'train', 'NORMAL')
    train_pneumonia = os.path.join(args.data_dir, 'train', 'PNEUMONIA')

    print("Loading training images...")
    normal_imgs, normal_labels = load_images_from_folder(train_normal, 0, max_per_class=1000)
    pneumonia_imgs, pneumonia_labels = load_images_from_folder(train_pneumonia, 1, max_per_class=1000)

    all_imgs = normal_imgs + pneumonia_imgs
    all_labels = normal_labels + pneumonia_labels

    print(f"  Normal: {len(normal_imgs)}, Pneumonia: {len(pneumonia_imgs)}")

    # Extract features
    print("Extracting features...")
    X_feat = []
    for img in all_imgs:
        arr = img.reshape(IMG_SIZE[0], IMG_SIZE[1])
        feats = extract_features(img)
        X_feat.append(feats + list(img))  # concat raw pixels + statistical features

    X = np.array(X_feat)
    y = np.array(all_labels)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Training model...")
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42))
    ])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Pneumonia']))

    joblib.dump(pipe, os.path.join(MODEL_DIR, "image_model.pkl"))
    print(f"\nImage model saved to models/image_model.pkl")
