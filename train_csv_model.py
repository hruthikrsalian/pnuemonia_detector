"""
Train pneumonia detection model from CSV dataset.
Run: python train_csv_model.py
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

CSV_PATH = "pneumonia_dataset.csv"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
print(f"Dataset shape: {df.shape}")
print(df['Diagnosis'].value_counts())

# Drop non-predictive columns
df = df.drop(columns=['PatientID'])

# Replace '-' with NaN
df.replace('-', np.nan, inplace=True)

# Encode target
df['Diagnosis'] = (df['Diagnosis'] == 'Yes').astype(int)

# Categorical columns
cat_cols = ['Gender', 'Cough', 'Fever', 'Shortness_of_breath',
            'Chest_pain', 'Fatigue', 'Confusion', 'Crackles',
            'Xray', 'Sputum_color']

# Numeric columns
num_cols = ['Age', 'Oxygen_saturation', 'WBC_count', 'Temperature']

# Fill missing values
for col in cat_cols:
    df[col] = df[col].fillna('Unknown')
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(df[col].median())

# Label encode categoricals
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

feature_cols = cat_cols + num_cols
X = df[feature_cols].values
y = df['Diagnosis'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train model
model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc:.4f}")
print(classification_report(y_test, y_pred, target_names=['No Pneumonia', 'Pneumonia']))

# Save
joblib.dump(model, os.path.join(MODEL_DIR, "csv_model.pkl"))
joblib.dump(encoders, os.path.join(MODEL_DIR, "csv_encoders.pkl"))
joblib.dump(feature_cols, os.path.join(MODEL_DIR, "csv_feature_cols.pkl"))

print("\nCSV model saved to models/csv_model.pkl")
print(f"Feature columns: {feature_cols}")
