# PneumoDetect – Flask Pneumonia Detection App

A complete Flask web application for pneumonia detection using:
- **Clinical data** (CSV upload or symptom form)
- **Chest X-ray images**

---

## Project Structure

```
pneumonia_app/
├── app.py                    # Main Flask application
├── train_csv_model.py        # Train model from clinical CSV data
├── train_image_model.py      # Train model from chest X-ray images
├── requirements.txt
├── models/
│   ├── csv_model.pkl         # Trained CSV model (generated)
│   ├── csv_encoders.pkl      # Label encoders (generated)
│   ├── csv_feature_cols.pkl  # Feature column names (generated)
│   └── image_model.pkl       # Trained image model (generated)
├── instance/
│   └── users.db              # SQLite user database (auto-created)
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── uploads/              # Uploaded X-ray images
└── templates/
    ├── base.html
    ├── index.html
    ├── login.html
    ├── register.html
    ├── dashboard.html
    ├── detect.html
    ├── detect_csv.html
    ├── detect_image.html
    ├── result.html
    ├── result_csv_batch.html
    └── history.html
```

---

## Setup & Installation

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the CSV model
```bash
python train_csv_model.py
```
This uses the `pneumonia_dataset.csv` file and saves models to the `models/` folder.

### 3. Train the image model (requires Kaggle dataset)
```bash
# Download dataset first
python -c "
import kagglehub
path = kagglehub.dataset_download('paultimothymooney/chest-xray-pneumonia')
print('Dataset path:', path)
"

# Then train (replace with your actual path)
python train_image_model.py --data_dir /path/to/chest_xray
```

### 4. Run the app
```bash
python app.py
```

Visit: **http://localhost:5000**

---

## Features

### Authentication
- User registration with email & password
- Secure session-based login (passwords hashed with bcrypt)
- Protected routes

### Detection Methods

#### Clinical Data (two sub-options)
1. **Fill Form**: Enter patient symptoms manually
   - Gender, Age, Cough type, Fever level
   - Shortness of breath, Chest pain, Fatigue
   - Oxygen saturation, WBC count, Temperature
   - Crackles, X-ray finding, Sputum color

2. **Upload CSV**: Batch predict from CSV file
   - Analyses multiple patients at once
   - Shows summary stats and table of results

#### X-Ray Image
- Upload PNG, JPG, JPEG, BMP, or TIFF
- Image is preprocessed and analysed
- Returns prediction with confidence score

### History
- Full history of all detections stored per user
- Searchable table with method, result, confidence, date

---

## CSV Format

For batch CSV upload, include these columns:
```
Gender, Age, Cough, Fever, Shortness_of_breath, Chest_pain,
Fatigue, Confusion, Oxygen_saturation, Crackles, Xray, WBC_count,
Sputum_color, Temperature
```

Missing values can use `-` or be left blank.

---

## Model Performance

| Model | Accuracy |
|-------|----------|
| Clinical CSV (GradientBoosting) | **98.6%** |
| X-Ray Image (RandomForest) | ~80-85%* |

*Image model accuracy depends on training with the full Kaggle dataset.

---

## Notes

- This app is for **educational/screening purposes only**.
- Always consult a qualified medical professional for diagnosis.
- The demo image model is a placeholder — train with the real Kaggle dataset for production accuracy.
