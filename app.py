"""
Pneumonia Detection Flask Application
=====================================
- User Registration & Login (session-based)
- CSV-based detection (upload CSV or fill form)
- Image-based X-ray detection
"""

from flask import (Flask, render_template, request, redirect,
                   url_for, session, flash, jsonify)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import sqlite3, os, json, io, csv
import numpy as np
import joblib
import pandas as pd
from PIL import Image
import functools

# ─── App Setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.secret_key = "pneumonia_secret_key_change_in_production"
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_IMG = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}
ALLOWED_CSV = {'csv'}

# ─── Database ─────────────────────────────────────────────────────────────────
DB_PATH = os.path.join(BASE_DIR, 'instance', 'users.db')
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                method TEXT,
                result TEXT,
                confidence REAL,
                details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)
        conn.commit()

init_db()

# ─── ML Models ────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(BASE_DIR, 'models')
IMG_SIZE = (64, 64)

# ── Multimodal model class (must be defined here for joblib deserialization) ──
class PneumoniaMultimodalModel:
    """
    Unified model that handles both CSV (clinical data) and Image (X-ray) inputs.
    Trained by train_multimodal.py and saved as models/multimodal_model.pkl.
    """
    CAT_COLS = ['Gender', 'Cough', 'Fever', 'Shortness_of_breath',
                'Chest_pain', 'Fatigue', 'Confusion', 'Crackles',
                'Xray', 'Sputum_color']
    NUM_COLS = ['Age', 'Oxygen_saturation', 'WBC_count', 'Temperature']

    def __init__(self):
        self.csv_model    = None
        self.csv_encoders = None
        self.csv_features = None
        self.image_model  = None
        self.img_size     = IMG_SIZE

    def _encode_csv_row(self, row):
        out = {}
        for col in self.CAT_COLS:
            val = str(row.get(col, 'Unknown'))
            le  = (self.csv_encoders or {}).get(col)
            if le:
                try:    out[col] = le.transform([val])[0]
                except ValueError: out[col] = 0
            else:
                out[col] = 0
        for col in self.NUM_COLS:
            try:    out[col] = float(row.get(col, 0))
            except (ValueError, TypeError): out[col] = 0.0
        return np.array([[out[c] for c in self.csv_features]])

    def predict_csv(self, row):
        X     = self._encode_csv_row(row)
        proba = self.csv_model.predict_proba(X)[0]
        pred  = self.csv_model.predict(X)[0]
        return {
            'prediction':    'Pneumonia' if pred == 1 else 'Normal',
            'confidence':    round(float(max(proba)) * 100, 1),
            'pneumonia_prob': round(float(proba[1]) * 100, 1),
            'normal_prob':   round(float(proba[0]) * 100, 1),
        }

    def _extract_image_features(self, img_array):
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

    def _load_image(self, img_input):
        if isinstance(img_input, str):
            img = Image.open(img_input).convert('L').resize(self.img_size)
        else:
            img = img_input.convert('L').resize(self.img_size)
        return np.array(img).flatten() / 255.0

    def predict_image(self, img_input):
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

def load_models():
    models = {}
    try:
        models['csv_model'] = joblib.load(os.path.join(MODEL_DIR, 'csv_model.pkl'))
        models['csv_encoders'] = joblib.load(os.path.join(MODEL_DIR, 'csv_encoders.pkl'))
        models['csv_features'] = joblib.load(os.path.join(MODEL_DIR, 'csv_feature_cols.pkl'))
        print("✓ CSV model loaded")
    except Exception as e:
        print(f"✗ CSV model not found: {e}")

    try:
        models['image_model'] = joblib.load(os.path.join(MODEL_DIR, 'image_model.pkl'))
        print("✓ Image model loaded")
    except Exception as e:
        print(f"✗ Image model not found: {e}")

    # ── Unified multimodal model ───────────────────────────────────────────
    try:
        models['multimodal'] = joblib.load(os.path.join(MODEL_DIR, 'multimodal_model.pkl'))
        print("✓ Multimodal model loaded")
    except Exception as e:
        print(f"✗ Multimodal model not found (run train_multimodal.py): {e}")

    return models

MODELS = load_models()

# ─── Helpers ──────────────────────────────────────────────────────────────────
def allowed_file(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set

def login_required(f):
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to continue.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def preprocess_form_data(form):
    """Convert form data to model-ready features."""
    cat_cols = ['Gender', 'Cough', 'Fever', 'Shortness_of_breath',
                'Chest_pain', 'Fatigue', 'Confusion', 'Crackles',
                'Xray', 'Sputum_color']
    num_cols = ['Age', 'Oxygen_saturation', 'WBC_count', 'Temperature']

    encoders = MODELS['csv_encoders']
    row = {}

    for col in cat_cols:
        val = form.get(col, 'Unknown')
        le = encoders.get(col)
        if le:
            try:
                row[col] = le.transform([val])[0]
            except ValueError:
                # Unseen label → use most common
                row[col] = 0
        else:
            row[col] = 0

    for col in num_cols:
        try:
            row[col] = float(form.get(col, 0))
        except (ValueError, TypeError):
            row[col] = 0.0

    feature_cols = MODELS['csv_features']
    return np.array([[row[c] for c in feature_cols]])


def preprocess_image(img_path):
    """Convert image to feature vector matching training."""
    img = Image.open(img_path).convert('L').resize(IMG_SIZE)
    arr = np.array(img).flatten() / 255.0

    # Statistical features (must match train_image_model.py)
    h, w = IMG_SIZE
    feats = []
    feats.extend([
        arr.mean(), arr.std(),
        np.percentile(arr, 25), np.percentile(arr, 75),
        np.percentile(arr, 10), np.percentile(arr, 90),
    ])
    for qr in [(0, h//2, 0, w//2), (0, h//2, w//2, w),
               (h//2, h, 0, w//2), (h//2, h, w//2, w)]:
        r0, r1, c0, c1 = qr
        quad = arr.reshape(h, w)[r0:r1, c0:c1]
        feats.append(quad.mean())
        feats.append(quad.std())

    return np.array([feats + list(arr)])


def save_prediction(user_id, method, result, confidence, details):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO predictions (user_id, method, result, confidence, details) VALUES (?,?,?,?,?)",
            (user_id, method, result, confidence, json.dumps(details))
        )
        conn.commit()

# ─── Auth Routes ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', '')

        if not all([name, email, password]):
            flash('All fields are required.', 'danger')
        elif password != confirm:
            flash('Passwords do not match.', 'danger')
        elif len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
        else:
            try:
                with get_db() as conn:
                    conn.execute(
                        "INSERT INTO users (name, email, password) VALUES (?,?,?)",
                        (name, email, generate_password_hash(password))
                    )
                    conn.commit()
                flash('Account created! Please log in.', 'success')
                return redirect(url_for('login'))
            except sqlite3.IntegrityError:
                flash('Email already registered.', 'danger')

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            session['user_email'] = user['email']
            flash(f'Welcome back, {user["name"]}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password.', 'danger')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

# ─── App Routes ───────────────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    with get_db() as conn:
        history = conn.execute(
            "SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 10",
            (session['user_id'],)
        ).fetchall()
    return render_template('dashboard.html', history=history)

@app.route('/detect')
@login_required
def detect():
    return render_template('detect.html')

# ── CSV Detection ──
@app.route('/detect/csv', methods=['GET', 'POST'])
@login_required
def detect_csv():
    if 'csv_model' not in MODELS:
        flash('CSV model not loaded. Please run train_csv_model.py first.', 'danger')
        return redirect(url_for('detect'))

    if request.method == 'POST':
        action = request.form.get('action', 'form')

        if action == 'upload':
            # CSV file upload
            file = request.files.get('csv_file')
            if not file or file.filename == '':
                flash('Please select a CSV file.', 'danger')
                return redirect(request.url)
            if not allowed_file(file.filename, ALLOWED_CSV):
                flash('Only CSV files are allowed.', 'danger')
                return redirect(request.url)

            try:
                content = file.read().decode('utf-8')
                df = pd.read_csv(io.StringIO(content))

                cat_cols = ['Gender', 'Cough', 'Fever', 'Shortness_of_breath',
                            'Chest_pain', 'Fatigue', 'Confusion', 'Crackles',
                            'Xray', 'Sputum_color']
                num_cols = ['Age', 'Oxygen_saturation', 'WBC_count', 'Temperature']
                encoders = MODELS['csv_encoders']
                feature_cols = MODELS['csv_features']

                df.replace('-', np.nan, inplace=True)
                for col in cat_cols:
                    if col in df.columns:
                        df[col] = df[col].fillna('Unknown')
                        le = encoders.get(col)
                        if le:
                            df[col] = df[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else 0)
                for col in num_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

                available = [c for c in feature_cols if c in df.columns]
                if len(available) < len(feature_cols):
                    missing = set(feature_cols) - set(available)
                    flash(f'Missing columns in CSV: {missing}', 'danger')
                    return redirect(request.url)

                X = df[feature_cols].values
                proba = MODELS['csv_model'].predict_proba(X)
                preds = MODELS['csv_model'].predict(X)

                results = []
                for i, (pred, prob) in enumerate(zip(preds, proba)):
                    results.append({
                        'row': i + 1,
                        'prediction': 'Pneumonia' if pred == 1 else 'Normal',
                        'confidence': round(max(prob) * 100, 1),
                        'pneumonia_prob': round(prob[1] * 100, 1)
                    })

                # Save first result
                save_prediction(session['user_id'], 'csv_upload',
                                results[0]['prediction'], results[0]['confidence'],
                                {'rows': len(results)})

                return render_template('result_csv_batch.html', results=results, total=len(results))

            except Exception as e:
                flash(f'Error processing CSV: {str(e)}', 'danger')
                return redirect(request.url)

        else:
            # Manual form submission
            try:
                X = preprocess_form_data(request.form)
                proba = MODELS['csv_model'].predict_proba(X)[0]
                pred = MODELS['csv_model'].predict(X)[0]

                result = {
                    'prediction': 'Pneumonia' if pred == 1 else 'Normal',
                    'confidence': round(max(proba) * 100, 1),
                    'pneumonia_prob': round(proba[1] * 100, 1),
                    'normal_prob': round(proba[0] * 100, 1),
                }

                save_prediction(session['user_id'], 'form',
                                result['prediction'], result['confidence'],
                                dict(request.form))

                return render_template('result.html', result=result, method='Clinical Data')
            except Exception as e:
                flash(f'Prediction error: {str(e)}', 'danger')
                return redirect(request.url)

    return render_template('detect_csv.html')

# ── Image Detection ──
@app.route('/detect/image', methods=['GET', 'POST'])
@login_required
def detect_image():
    if 'image_model' not in MODELS:
        flash('Image model not loaded. Please run train_image_model.py first.', 'danger')
        return redirect(url_for('detect'))

    if request.method == 'POST':
        file = request.files.get('xray_image')
        if not file or file.filename == '':
            flash('Please upload a chest X-ray image.', 'danger')
            return redirect(request.url)
        if not allowed_file(file.filename, ALLOWED_IMG):
            flash('Allowed formats: PNG, JPG, JPEG, BMP, TIFF.', 'danger')
            return redirect(request.url)

        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            X = preprocess_image(filepath)
            proba = MODELS['image_model'].predict_proba(X)[0]
            pred = MODELS['image_model'].predict(X)[0]

            result = {
                'prediction': 'Pneumonia' if pred == 1 else 'Normal',
                'confidence': round(max(proba) * 100, 1),
                'pneumonia_prob': round(proba[1] * 100, 1),
                'normal_prob': round(proba[0] * 100, 1),
                'image_url': url_for('static', filename=f'uploads/{filename}')
            }

            save_prediction(session['user_id'], 'xray_image',
                            result['prediction'], result['confidence'],
                            {'filename': filename})

            return render_template('result.html', result=result, method='X-Ray Image')
        except Exception as e:
            flash(f'Image processing error: {str(e)}', 'danger')
            return redirect(request.url)

    return render_template('detect_image.html')

# ── Unified Multimodal Detection ──
@app.route('/detect/unified', methods=['GET', 'POST'])
@login_required
def detect_unified():
    mm = MODELS.get('multimodal')
    if mm is None:
        flash('Multimodal model not loaded. Run train_multimodal.py first.', 'danger')
        return redirect(url_for('detect'))

    if request.method == 'POST':
        modality = request.form.get('modality', '')

        # ── IMAGE path ────────────────────────────────────────────────────
        if modality == 'image':
            if mm.image_model is None:
                flash('Image sub-model not available. Re-run train_multimodal.py with --data_dir.', 'danger')
                return redirect(request.url)

            file = request.files.get('xray_image')
            if not file or file.filename == '':
                flash('Please upload a chest X-ray image.', 'danger')
                return redirect(request.url)
            if not allowed_file(file.filename, ALLOWED_IMG):
                flash('Allowed formats: PNG, JPG, JPEG, BMP, TIFF.', 'danger')
                return redirect(request.url)
            try:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)

                result = mm.predict_image(filepath)
                result['image_url'] = url_for('static', filename=f'uploads/{filename}')

                save_prediction(session['user_id'], 'multimodal_image',
                                result['prediction'], result['confidence'],
                                {'filename': filename})
                return render_template('result.html', result=result,
                                       method='Multimodal · X-Ray Image')
            except Exception as e:
                flash(f'Image processing error: {str(e)}', 'danger')
                return redirect(request.url)

        # ── CSV path ──────────────────────────────────────────────────────
        elif modality == 'csv':
            csv_action = request.form.get('csv_action', 'form')

            if csv_action == 'upload':
                file = request.files.get('csv_file')
                if not file or file.filename == '':
                    flash('Please select a CSV file.', 'danger')
                    return redirect(request.url)
                if not allowed_file(file.filename, ALLOWED_CSV):
                    flash('Only CSV files are allowed.', 'danger')
                    return redirect(request.url)
                try:
                    content = file.read().decode('utf-8')
                    df = pd.read_csv(io.StringIO(content))

                    cat_cols     = ['Gender', 'Cough', 'Fever', 'Shortness_of_breath',
                                    'Chest_pain', 'Fatigue', 'Confusion', 'Crackles',
                                    'Xray', 'Sputum_color']
                    num_cols     = ['Age', 'Oxygen_saturation', 'WBC_count', 'Temperature']
                    feature_cols = mm.csv_features

                    df.replace('-', np.nan, inplace=True)
                    for col in cat_cols:
                        if col in df.columns:
                            df[col] = df[col].fillna('Unknown')
                    for col in num_cols:
                        if col in df.columns:
                            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

                    missing = set(feature_cols) - set(df.columns)
                    if missing:
                        flash(f'Missing columns in CSV: {missing}', 'danger')
                        return redirect(request.url)

                    results = []
                    for i, row in df.iterrows():
                        res = mm.predict_csv(row.to_dict())
                        res['row'] = i + 1
                        results.append(res)

                    save_prediction(session['user_id'], 'multimodal_csv_upload',
                                    results[0]['prediction'], results[0]['confidence'],
                                    {'rows': len(results)})
                    return render_template('result_csv_batch.html',
                                           results=results, total=len(results))
                except Exception as e:
                    flash(f'Error processing CSV: {str(e)}', 'danger')
                    return redirect(request.url)

            else:  # manual form
                try:
                    result = mm.predict_csv(request.form)
                    save_prediction(session['user_id'], 'multimodal_form',
                                    result['prediction'], result['confidence'],
                                    dict(request.form))
                    return render_template('result.html', result=result,
                                           method='Multimodal · Clinical Data')
                except Exception as e:
                    flash(f'Prediction error: {str(e)}', 'danger')
                    return redirect(request.url)

        else:
            flash('Unknown modality. Please try again.', 'danger')
            return redirect(request.url)

    return render_template('detect_unified.html')


@app.route('/history')
@login_required
def history():
    with get_db() as conn:
        records = conn.execute(
            "SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC",
            (session['user_id'],)
        ).fetchall()
    return render_template('history.html', records=records)

@app.route('/analytics')
@login_required
def analytics():
    with get_db() as conn:
        records = conn.execute(
            "SELECT result, confidence, method, created_at FROM predictions WHERE user_id=? ORDER BY created_at DESC",
            (session['user_id'],)
        ).fetchall()
    user_history = [dict(r) for r in records]
    return render_template('analytics.html', user_history=user_history)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
