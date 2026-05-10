"""
app.py - Main Flask Application
Diabetes Prediction System with Authentication & OTP
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash
import sqlite3
import pickle
import numpy as np
import os
import random
import string
import hashlib
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
import re

# ─────────────────────────────────────────────
# APP CONFIGURATION
# ─────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = 'diabetes_secret_key_2024_change_in_production'

# ── Gmail SMTP Config ── (replace with your credentials)
SMTP_EMAIL    = "your_email@gmail.com"      # ← Your Gmail
SMTP_PASSWORD = "your_app_password_here"    # ← Gmail App Password (not account password)
SMTP_HOST     = "smtp.gmail.com"
SMTP_PORT     = 587

# ─────────────────────────────────────────────
# DATABASE SETUP
# ─────────────────────────────────────────────
def get_db():
    """Return a connection to the SQLite database."""
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Create tables if they don't exist."""
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                name      TEXT    NOT NULL,
                email     TEXT    NOT NULL UNIQUE,
                password  TEXT    NOT NULL,
                created_at TEXT   DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS otps (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                email      TEXT    NOT NULL,
                otp        TEXT    NOT NULL,
                expires_at TEXT    NOT NULL,
                used       INTEGER DEFAULT 0
            )
        """)
        conn.commit()
    print("[DB] Database initialized.")

# ─────────────────────────────────────────────
# LOAD ML MODEL
# ─────────────────────────────────────────────
def load_model():
    """Load the trained model and scaler from pickle files."""
    model_path  = 'diabetes_model.pkl'
    scaler_path = 'scaler.pkl'

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("[MODEL] Training model for the first time...")
        from model import train_and_save_model
        train_and_save_model()

    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    print("[MODEL] Model and scaler loaded successfully.")
    return model, scaler

model, scaler = None, None

# ─────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────
def hash_password(password: str) -> str:
    """Hash password using SHA-256."""
    return hashlib.sha256(password.encode()).hexdigest()

def generate_otp(length: int = 6) -> str:
    """Generate a random numeric OTP."""
    return ''.join(random.choices(string.digits, k=length))

def is_valid_email(email: str) -> bool:
    """Basic email format validation."""
    pattern = r'^[\w\.-]+@[\w\.-]+\.\w{2,}$'
    return re.match(pattern, email) is not None

def send_email(to_email: str, subject: str, html_body: str) -> bool:
    """Send an HTML email via Gmail SMTP."""
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From']    = SMTP_EMAIL
        msg['To']      = to_email
        msg.attach(MIMEText(html_body, 'html'))

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.ehlo()
            server.starttls()
            server.login(SMTP_EMAIL, SMTP_PASSWORD)
            server.sendmail(SMTP_EMAIL, to_email, msg.as_string())

        print(f"[EMAIL] Sent to {to_email}: {subject}")
        return True
    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        return False

def send_welcome_email(name: str, email: str) -> bool:
    """Send signup confirmation email."""
    subject = "🎉 Welcome to DiabetesAI – You're All Set!"
    body = f"""
    <div style="font-family:Arial,sans-serif;max-width:600px;margin:auto;background:#f9f9f9;border-radius:10px;overflow:hidden;">
      <div style="background:linear-gradient(135deg,#0ea5e9,#0369a1);padding:30px;text-align:center;">
        <h1 style="color:#fff;margin:0;">🩺 DiabetesAI</h1>
        <p style="color:#bae6fd;margin:5px 0 0;">Intelligent Health Prediction</p>
      </div>
      <div style="padding:30px;">
        <h2 style="color:#0369a1;">Hello, {name}! 👋</h2>
        <p>Welcome to <strong>DiabetesAI</strong> – your intelligent diabetes risk assessment platform.</p>
        <p>Your account has been created successfully. You can now log in and use our ML-powered prediction tool.</p>
        <div style="background:#e0f2fe;border-left:4px solid #0ea5e9;padding:15px;border-radius:5px;margin:20px 0;">
          <strong>What you can do:</strong><br>
          ✅ Predict diabetes risk using 8 health parameters<br>
          ✅ Get instant results powered by Logistic Regression<br>
          ✅ Secure, private, and fast
        </div>
        <p>Stay healthy! 💙</p>
        <p><em>The DiabetesAI Team</em></p>
      </div>
      <div style="background:#f1f5f9;padding:15px;text-align:center;font-size:12px;color:#94a3b8;">
        This is an automated email. Please do not reply.
      </div>
    </div>
    """
    return send_email(email, subject, body)

def send_otp_email(name: str, email: str, otp: str) -> bool:
    """Send OTP verification email."""
    subject = "🔐 Your DiabetesAI Login OTP"
    body = f"""
    <div style="font-family:Arial,sans-serif;max-width:600px;margin:auto;background:#f9f9f9;border-radius:10px;overflow:hidden;">
      <div style="background:linear-gradient(135deg,#0ea5e9,#0369a1);padding:30px;text-align:center;">
        <h1 style="color:#fff;margin:0;">🩺 DiabetesAI</h1>
        <p style="color:#bae6fd;margin:5px 0 0;">Secure Login Verification</p>
      </div>
      <div style="padding:30px;">
        <h2 style="color:#0369a1;">Hello, {name}! 🔐</h2>
        <p>Use the OTP below to complete your login. It expires in <strong>10 minutes</strong>.</p>
        <div style="text-align:center;margin:30px 0;">
          <div style="display:inline-block;background:linear-gradient(135deg,#0ea5e9,#0369a1);color:white;
                      font-size:40px;font-weight:bold;letter-spacing:12px;padding:20px 40px;
                      border-radius:12px;box-shadow:0 4px 15px rgba(14,165,233,0.4);">
            {otp}
          </div>
        </div>
        <p style="color:#64748b;font-size:14px;">If you did not request this OTP, please ignore this email.</p>
      </div>
      <div style="background:#f1f5f9;padding:15px;text-align:center;font-size:12px;color:#94a3b8;">
        OTP is valid for 10 minutes only.
      </div>
    </div>
    """
    return send_email(email, subject, body)

def store_otp(email: str, otp: str):
    """Save OTP to database with expiry."""
    expires_at = (datetime.now() + timedelta(minutes=10)).strftime('%Y-%m-%d %H:%M:%S')
    with get_db() as conn:
        # Invalidate old OTPs for this email
        conn.execute("UPDATE otps SET used=1 WHERE email=?", (email,))
        conn.execute(
            "INSERT INTO otps (email, otp, expires_at) VALUES (?, ?, ?)",
            (email, otp, expires_at)
        )
        conn.commit()

def verify_otp_db(email: str, otp: str) -> bool:
    """Verify OTP against database."""
    with get_db() as conn:
        row = conn.execute(
            """SELECT * FROM otps WHERE email=? AND otp=? AND used=0
               ORDER BY id DESC LIMIT 1""",
            (email, otp)
        ).fetchone()

        if not row:
            return False

        expires_at = datetime.strptime(row['expires_at'], '%Y-%m-%d %H:%M:%S')
        if datetime.now() > expires_at:
            return False

        conn.execute("UPDATE otps SET used=1 WHERE id=?", (row['id'],))
        conn.commit()
        return True

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    """Root – redirect to login."""
    if 'user_email' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


# ── SIGNUP ────────────────────────────────────
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if 'user_email' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        name     = request.form.get('name', '').strip()
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm  = request.form.get('confirm_password', '')

        # Validation
        errors = []
        if not name or len(name) < 2:
            errors.append("Name must be at least 2 characters.")
        if not is_valid_email(email):
            errors.append("Please enter a valid email address.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if password != confirm:
            errors.append("Passwords do not match.")

        if errors:
            for e in errors:
                flash(e, 'error')
            return render_template('signup.html', name=name, email=email)

        # Check if email already registered
        with get_db() as conn:
            existing = conn.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()

        if existing:
            flash("An account with this email already exists.", 'error')
            return render_template('signup.html', email=email)

        # Save user
        hashed_pw = hash_password(password)
        with get_db() as conn:
            conn.execute(
                "INSERT INTO users (name, email, password) VALUES (?, ?, ?)",
                (name, email, hashed_pw)
            )
            conn.commit()

        # Send welcome email (non-blocking on failure)
        email_sent = send_welcome_email(name, email)
        if not email_sent:
            flash("Account created! (Welcome email could not be sent – check SMTP config)", 'warning')
        else:
            flash("Account created successfully! Welcome email sent. 🎉", 'success')

        return redirect(url_for('login'))

    return render_template('signup.html')


# ── LOGIN ─────────────────────────────────────
@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_email' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        with get_db() as conn:
            user = conn.execute(
                "SELECT * FROM users WHERE email=? AND password=?",
                (email, hash_password(password))
            ).fetchone()

        if not user:
            flash("Invalid email or password.", 'error')
            return render_template('login.html', email=email)

        # Generate & send OTP
        otp = generate_otp()
        store_otp(email, otp)

        email_sent = send_otp_email(user['name'], email, otp)

        # Store in session for OTP page
        session['otp_email'] = email
        session['otp_name']  = user['name']

        if not email_sent:
            # Dev mode: show OTP in flash (remove in production!)
            flash(f"(Dev Mode) Your OTP is: {otp} — SMTP not configured.", 'warning')
        else:
            flash(f"OTP sent to {email}. Please check your inbox.", 'success')

        return redirect(url_for('verify_otp'))

    return render_template('login.html')


# ── OTP VERIFICATION ──────────────────────────
@app.route('/verify_otp', methods=['GET', 'POST'])
def verify_otp():
    email = session.get('otp_email')
    if not email:
        return redirect(url_for('login'))

    if request.method == 'POST':
        otp_input = request.form.get('otp', '').strip()

        if verify_otp_db(email, otp_input):
            # OTP valid → log in
            session.pop('otp_email', None)
            session['user_email'] = email
            session['user_name']  = session.pop('otp_name', '')
            flash("Login successful! Welcome back. 🎉", 'success')
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid or expired OTP. Please try again.", 'error')

    masked = email[:2] + '***' + email[email.index('@'):]
    return render_template('verify_otp.html', masked_email=masked)


# ── DASHBOARD ─────────────────────────────────
@app.route('/dashboard')
def dashboard():
    if 'user_email' not in session:
        flash("Please log in to access the dashboard.", 'error')
        return redirect(url_for('login'))
    return render_template('dashboard.html', user_name=session.get('user_name', 'User'))


# ── PREDICT ───────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    if 'user_email' not in session:
        return redirect(url_for('login'))

    try:
        features = [
            float(request.form['pregnancies']),
            float(request.form['glucose']),
            float(request.form['blood_pressure']),
            float(request.form['skin_thickness']),
            float(request.form['insulin']),
            float(request.form['bmi']),
            float(request.form['dpf']),
            float(request.form['age']),
        ]
    except (ValueError, KeyError) as e:
        flash("Please fill in all fields with valid numbers.", 'error')
        return redirect(url_for('dashboard'))

    # Scale & predict
    arr    = np.array(features).reshape(1, -1)
    scaled = scaler.transform(arr)
    pred   = model.predict(scaled)[0]
    prob   = model.predict_proba(scaled)[0]

    result = {
        'prediction': int(pred),
        'label':      'YES – Diabetes Detected' if pred == 1 else 'NO – No Diabetes',
        'confidence': round(max(prob) * 100, 1),
        'risk_pct':   round(prob[1] * 100, 1),   # probability of diabetes
        'features': {
            'Pregnancies': features[0],
            'Glucose':     features[1],
            'Blood Pressure': features[2],
            'Skin Thickness': features[3],
            'Insulin':     features[4],
            'BMI':         features[5],
            'DPF':         features[6],
            'Age':         features[7],
        }
    }

    return render_template('dashboard.html',
                           user_name=session.get('user_name', 'User'),
                           result=result)


# ── LOGOUT ────────────────────────────────────
@app.route('/logout')
def logout():
    session.clear()
    flash("You have been logged out successfully.", 'success')
    return redirect(url_for('login'))


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == '__main__':
    init_db()
    model, scaler = load_model()
    print("\n[APP] Starting DiabetesAI Flask Server...")
    print("[APP] Visit: http://127.0.0.1:5000")
    app.run(debug=True)
