# 🩺 DiabetesAI — ML-Based Diabetes Predictor Web Application

A complete Flask web application that uses **Logistic Regression** to predict
diabetes risk from 8 clinical parameters.

---

## 📁 Project Structure

```
diabetes_app/
├── app.py                  # Main Flask application
├── model.py                # ML model training script
├── diabetes_model.pkl      # Trained Logistic Regression model
├── scaler.pkl              # Fitted StandardScaler
├── database.db             # SQLite database (auto-created)
├── requirements.txt        # Python dependencies
├── templates/
│   ├── signup.html         # Signup page (beautiful dark UI)
│   ├── login.html          # Login page
│   ├── verify_otp.html     # OTP verification page
│   └── dashboard.html      # Prediction dashboard
└── static/                 # CSS / JS assets (if any)
```

---

## 🚀 How to Run Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Train with your own Kaggle dataset
Download `diabetes.csv` from:
👉 https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database

Place `diabetes.csv` in the project root, then run:
```bash
python model.py
```
If no CSV is found, the app uses an embedded sample dataset automatically.

### 3. Configure Gmail SMTP (for email features)
Open `app.py` and update:
```python
SMTP_EMAIL    = "your_gmail@gmail.com"
SMTP_PASSWORD = "your_gmail_app_password"   # NOT your account password
```

To create a Gmail App Password:
- Go to myaccount.google.com → Security → 2-Step Verification → App Passwords
- Generate a password for "Mail"

> ⚠️ **Dev Mode**: If SMTP is not configured, the OTP is shown in a flash
> message on screen so you can still test login.

### 4. Start the app
```bash
python app.py
```

Then visit: **http://127.0.0.1:5000**

---

## 🔑 Authentication Flow

```
Signup → Welcome Email
Login  → OTP sent via email
OTP Verify → Access Dashboard
Dashboard → Run Prediction
```

---

## 🧠 ML Model Details

| Property      | Value                                   |
|---------------|-----------------------------------------|
| Algorithm     | Logistic Regression (scikit-learn)      |
| Features      | 8 clinical parameters                   |
| Preprocessing | StandardScaler + median imputation      |
| Dataset       | Pima Indians Diabetes (Kaggle)          |
| Train/Test    | 80% / 20% stratified split              |

### Input Features
1. **Pregnancies** — Number of times pregnant
2. **Glucose** — Plasma glucose (mg/dL)
3. **BloodPressure** — Diastolic BP (mmHg)
4. **SkinThickness** — Triceps fold (mm)
5. **Insulin** — 2-hour serum insulin (μU/mL)
6. **BMI** — Body mass index
7. **DiabetesPedigreeFunction** — Genetic risk score
8. **Age** — Patient age (years)

---

## 🔐 Security Features
- SHA-256 password hashing
- 6-digit OTP with 10-minute expiry
- OTP invalidation after use
- Session-based authentication
- Flask flash messages for feedback

---

## 🛠️ Technologies Used
- **Backend**: Python, Flask, SQLite
- **ML**: scikit-learn (Logistic Regression), NumPy, Pandas
- **Frontend**: HTML5, CSS3, Bootstrap 5, Font Awesome
- **Email**: Gmail SMTP (smtplib)
- **Security**: hashlib (SHA-256), session management
