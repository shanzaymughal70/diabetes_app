"""
model.py - Diabetes Prediction Model Training
Uses Logistic Regression on the Pima Indians Diabetes Dataset
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

def train_and_save_model():
    """
    Train a Logistic Regression model on the diabetes dataset
    and save it as a pickle file along with the scaler.
    """

    print("=" * 50)
    print("  Diabetes Prediction Model Training")
    print("=" * 50)

    # ----------------------------------------------------------------
    # 1. LOAD DATASET
    # ----------------------------------------------------------------
    # Try to load from local file first; otherwise use the built-in
    # Pima Indians dataset embedded here for portability.
    dataset_path = "diabetes.csv"

    if os.path.exists(dataset_path):
        print(f"\n[INFO] Loading dataset from '{dataset_path}'...")
        df = pd.read_csv(dataset_path)
    else:
        print("\n[INFO] 'diabetes.csv' not found. Using built-in sample dataset...")
        # Built-in representative sample (subset of Pima Indians Diabetes Dataset)
        data = {
            'Pregnancies':              [6,1,8,1,0,5,3,10,2,8,4,10,10,1,5,7,0,7,1,1,3,8,7,9,11,10,7,1,13,5,
                                         2,7,0,3,9,3,5,1,7,2,0,5,2,3,1,4,0,6,5,0,3,5,7,2,9,6,1,4,5,6],
            'Glucose':                  [148,85,183,89,137,116,78,115,197,125,110,168,139,189,166,100,118,107,103,115,
                                         126,99,196,119,143,125,147,97,145,117,112,158,105,107,105,158,88,196,193,95,
                                         99,109,112,107,103,111,132,100,93,142,163,197,150,100,125,112,107,173,93,130],
            'BloodPressure':            [72,66,64,66,40,74,50,0,70,96,92,74,80,60,72,0,84,74,30,70,88,84,90,80,94,
                                         70,76,66,82,92,68,76,0,82,86,62,58,70,54,80,70,76,68,76,68,72,78,0,66,80,
                                         72,70,76,0,84,72,88,70,86,72],
            'SkinThickness':            [35,29,0,23,35,0,32,0,45,0,0,0,0,23,19,0,47,0,0,0,0,0,0,35,33,26,0,15,19,
                                         0,23,0,0,0,0,27,11,0,12,35,27,17,22,17,23,23,0,0,29,0,0,45,29,0,0,0,23,0,19,0],
            'Insulin':                  [0,0,0,94,168,0,88,0,543,0,0,0,0,846,175,0,230,0,0,0,0,0,0,0,146,115,0,0,
                                         110,0,0,0,0,0,0,99,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,225,0,0,0,0,0,105,235,0],
            'BMI':                      [33.6,26.6,23.3,28.1,43.1,25.6,31.0,35.3,30.5,0,37.6,38.0,27.1,30.1,25.8,
                                         30.0,45.8,29.6,10.3,34.6,43.3,35.4,39.8,29.0,36.6,31.1,39.4,26.2,22.2,34.1,
                                         26.4,31.6,30.0,0,24.6,22.0,26.2,26.1,20.8,34.2,32.0,25.4,35.4,22.1,27.0,
                                         37.1,0,30.0,28.9,26.8,33.0,44.0,32.0,27.1,30.1,26.2,33.3,40.7,27.8,37.6],
            'DiabetesPedigreeFunction': [0.627,0.351,0.672,0.167,2.288,0.201,0.248,0.134,0.158,0.232,0.191,0.537,
                                         1.441,0.398,0.587,0.484,0.551,0.254,0.140,0.481,0.665,0.304,0.451,0.263,
                                         0.254,0.205,0.257,0.440,0.245,0.337,0.261,0.587,0.215,0.543,0.167,0.207,
                                         0.200,0.144,0.191,0.652,0.332,0.558,0.074,0.544,0.551,0.540,0.158,0.484,
                                         0.223,0.238,0.272,0.360,0.223,0.481,0.398,0.449,0.340,0.481,0.225,0.232],
            'Age':                      [50,31,32,21,33,30,26,29,53,54,30,34,57,59,51,32,31,31,21,30,47,30,41,42,
                                         51,41,49,27,57,55,24,27,22,23,23,43,31,62,30,29,25,22,24,22,46,30,24,32,
                                         40,26,26,33,37,30,51,32,62,27,35,34],
            'Outcome':                  [1,0,1,0,1,0,1,0,1,1,0,1,0,1,1,1,1,1,0,0,1,0,1,1,1,1,1,0,0,0,
                                         0,1,0,0,0,1,0,1,1,0,1,0,0,0,1,0,0,0,0,0,0,1,0,0,0,1,0,1,0,0]
        }
        df = pd.DataFrame(data)

    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Columns: {list(df.columns)}")

    # ----------------------------------------------------------------
    # 2. PREPROCESSING
    # ----------------------------------------------------------------
    print("\n[INFO] Preprocessing data...")

    # Replace zeros with NaN for columns where 0 is biologically impossible
    zero_not_valid = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    df[zero_not_valid] = df[zero_not_valid].replace(0, np.nan)

    # Fill missing values with median (robust to outliers)
    for col in zero_not_valid:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"  -> Filled missing '{col}' with median: {median_val:.2f}")

    # Final check – drop any remaining rows with NaN
    df.dropna(inplace=True)
    print(f"  -> Rows after imputation: {len(df)}")

    # ----------------------------------------------------------------
    # 3. FEATURE / TARGET SPLIT
    # ----------------------------------------------------------------
    feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

    X = df[feature_cols]
    y = df['Outcome']

    print(f"\n[INFO] Features: {feature_cols}")
    print(f"[INFO] Class distribution:\n{y.value_counts()}")

    # ----------------------------------------------------------------
    # 4. TRAIN / TEST SPLIT
    # ----------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n[INFO] Training samples: {len(X_train)} | Test samples: {len(X_test)}")

    # ----------------------------------------------------------------
    # 5. FEATURE SCALING
    # ----------------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # ----------------------------------------------------------------
    # 6. MODEL TRAINING
    # ----------------------------------------------------------------
    print("\n[INFO] Training Logistic Regression model...")
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        C=1.0,           # Regularization strength
        solver='lbfgs'
    )
    model.fit(X_train_scaled, y_train)

    # ----------------------------------------------------------------
    # 7. EVALUATION
    # ----------------------------------------------------------------
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n[RESULT] Model Accuracy: {acc * 100:.2f}%")
    print("\n[RESULT] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes', 'Diabetes']))

    print("[RESULT] Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # ----------------------------------------------------------------
    # 8. SAVE MODEL & SCALER
    # ----------------------------------------------------------------
    with open('diabetes_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print("\n[SUCCESS] Model saved as 'diabetes_model.pkl'")
    print("[SUCCESS] Scaler saved as 'scaler.pkl'")
    print("=" * 50)

    return model, scaler, acc


if __name__ == '__main__':
    train_and_save_model()
