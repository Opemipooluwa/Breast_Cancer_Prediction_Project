import os
import joblib
import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# -------------------------
# CONFIG
# -------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), "breast_cancer_model.pkl")

# Allowed features from the assignment
ALLOWED_FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean symmetry",
]

# Pick EXACTLY 5 features (strong, reliable set)
SELECTED_FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean concavity",
]


def main():
    # 1) Load dataset
    data = load_breast_cancer()
    X_full = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="diagnosis")

    # The dataset target is:
    # 0 = malignant, 1 = benign (sklearn default)
    # But your assignment says target variable diagnosis: Benign/Malignant
    # We'll convert to:
    # 0 = Benign, 1 = Malignant (more intuitive)
    y = y.map({1: 0, 0: 1})  # benign->0, malignant->1

    # 2) Preprocessing
    # 2.1 Missing values check (usually none, but MUST be checked)
    missing = X_full.isna().sum().sum()
    if missing > 0:
        # If missing exist, fill with median (safe for numeric)
        X_full = X_full.fillna(X_full.median(numeric_only=True))

    # 2.2 Feature selection (must use only allowed)
    # Ensure selected are allowed and exist
    for f in SELECTED_FEATURES:
        if f not in ALLOWED_FEATURES:
            raise ValueError(f"Feature not allowed by assignment: {f}")
        if f not in X_full.columns:
            raise ValueError(f"Feature not found in dataset: {f}")

    X = X_full[SELECTED_FEATURES].copy()

    # 2.3 Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 2.4 Feature scaling (mandatory for distance-based models; safe for Logistic Regression too)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3) Model training (Logistic Regression)
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X_train_scaled, y_train)

    # 4) Evaluation
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("=== Evaluation Metrics ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")

    # 5) Save model to disk (joblib)
    package = {
        "model": model,
        "scaler": scaler,
        "features": SELECTED_FEATURES
    }
    joblib.dump(package, MODEL_PATH)
    print(f"\nSaved model package to: {MODEL_PATH}")

    # 6) Reload and predict WITHOUT retraining (required)
    loaded = joblib.load(MODEL_PATH)
    loaded_model = loaded["model"]
    loaded_scaler = loaded["scaler"]
    loaded_features = loaded["features"]

    # Example prediction on first test sample
    sample = X_test.iloc[0:1][loaded_features]
    sample_scaled = loaded_scaler.transform(sample)
    pred = loaded_model.predict(sample_scaled)[0]

    label = "Malignant" if pred == 1 else "Benign"
    print("\n=== Reload Test (No Retraining) ===")
    print("Sample input:", sample.to_dict(orient="records")[0])
    print("Prediction:", label)


if __name__ == "__main__":
    main()
