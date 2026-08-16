import sys
import os

# Fix path so Python finds the root folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from src.feature_engineering import preprocess_and_split

def evaluate_model():
    print("1. Loading trained model and test data...")
    model_path = "outputs/models/insider_threat_model.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Run src/train.py first.")
    
    model = joblib.load(model_path)
    _, X_test, _, y_test = preprocess_and_split()

    print("2. Generating predictions on test set...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else "N/A"
    cm = confusion_matrix(y_test, y_pred)

    print("\n================ MODEL PERFORMANCE METRICS ================")
    print(f"Accuracy  : {acc * 100:.2f}%")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc if isinstance(auc, str) else f'{auc:.4f}'}")
    print("==========================================================")
    
    print("\nConfusion Matrix:")
    print(f" True Negatives (Normal flagged as Normal) : {cm[0][0]}")
    print(f" False Positives (Normal flagged as Threat): {cm[0][1]}")
    print(f" False Negatives (Threat missed)          : {cm[1][0]}")
    print(f" True Positives (Threat correctly caught) : {cm[1][1]}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

if __name__ == "__main__":
    evaluate_model()