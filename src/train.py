import sys
import os

# Fix path so Python finds the root folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
from src.feature_engineering import preprocess_and_split
from src.model import get_model

def train():
    print("1. Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = preprocess_and_split()

    print("2. Initializing Random Forest model...")
    model = get_model("random_forest")

    print("3. Training model (this may take a few seconds)...")
    model.fit(X_train, y_train)

    # Ensure output directory exists and save model
    os.makedirs("outputs/models", exist_ok=True)
    model_path = "outputs/models/insider_threat_model.pkl"
    joblib.dump(model, model_path)
    
    print(f"\nTraining complete! Model saved to {model_path}")
    return model, X_test, y_test

if __name__ == "__main__":
    train()