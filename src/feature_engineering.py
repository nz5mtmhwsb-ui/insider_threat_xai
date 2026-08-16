import sys
import os

# Fix path so Python finds the root folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from sklearn.model_selection import train_test_split
from src.dataset import load_raw_data

def preprocess_and_split(df=None, target_col="is_malicious"):
    if df is None:
        df = load_raw_data()
    
    # Separate features (X) and target (y)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Convert categorical text columns to numbers
    X = pd.get_dummies(X, drop_first=True)
    
    # Split into 80% train / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preprocess_and_split()
    print("\nFeature engineering complete!")
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")