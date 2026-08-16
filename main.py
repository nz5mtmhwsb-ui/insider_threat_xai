import sys
import os

from src.dataset import load_raw_data
from src.feature_engineering import preprocess_and_split
from src.train import train
from src.evaluate import evaluate_model
from src.explain import generate_explanations

def run_pipeline():
    print("==================================================")
    print("   INSIDER THREAT EXPLAINABLE AI (XAI) PIPELINE   ")
    print("==================================================\n")

    print(">>> STAGE 1 & 2: Data Ingestion & Feature Engineering")
    X_train, X_test, y_train, y_test = preprocess_and_split()
    print(f"Train Shape: {X_train.shape} | Test Shape: {X_test.shape}\n")

    print(">>> STAGE 3: Model Training")
    model, _, _ = train()
    print()

    print(">>> STAGE 4: Model Evaluation")
    evaluate_model()
    print()

    print(">>> STAGE 5: XAI Explanation Generation")
    generate_explanations(sample_size=100)
    print()

    print("==================================================")
    print("   PIPELINE EXECUTION COMPLETED SUCCESSFULLY!    ")
    print("==================================================")

if __name__ == "__main__":
    run_pipeline()