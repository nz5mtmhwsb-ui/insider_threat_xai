import sys
import os

# Fix path so Python finds the root folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import joblib
import shap
import matplotlib.pyplot as plt
from src.feature_engineering import preprocess_and_split

def generate_explanations(sample_size=100):
    print("1. Loading saved model and test data...")
    model_path = "outputs/models/insider_threat_model.pkl"
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Run src/train.py first.")
        
    model = joblib.load(model_path)
    _, X_test, _, y_test = preprocess_and_split()

    X_sample = X_test.iloc[:sample_size]

    print(f"2. Computing SHAP values for {sample_size} sample records...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    # Ensure output directory for figures exists
    os.makedirs("outputs/figures", exist_ok=True)
    plot_path = "outputs/figures/shap_summary.png"

    print("3. Generating and saving SHAP summary plot...")
    plt.figure(figsize=(10, 6))
    
    # Extract class 1 (Malicious Threat) SHAP values if multi-dimensional
    if len(shap_values.shape) == 3:
        shap.summary_plot(shap_values[:, :, 1], X_sample, show=False)
    else:
        shap.summary_plot(shap_values, X_sample, show=False)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nExplainability calculation complete! Plot saved to {plot_path}")
    return explainer, shap_values, X_sample

if __name__ == "__main__":
    generate_explanations()