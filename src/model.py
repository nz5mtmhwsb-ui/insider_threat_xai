from sklearn.ensemble import RandomForestClassifier

def get_model(model_type="random_forest"):
    """
    Returns an initialized machine learning model.
    """
    if model_type == "random_forest":
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss")
    else:
        raise ValueError(f"Unsupported model type: {model_type}")