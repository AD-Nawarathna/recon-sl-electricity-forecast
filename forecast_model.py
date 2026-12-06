"""Load and use the fitted GAM shipped with the project."""

from pathlib import Path

import joblib

from evaluate_forecast import explain_forecasts


MODEL_PATH = Path(__file__).parent / "models" / "robust_gam.joblib"


def load_forecaster():
    """Load the trusted model artifact included in this repository."""
    return joblib.load(MODEL_PATH)


def predict_and_explain(forecaster, features):
    model = forecaster["model"]
    reference, contributions = explain_forecasts(model, forecaster["training_center"], features)
    return model.predict(features), reference, contributions
