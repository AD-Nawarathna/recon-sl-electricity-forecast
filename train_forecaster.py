"""Fit the selected GAM through July 2024 and save it for inference."""

import joblib
from threadpoolctl import threadpool_limits

from evaluate_forecast import DATA, HOLDOUT_MONTHS, forecast_examples, robust_gam
from forecast_model import MODEL_PATH


def main():
    features, targets, _ = forecast_examples(DATA, HOLDOUT_MONTHS[0] - 1)
    with threadpool_limits(limits=1):
        model = robust_gam().fit(features, targets)
    terms = model.named_steps["columntransformer"]
    artifact = {
        "model": model,
        "training_center": terms.transform(features).mean(axis=0),
        "upper_bounds": features.max(axis=0),
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH, compress=3)
    print(f"Saved {MODEL_PATH.name} from {len(features):,} training examples.")


if __name__ == "__main__":
    main()
