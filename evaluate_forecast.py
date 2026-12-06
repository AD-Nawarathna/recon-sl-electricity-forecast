"""Compare one-month electricity forecasts on three pre-holdout months."""

import argparse
import csv
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits


DATA = Path(__file__).parent / "data_analysis" / "source" / "monthly_consumption.csv"
VALIDATION_MONTHS = [2024 * 12 + month for month in (5, 6, 7)]
HOLDOUT_MONTHS = [2024 * 12 + month for month in (8, 9, 10)]
CONSUMPTION_PATTERN = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)")


def forecast_examples(path, last_month):
    readings = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            billing_date = date.fromisoformat(row["month"])
            month = billing_date.year * 12 + billing_date.month
            if month > last_month:
                continue

            raw = row["consumption"].strip()
            if raw and not CONSUMPTION_PATTERN.fullmatch(raw):
                raise ValueError(f"Invalid consumption reading: {raw!r}")

            household = readings[row["household_ID"]]
            if month in household:
                raise ValueError(f"Duplicate billing month for {row['household_ID']}")
            household[month] = int(raw.replace(",", "")) if raw else None

    features, targets, months = [], [], []
    for history in readings.values():
        for month, observed in history.items():
            prior = [history.get(month - lag) for lag in (1, 2, 3)]
            if observed is not None and all(value is not None for value in prior):
                features.append(prior)
                targets.append(observed)
                months.append(month)
    return np.asarray(features), np.asarray(targets), np.asarray(months)


def spline_gam(knots, estimator):
    additive_terms = ColumnTransformer([
        (
            f"lag_{column + 1}",
            SplineTransformer(n_knots=knots, knots="quantile", include_bias=False),
            [column],
        )
        for column in range(3)
    ])
    return make_pipeline(additive_terms, estimator)


def robust_gam(knots=4):
    return spline_gam(knots, HuberRegressor(epsilon=1.35, alpha=0.1, max_iter=2000))


def explain_forecasts(model, training_center, features):
    terms, regressor = model.steps[0][1], model.steps[1][1]
    centered = terms.transform(features) - training_center
    reference = regressor.intercept_ + training_center @ regressor.coef_
    contributions = []
    for lag in (1, 2, 3):
        columns = terms.output_indices_[f"lag_{lag}"]
        contributions.append(centered[:, columns] @ regressor.coef_[columns])
    return reference, np.column_stack(contributions)


def main():
    features, targets, months = forecast_examples(DATA, VALIDATION_MONTHS[-1])
    models = {"Linear regression": LinearRegression()}
    for knots in (4, 6):
        for penalty in (0.1, 1, 10, 100):
            models[f"GAM ({knots} knots, alpha={penalty})"] = spline_gam(
                knots, Ridge(alpha=penalty)
            )
        models[f"Robust GAM ({knots} knots)"] = robust_gam(knots)

    scores = defaultdict(list)
    for month in VALIDATION_MONTHS:
        train = months < month
        validate = months == month
        x_validation = features[validate]
        y_validation = targets[validate]
        predictions = {
            "Previous month": x_validation[:, 0],
            "Three-month mean": x_validation.mean(axis=1),
        }
        for name, model in models.items():
            model.fit(features[train], targets[train])
            predictions[name] = model.predict(x_validation)
        for name, predicted in predictions.items():
            scores[name].append((
                len(y_validation),
                mean_absolute_error(y_validation, predicted),
                root_mean_squared_error(y_validation, predicted),
            ))

    print("Model                              Pooled MAE  Pooled RMSE  MAE by month")
    for name, folds in scores.items():
        sizes, maes, rmses = np.asarray(folds).T
        mae = np.average(maes, weights=sizes)
        rmse = np.sqrt(np.average(rmses**2, weights=sizes))
        monthly = ", ".join(f"{error:.2f}" for error in maes)
        print(f"{name:35} {mae:10.3f} {rmse:12.3f}  {monthly}")


def run_holdout():
    features, targets, months = forecast_examples(DATA, HOLDOUT_MONTHS[-1])
    train = months < HOLDOUT_MONTHS[0]
    test = np.isin(months, HOLDOUT_MONTHS)
    x_test, y_test = features[test], targets[test]

    linear = LinearRegression().fit(features[train], targets[train])
    robust = robust_gam().fit(features[train], targets[train])
    forecast = robust.predict(x_test)
    predictions = {
        "Previous month": x_test[:, 0],
        "Three-month mean": x_test.mean(axis=1),
        "Linear regression": linear.predict(x_test),
        "Robust GAM": forecast,
    }
    print(f"Training examples: {train.sum()}, holdout examples: {test.sum()}")
    print("Model                      MAE      RMSE   MAE by month")
    for name, prediction in predictions.items():
        monthly_errors = []
        for month in HOLDOUT_MONTHS:
            mask = months[test] == month
            monthly_errors.append(mean_absolute_error(y_test[mask], prediction[mask]))
        monthly = ", ".join(f"{error:.2f}" for error in monthly_errors)
        print(
            f"{name:22} {mean_absolute_error(y_test, prediction):8.3f}"
            f" {root_mean_squared_error(y_test, prediction):9.3f}   {monthly}"
        )

    terms = robust.steps[0][1]
    training_center = terms.transform(features[train]).mean(axis=0)
    reference, contributions = explain_forecasts(robust, training_center, x_test)
    np.testing.assert_allclose(reference + contributions.sum(axis=1), forecast)
    print(f"Explained all {len(forecast)} holdout forecasts.")
    print(f"Example inputs, most recent first: {x_test[0].tolist()}")
    print(f"Reference forecast: {reference:.3f}")
    print(f"Contributions: {contributions[0].round(3).tolist()}")
    print(f"Forecast: {forecast[0]:.3f}, observed: {y_test[0]}")
    print(f"Below-zero holdout forecasts: {np.count_nonzero(forecast < 0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true",
                        help="Evaluate the fixed model on August through October 2024.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.holdout:
            run_holdout()
        else:
            main()
