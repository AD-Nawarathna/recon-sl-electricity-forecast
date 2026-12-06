"""Regression checks for the saved GAM and the Streamlit prediction form."""

import csv
from pathlib import Path
import unittest

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from streamlit.testing.v1 import AppTest

from forecast_model import load_forecaster, predict_and_explain


ROOT = Path(__file__).parent
EXAMPLE = np.array([[73, 93, 63]])


class ForecastTest(unittest.TestCase):
    def test_saved_model_reproduces_holdout(self):
        with (ROOT / "data" / "recon_sl_forecasting.csv").open(newline="", encoding="utf-8") as stream:
            holdout = [row for row in csv.DictReader(stream) if row["forecast_month"] >= "2024-08"]

        columns = ("usage_1_month_ago", "usage_2_months_ago", "usage_3_months_ago")
        features = np.array([[int(row[column]) for column in columns] for row in holdout])
        actual = np.array([int(row["actual_usage"]) for row in holdout])
        forecast, reference, effects = predict_and_explain(load_forecaster(), features)

        self.assertEqual(len(forecast), 12056)
        self.assertAlmostEqual(mean_absolute_error(actual, forecast), 17.839, places=3)
        self.assertAlmostEqual(root_mean_squared_error(actual, forecast), 47.125, places=3)
        np.testing.assert_allclose(reference + effects.sum(axis=1), forecast)

    def test_app_matches_shared_model(self):
        forecast, reference, effects = predict_and_explain(load_forecaster(), EXAMPLE)
        self.assertEqual(f"{forecast[0]:.2f}", "74.86")
        self.assertEqual(f"{reference:.2f}", "119.58")
        self.assertEqual([f"{effect:+.2f}" for effect in effects[0]], ["-32.71", "-6.33", "-5.68"])

        app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
        self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, f"{forecast[0]:.2f} billed units")
        self.assertEqual(list(app.table[0].value["Effect on forecast"]), [
            f"{effect:+.2f}" for effect in effects[0]
        ])

        for field in app.number_input:
            field.set_value(0)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(float(app.metric[0].value.split()[0]), 0)
        app.number_input[0].set_value(4000)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.warning), 1)


if __name__ == "__main__":
    unittest.main()
