"""Streamlit interface for the RECON-SL one-month electricity forecast."""

import csv
from pathlib import Path

import numpy as np
import streamlit as st
from threadpoolctl import threadpool_limits

from evaluate_forecast import explain_forecasts, robust_gam


DATASET = Path(__file__).parent / "data" / "recon_sl_forecasting.csv"
LAG_COLUMNS = ("usage_1_month_ago", "usage_2_months_ago", "usage_3_months_ago")
LAG_LABELS = ("Most recent month", "Two months ago", "Three months ago")
FIRST_TEST_MONTH = "2024-08"


@st.cache_resource(show_spinner="Loading the forecast model")
def load_forecaster():
    with DATASET.open(newline="", encoding="utf-8") as stream:
        training = [
            row for row in csv.DictReader(stream)
            if row["forecast_month"] < FIRST_TEST_MONTH
        ]
    inputs = np.array([[int(row[column]) for column in LAG_COLUMNS] for row in training])
    actual = np.array([int(row["actual_usage"]) for row in training])
    with threadpool_limits(limits=1):
        model = robust_gam().fit(inputs, actual)
    spline_terms = model.named_steps["columntransformer"]
    center = spline_terms.transform(inputs).mean(axis=0)
    return model, center, inputs.max(axis=0)


st.set_page_config(page_title="Sri Lanka electricity forecast", page_icon="⚡")
st.title("Sri Lanka electricity forecast")
st.write("Estimate your next month’s electricity use from three consecutive bills.")

model, center, upper_bounds = load_forecaster()
with st.form("electricity_readings"):
    st.subheader("Your last three bills")
    st.caption("Enter the electricity units used on each bill.")
    readings = [
        st.number_input(label, min_value=0, value=example, step=1, key=column)
        for label, column, example in zip(LAG_LABELS, LAG_COLUMNS, (73, 93, 63))
    ]
    submitted = st.form_submit_button("Forecast next month", type="primary")

if submitted:
    if any(value > bound for value, bound in zip(readings, upper_bounds)):
        st.warning("At least one reading exceeds the model’s training range. Treat this forecast with extra caution.")
    features = np.array([readings], dtype=float)
    forecast = float(model.predict(features)[0])
    reference, effects = explain_forecasts(model, center, features)

    st.metric("Estimated next-month use", f"{forecast:,.2f} billed units")
    st.subheader("What moved the forecast?")
    st.write(
        f"The model starts at its average training forecast of **{reference:,.2f} units**. "
        "Each past reading moves that starting value up or down."
    )
    st.table([
        {"Billing period": label, "Units entered": reading, "Effect on forecast": f"{effect:+,.2f}"}
        for label, reading, effect in zip(LAG_LABELS, readings, effects[0])
    ])
    st.caption("The reference and effects add up to the forecast, allowing for rounding.")

with st.expander("Model and data"):
    st.write(
        "The robust spline model uses historical LECO billing data. Its average absolute "
        "error on the August–October 2024 test was 17.84 billed units. "
        "Accuracy may differ for households outside the sample or in later periods."
    )
    st.markdown(
        "[Dataset and data card](https://github.com/AD-Nawarathna/recon-sl-electricity-forecast/tree/main/data)"
    )
