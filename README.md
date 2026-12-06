# Sri Lankan household electricity forecast

This project predicts the next billed electricity reading from a household's previous three monthly readings. It uses billing records from Sri Lanka's Lanka Electricity Company, published by LIRNEasia. The advanced model is a robust spline generalized additive model that can show how each reading contributes to a forecast.

## Dataset

The [prepared forecasting CSV](data/recon_sl_forecasting.csv) contains 88,518 examples. The [data card](data/README.md) documents the source, CC BY 4.0 licence, fields, and preparation.

## Reproduce the results

Install the Python dependencies.

```sh
python -m pip install -r requirements.txt
```

Download the monthly billing CSV from the [original LIRNEasia dataset](https://www.kaggle.com/datasets/lirneasia/sri-lankan-residential-electricity-consumption). Save the file to `data_analysis/source/monthly_consumption.csv`, then run the preparation and evaluation scripts.

```sh
python prepare_dataset.py
python evaluate_forecast.py
python evaluate_forecast.py --holdout
```

On the August–October 2024 holdout, the robust spline model averaged 17.84 billed units of absolute error. The previous-month baseline averaged 18.21 and linear regression averaged 17.71. See the [full evaluation](data_analysis/electricity.md) for model selection and an example explanation.

## Deployment

Run the forecasting app locally with `python -m streamlit run app.py`. The app and the [forecasting notebook](RECON-SL-forecasting-walkthrough.ipynb) both load the fitted GAM in `models/robust_gam.joblib`. The artifact includes the fitted preprocessing and the training reference used to explain each forecast. To rebuild it from the original monthly CSV, run `python train_forecaster.py`. Load the model artifact from this repository.

Run `python -m unittest test_forecast` to verify the saved model against the final evaluation and check the app's forecast and explanation.

The [public Streamlit app](https://recon-sl-electricity-forecast.streamlit.app/) accepts three previous billing readings and shows the forecast with a contribution for each reading.
