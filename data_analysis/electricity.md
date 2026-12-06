# RECON-SL monthly electricity forecast

Selected source: LIRNEasia's [RECON-SL Kaggle release](https://www.kaggle.com/datasets/lirneasia/sri-lankan-residential-electricity-consumption), version 2, monthly billing file only. Lanka Electricity Company supplied the consumption records. The [authors' datasheet](https://arxiv.org/abs/2609.28783) specifies CC BY 4.0.

The local file `source/monthly_consumption.csv` matches the publisher's listed size of 2,175,982 bytes. Its SHA-256 is `3453dcf06b584582392b002a2f583fc3bca7d388d2bbaec8b825dcc264992906`.

## Findings

- The CSV contains 101,575 household-month rows for 4,063 households, with one row per household per month from October 2022 through October 2024. This is 25 calendar months in the file, while the repository README says 20.
- There are 590 blank readings, 57 readings formatted with thousands separators, and 2,332 zeros. Parse the separators, preserve observed zeros provisionally, and exclude forecast examples that lack any of the required four consecutive readings.
- This gives 88,518 examples with three preceding readings and a known target: 76,462 through July 2024 and 12,056 from August through October 2024.
- The README labels monthly consumption as KW. Refer to billed electricity units while reconciling the field's unit against the provider's documentation.

## Prediction and evaluation

Use the three latest consecutive monthly readings to predict the next month's billed consumption. For one example in the file, the inputs are 116, 120, and 129 and the following month's observed consumption is 102. Household ID is used to order readings and create examples.

On 12,070 examples from May through July 2024, the previous-month baseline has an MAE of 20.59 billed units. The three-month mean has an MAE of 21.91. Use rolling chronological validation within the development period for model selection and reserve August–October 2024 for the final evaluation. At each monthly forecast date, features may use actual readings available through the previous month.

Compare the two baselines and linear regression with a penalized spline generalized additive model. Keep the most accurate eligible advanced model based on validation MAE and report the final comparison. Use its fitted terms to explain individual predictions in the app.

## First model comparison

Each run trained on all months before the validation month. Scores below pool the same 12,070 forecasts across May, June, and July 2024.

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Previous month | 20.593 | 46.488 |
| Three-month mean | 21.913 | 45.430 |
| Linear regression | 20.290 | 42.668 |
| Best squared-error spline GAM | 20.350 | 43.414 |
| Robust spline GAM, four knots per lag | 20.187 | 44.896 |

The robust spline GAM used Huber loss with epsilon 1.35 and an L2 penalty of 0.1. It had the lowest pooled validation MAE by 0.103 billed units over linear regression. Linear regression had the lowest RMSE and lower MAE than the robust GAM in May and June. Treat the robust GAM as the current candidate for the held-out comparison.

## Final chronological evaluation

The fixed models trained on 76,462 examples through July 2024. Evaluation used 12,056 forecasts across August–October 2024, using only readings from before each forecast month.

| Model | MAE | RMSE | August MAE | September MAE | October MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous month | 18.209 | 49.282 | 17.84 | 18.04 | 18.75 |
| Three-month mean | 18.901 | 45.659 | 18.86 | 18.86 | 18.98 |
| Linear regression | 17.712 | 44.889 | 17.40 | 17.66 | 18.07 |
| Robust spline GAM | 17.839 | 47.125 | 17.54 | 17.88 | 18.10 |

Linear regression had the lowest held-out MAE and RMSE. The robust GAM was selected among the advanced candidates using validation MAE. On the holdout its MAE improved by 0.370 billed units over the previous-month benchmark and was 0.127 units above linear regression. These are descriptive differences.

For each holdout forecast, the script verified that the reference forecast plus the three fitted lag contributions reconstructs the prediction. The reference is the model's average prediction on the training inputs. For readings 73, 93, and 63, newest first, the reference was 119.580 and the respective contributions were −32.711, −6.331, and −5.678. The forecast was 74.860 and the actual reading was 76.
