# RECON-SL monthly electricity forecasting dataset

This prepared dataset contains 88,518 one-month-ahead forecasting examples from Sri Lankan households served by Lanka Electricity Company. Each row pairs the previous three consecutive billing readings with the observed reading for the forecast month.

## Source and licence

The source is LIRNEasia's [Sri Lankan Residential Electricity Consumption dataset](https://www.kaggle.com/datasets/lirneasia/sri-lankan-residential-electricity-consumption), version 2, file `data/data/consumption_data/non_smart_meter/monthly_consumption.csv`. The [dataset reference](https://doi.org/10.21227/n1dk-q860) and [authors' datasheet](https://arxiv.org/abs/2609.28783) credit Chanuka Algama, Merl Chandana, Isuruni Fernando, Dinithi Dissanayake, Amanda Ariyaratne, Nipuni Habaragamuwa, Pasindu Ranage, Jesús Ramos, and Kasun Amarasinghe. The authors' datasheet specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The prepared CSV is shared under the same licence with the changes described below.

## Columns

| Column | Meaning |
| --- | --- |
| `forecast_month` | Year and month of the reading being predicted, in YYYY-MM format. |
| `usage_1_month_ago` | Billed electricity units one calendar month before the forecast month. |
| `usage_2_months_ago` | Billed electricity units two calendar months before the forecast month. |
| `usage_3_months_ago` | Billed electricity units three calendar months before the forecast month. |
| `actual_usage` | Observed billed electricity units in the forecast month. This is the target. |

## Preparation and limitations

The source file contains 101,575 rows from 4,063 households between October 2022 and October 2024. The preparation script parses thousands separators, preserves recorded zeros, and requires four consecutive nonblank readings per example. It uses household identifiers to construct the examples and omits them from the export. Forecast months run from January 2023 to October 2024. The project uses 76,462 examples through July 2024 for development and 12,056 examples from August through October 2024 for final evaluation.

Rows can share households and overlap in their billing history. Use chronological splits for one-month forecasting. The sample covers participating LECO households. Results may differ in other regions or billing periods. The publisher's README uses an ambiguous unit label, so the project reports error in billed electricity units.

Run `python prepare_dataset.py` from the project root with the original monthly CSV at `data_analysis/source/monthly_consumption.csv` to reproduce the export.
