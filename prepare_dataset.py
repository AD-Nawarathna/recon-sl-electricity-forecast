"""Export the final attributed forecasting dataset from the RECON-SL source CSV."""

import csv
from pathlib import Path

from evaluate_forecast import DATA, HOLDOUT_MONTHS, forecast_examples


OUTPUT = Path(__file__).parent / "data" / "recon_sl_forecasting.csv"


def main():
    features, targets, months = forecast_examples(DATA, HOLDOUT_MONTHS[-1])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "forecast_month",
            "usage_1_month_ago",
            "usage_2_months_ago",
            "usage_3_months_ago",
            "actual_usage",
        ])
        for index in months.argsort(kind="stable"):
            year, month = divmod(int(months[index]) - 1, 12)
            writer.writerow([
                f"{year:04d}-{month + 1:02d}",
                *features[index].tolist(),
                int(targets[index]),
            ])
    print(f"Wrote {len(targets):,} examples to {OUTPUT}")


if __name__ == "__main__":
    main()
