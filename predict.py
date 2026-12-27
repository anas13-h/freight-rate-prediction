"""Generate both requested files, preserving IDs and the fixed chart inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import RateModel, add_locations
from score import validate_december, validate_predictions


def check_inputs(train, batch, template):
    for df in (train, batch, template):
        if df.load_id.isna().any() or not df.load_id.is_unique:
            raise ValueError("Missing or duplicate input IDs")
    if set(template.load_id) != set(batch.load_id):
        raise ValueError("Template and batch IDs differ")
    if train.date.max() >= batch.date.min() or set(train.load_id) & set(batch.load_id):
        raise ValueError("Overlapping prediction and training data")
    for column in (train.posted_rate, train.distance, batch.distance):
        if not (np.isfinite(column) & (column > 0)).all():
            raise ValueError(
                "Distances and training prices must be finite and positive"
            )


def profile(train, batch):
    history = set(zip(train.pickup, train.delivery))
    known = set(train.pickup) | set(train.delivery)
    print("New cities:", sorted((set(batch.pickup) | set(batch.delivery)) - known))
    print(
        "Loads with new endpoints:",
        (~batch.pickup.isin(known) | ~batch.delivery.isin(known)).sum(),
    )
    print(
        "Loads on new lanes:",
        sum(pair not in history for pair in zip(batch.pickup, batch.delivery)),
    )
    for name, df in [("Train", train), ("Forecast", batch)]:
        print(
            name,
            len(df),
            "rows, missing weight / negative weight / missing index:",
            df.weight.isna().sum(),
            (df.weight < 0).sum(),
            df.market_index.isna().sum(),
        )
    print("Monthly Spearman correlation: quote signal vs. dollars per mile")
    for month, group in train.groupby(train.date.dt.month):
        rpm = group.posted_rate / group.distance
        print(month, round(group.quote_signal.corr(rpm, method="spearman"), 3))
    rpm = train.posted_rate / train.distance
    print("Median dollars/mile by mileage band:")
    print(
        rpm.groupby(
            pd.cut(train.distance, [0, 300, 1000, 2000, np.inf]), observed=True
        ).median()
    )


def main():
    data = Path("data")
    train = pd.read_csv(data / "train_test.csv", parse_dates=["date"])
    batch = pd.read_csv(data / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(data / "validation_predictions_template.csv")
    chart = pd.read_csv(data / "december_chart_inputs.csv", parse_dates=["date"])
    check_inputs(train, batch, template)
    profile(train, batch)
    model = RateModel().fit(train)
    print("Training rows with absolute log error above 0.20:", model.extreme)
    # The fixed route has no index column. Appending it to the batch gives
    # each date access to the same observed index mean without altering it.
    query = pd.concat(
        [batch, add_locations(chart.drop(columns="predicted_rate"), train)],
        ignore_index=True,
    )
    rates = model.predict(query).round(2)
    lookup = pd.Series(rates[: len(batch)], index=batch.load_id)
    template["predicted_rate"] = template.load_id.map(lookup)
    chart["predicted_rate"] = rates[len(batch) :]
    validate_predictions(template)
    validate_december(chart)
    template.to_csv("validation_predictions.csv", index=False, float_format="%.2f")
    chart.to_csv(
        "december_predictions.csv",
        index=False,
        float_format="%.2f",
        date_format="%Y-%m-%d",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
