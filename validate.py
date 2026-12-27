"""Expanding windows, model comparisons and a separate new-city stress test."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import RateModel


def summarize(label, actual, predicted):
    err = np.abs(actual.to_numpy() - predicted)
    pct = err / actual.to_numpy() * 100
    return {
        "model": label,
        "n": len(err),
        "mae": err.mean(),
        "median_ae": np.median(err),
        "mape": pct.mean(),
        "median_ape": np.median(pct),
        "p90_ape": np.percentile(pct, 90),
        "wape": 100 * err.sum() / actual.sum(),
        "rmse": np.sqrt(np.mean(err**2)),
    }


def baseline(train, test):
    # Training-only median rate per mile by equipment and mileage band.
    def groups(frame):
        return [
            frame.equipment,
            pd.cut(
                frame.distance,
                [0, 150, 250, 400, 600, 900, 1200, 1600, 2000, 2500, np.inf],
            ),
        ]

    rpm = train.posted_rate / train.distance
    table = rpm.groupby(groups(train), observed=True).median()
    rates = table.reindex(pd.MultiIndex.from_arrays(groups(test))).fillna(rpm.median())
    return rates.to_numpy() * test.distance.to_numpy()


def backtest(data):
    scores, predictions = [], []
    for month in (5, 7, 9):
        train = data[data.date.dt.month < month]
        test = data[data.date.dt.month.isin([month, month + 1])]
        assert train.date.max() < test.date.min()
        features = test.drop(columns="posted_rate")
        block = test[["date", "posted_rate", "equipment"]].copy()
        block["Median baseline"] = baseline(train, features)
        for label, settings in [
            ("No calendar or shifts", {"calendar": False}),
            ("Stronger lane penalty", {"lane_scale": 0.15}),
            ("Ordinary ridge", {"robust": False}),
            ("Robust model", {}),
        ]:
            block[label] = RateModel(**settings).fit(train).predict(features)
        predictions.append(block)
        period = test.date.min().strftime("%b") + "-" + test.date.max().strftime("%b")
        for label in block.columns[3:]:
            metrics = summarize(label, block.posted_rate, block[label].values)
            scores.append(dict(period=period, train_n=len(train), **metrics))
        print(f"{period}: MAE ${scores[-1]['mae']:.2f}", flush=True)
    all_rows = pd.concat(predictions)
    for label in all_rows.columns[3:]:
        metrics = summarize(label, all_rows.posted_rate, all_rows[label].values)
        scores.append(dict(period="Pooled", **metrics))
    return pd.DataFrame(scores), all_rows


def cold_start(data):
    # Select every eighth city alphabetically, without reference to prices.
    cities = sorted(set(data.pickup) | set(data.delivery))[::8]
    hidden = data.pickup.isin(cities) | data.delivery.isin(cities)
    train = data[(data.date.dt.month < 9) & ~hidden]
    test = data[(data.date.dt.month >= 9) & hidden]
    print("Held-out cities:", ", ".join(cities), flush=True)
    results = []
    for regional in (False, True):
        model = RateModel(regional=regional).fit(train)
        pred = model.predict(test.drop(columns="posted_rate"))
        results.append(
            summarize(
                "With geography" if regional else "Without geography",
                test.posted_rate,
                pred,
            )
        )
    return pd.DataFrame(results)


def main():
    data = pd.read_csv("data/train_test.csv", parse_dates=["date"])
    out = Path("results")
    out.mkdir(exist_ok=True)
    scores, rows = backtest(data)
    scores.to_csv(out / "backtests.csv", index=False, float_format="%.5f")
    print(scores.round(3).to_string(index=False), flush=True)
    by_equipment = [
        summarize(name, part.posted_rate, part["Robust model"].values)
        for name, part in rows.groupby("equipment")
    ]
    pd.DataFrame(by_equipment).to_csv(
        out / "equipment.csv", index=False, float_format="%.5f"
    )
    errors = (rows["Robust model"] - rows.posted_rate).abs()
    tail_n = int(np.ceil(len(errors) * 0.01))
    print(
        f"Largest {tail_n} errors account for {errors.nlargest(tail_n).sum() / errors.sum():.2%} of absolute error."
    )
    cold = cold_start(data)
    cold.to_csv(out / "cold_start.csv", index=False, float_format="%.5f")
    print(cold.round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
