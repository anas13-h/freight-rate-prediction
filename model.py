"""Robust additive model of log dollars per mile for batch forecasts."""

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


def market_context(history, batch):
    """Use only index observations. A day may have many available quotes.

    Subtract typical weekday changes before detecting large level shifts.
    Learn the weekly pattern on history and accumulate changes in date order.
    """
    daily = history.groupby("date").market_index.mean().sort_index()
    changes = daily.diff()
    usual = changes.groupby(changes.index.dayofweek).median()
    new = batch.groupby("date").market_index.mean().sort_index()
    if len(new) and new.index.min() <= daily.index.max():
        raise ValueError("Forecast dates must follow the training period")
    daily = pd.concat([daily, new]).ffill()
    excess = daily.diff() - daily.index.dayofweek.map(usual).to_numpy()
    shifts = excess.where(excess.abs() > 0.06, 0).cumsum()
    return daily, shifts


def add_locations(chart, history):
    chart = chart.copy()
    for side in ("pickup", "delivery"):
        cities = history.drop_duplicates(side).set_index(side)
        for suffix in ("_lat", "_lon"):
            chart[side + suffix] = chart[side].map(cities[side + suffix])
    chart["market_index"] = np.nan  # supplied by the batch's same-day mean
    return chart


def geography(frame):
    """Smooth regional effects; neighboring points activate similar basis functions."""
    lat, lon = np.mgrid[24:49:4, -124:-64:4].reshape(2, -1)
    parts = []
    for side in ("pickup", "delivery"):
        dy = frame[side + "_lat"].to_numpy()[:, None] - lat
        dx = frame[side + "_lon"].to_numpy()[:, None] - lon
        parts.append(np.exp(-(dy**2 + dx**2) / (2 * 5**2)))
    basis = parts[0] + parts[1]
    basis[basis < 0.015] = 0
    return basis * 0.15


class RateModel:
    def __init__(self, *, calendar=True, regional=True, lane_scale=0.32, robust=True):
        self.calendar, self.regional = calendar, regional
        self.lane_scale, self.robust = lane_scale, robust

    def design(self, rows, context, fit=False):
        daily, shifts = context
        dt = rows.date
        market = rows.market_index.fillna(dt.map(daily)).fillna(self.market_median)
        weight = rows.weight.abs().replace(0, np.nan).fillna(self.weight_median)
        continuous = np.column_stack([np.log(rows.distance), weight])
        cats = rows[["equipment", "pickup", "delivery"]].copy()
        cats["lane"] = cats.pickup + "|" + cats.delivery
        if fit:
            self.encoder = OneHotEncoder(handle_unknown="ignore").fit(cats)
            self.smooth = SplineTransformer(n_knots=12, include_bias=False).fit(
                continuous
            )
        one_hot = self.encoder.transform(cats)
        eq, origin, dest, lane = np.split(
            np.arange(one_hot.shape[1]),
            np.cumsum([len(c) for c in self.encoder.categories_])[:-1],
        )
        splines = self.smooth.transform(continuous)
        # Scaling a block down increases its effective ridge penalty.
        parts = [
            splines,
            one_hot[:, eq],
            one_hot[:, origin] * 0.18,
            one_hot[:, dest] * 0.18,
            one_hot[:, lane] * self.lane_scale,
        ]
        if self.regional:
            parts.append(geography(rows))
        index = (market.to_numpy() - 1)[:, None]
        parts.extend([index, splines[:, : splines.shape[1] // 2] * index])
        if self.calendar:
            trend = (dt - self.start).dt.days / 365
            parts.append(np.column_stack([trend, dt.map(shifts)]))
            # Learn a different end-of-quarter curve for each equipment type.
            days = (dt + pd.offsets.QuarterEnd(0) - dt).dt.days.clip(upper=45)
            if fit:
                self.quarter = SplineTransformer(n_knots=6, include_bias=False).fit(
                    days.to_frame()
                )
            basis = self.quarter.transform(days.to_frame())
            for flag in one_hot[:, eq].toarray().T:
                parts.append(basis * flag[:, None])
        return hstack(parts, format="csr")

    def fit(self, history):
        self.history = history[["date", "market_index"]].copy()
        self.start = history.date.min()
        self.weight_median = history.weight.abs().replace(0, np.nan).median()
        self.market_median = history.market_index.median()
        context = market_context(self.history, self.history.iloc[:0])
        x = self.design(history, context, fit=True)
        y = np.log(history.posted_rate / history.distance).to_numpy()
        self.reg = Ridge(alpha=0.25, solver="lsqr", tol=2e-6, max_iter=800)
        weights = np.ones(len(history))
        # Iteratively reweighted ridge: bound the influence of extreme prices.
        for _ in range(5 if self.robust else 1):
            self.reg.fit(x, y, sample_weight=weights)
            error = np.abs(y - self.reg.predict(x))
            weights = np.minimum(1, 0.03 / np.maximum(error, 1e-9))
        self.extreme = int((error > 0.2).sum())
        return self

    def predict(self, batch):
        context = market_context(self.history, batch)
        x = self.design(batch, context)
        return batch.distance.to_numpy() * np.exp(self.reg.predict(x))
