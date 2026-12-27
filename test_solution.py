"""Run with python -m unittest -v after generating the deliverables."""

import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import RateModel, market_context
from predict import check_inputs
from score import validate_december, validate_predictions


class SolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
        cls.batch = pd.read_csv("data/validation.csv", parse_dates=["date"])

    def test_outputs(self):
        sub = pd.read_csv("validation_predictions.csv")
        template = pd.read_csv("data/validation_predictions_template.csv")
        check_inputs(self.train, self.batch, template)
        validate_predictions(sub)
        pd.testing.assert_series_equal(sub.load_id, template.load_id)
        chart = pd.read_csv("december_predictions.csv")
        validate_december(chart)
        original = pd.read_csv("data/december_chart_inputs.csv")
        pd.testing.assert_frame_equal(chart.iloc[:, :-1], original.iloc[:, :-1])

    def test_checks_fail_on_duplicate_id(self):
        broken = self.batch.copy()
        broken.loc[0, "load_id"] = broken.loc[1, "load_id"]
        with self.assertRaises(ValueError):
            check_inputs(self.train, broken, self.batch)

    def test_later_days_do_not_change_earlier_context(self):
        prefix = self.batch[self.batch.date.dt.month == 11]
        for full, early in zip(
            market_context(self.train, self.batch), market_context(self.train, prefix)
        ):
            pd.testing.assert_series_equal(full.loc[early.index], early)

    def test_new_cities_and_unstable_signal(self):
        with threadpool_limits(limits=1):
            model = RateModel().fit(self.train.iloc[:3000])
            batch = self.batch.iloc[:400].copy()
            batch["pickup"] = "New location"
            batch.loc[0, "weight"] = np.nan
            pred = model.predict(batch)
            batch["quote_signal"] = -1000
            batch["load_id"] = "unused"
            shuffled = batch.sample(frac=1, random_state=13)
            new = pd.Series(model.predict(shuffled), index=shuffled.index).sort_index()
            np.testing.assert_allclose(new, pred, rtol=1e-9)
            self.assertTrue((np.isfinite(pred) & (pred > 0)).all())


if __name__ == "__main__":
    unittest.main()
