# Freight rate prediction | November–December 2025

[12,000 predictions](validation_predictions.csv) · [Report](freight_rate_report.pdf) · [December chart](scorer_results/candidate_december.png) · [Backtests](results/backtests.csv)

Across 28,890 historical forecasts, the model reduced mean absolute error from **$156.94 to $82.88 per load**. The median absolute error was $19.41. The largest 1% of errors accounted for 61.66% of total absolute error.

The model estimates the log of the posted rate per mile. It learns smooth distance and weight curves, local geographic effects, adjustments for individual routes, and equipment-specific changes approaching quarter end. Predictions are converted back to dollars per load and rounded to cents. The output follows the template's ID order.

## Reproduce

Use Python 3.12 in a fresh environment. Run from the repository root. The original inputs are excluded from version control. Place the four assessment CSVs in `data/` and use these names (replace filename hyphens with underscores if necessary):

```text
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
python -m unittest -v
python validate.py
```

`predict.py` prints the input checks and fits all 48,000 labeled loads. It writes both completed CSVs alongside the code, leaving the originals intact. `score.py` is the supplied checker: it checks both files and draws the fixed chart. Only Spotter can calculate accuracy on the 12,000 unlabeled rows. `validate.py` independently rebuilds the tables in `results/` and takes longer because it refits each comparison in each time window. No network, GPU, credentials or pre-trained weights are needed after installation.

## Design choices

- **Information available at prediction.** `load_id` is used only for matching. `quote_signal` changes from strongly positive to strongly negative correlation with rate per mile across months, so it is excluded. The model uses the provided coordinates as a common spatial reference. It does not geocode the city names.
- **Missing or implausible values.** Negative weights have similar magnitudes to positive ones and are treated as sign errors. Missing weights use the training median of absolute weight. Missing market indices use the same day's mean, then the last available day or training median. Training and forecast batches are chronological.
- **Batch assumption.** All market readings for a given date are assumed available together. The fixed chart has no index column, so its date selects the corresponding daily mean from the unlabeled batch. Its city coordinates come from training. A real-time quote service would need an as-of market feed or a separately validated lagged feature. The context calculation never uses future prices.
- **Time.** The linear trend is in years since the first training date. To distinguish abrupt changes from the weekly market pattern, subtract the training median daily index change for that weekday and accumulate deviations larger than 0.06 in magnitude. This threshold is a modeling choice. Separate spline curves by equipment cover the final 45 days of a quarter, with a constant value earlier in the quarter.
- **Generalization.** Nearby places activate similar geographic features. Ridge penalties pull sparsely observed city and directed route effects toward zero. An unseen category contributes zero to its one-hot block, leaving distance, geography, equipment, weight and time available. The interaction of distance and market index lets market sensitivity vary by haul length.
- **Robust fit.** Five weighted ridge fits approximate Huber loss in log space. Each update gives residuals above 0.03 in absolute value weight `0.03 / abs(residual)`. No prices are removed. The resulting point estimate targets a typical rate; it does not include an adjustment to estimate the arithmetic mean of rare extreme prices.

## Validation

Each expanding window trains from January through April, June or August and predicts the next two complete months. Training medians, encoders, spline knots and weekday changes are refit at every cutoff. Each of the 28,890 evaluated loads contributes once to pooled metrics. These windows informed model selection, including the lane penalty. They are development results, with no independent final labeled test.

`results/backtests.csv` compares a median-by-equipment-and-distance baseline, the model without calendar and market-shift terms, stronger route regularization, ordinary ridge and the selected robust fit. `results/equipment.csv` breaks out pooled errors. `results/cold_start.csv` measures September–October loads touching every eighth city alphabetically, after excluding all such cities from January–August training. This simulated geographic holdout is separate from pooled metrics.

MAE and median absolute error are USD per load. MAPE, median APE and p90 APE summarize `100 × abs(predicted − posted) / posted`. WAPE divides total absolute error by total posted dollars. RMSE is in USD and gives large misses extra weight. All metrics retain extreme labels.
