# Predictive Maintenance: Detecting Equipment Failure from Sensor Data

Large industrial operators run thousands of machines around the clock, and an unplanned
breakdown can be extremely costly. Suncor, for example, runs a predictive maintenance
program across roughly 20,500 critical assets at 14 sites that can flag developing
equipment problems **up to six weeks before failure**, saving an estimated **$37 million
CAD since 2017** by turning emergency repairs into scheduled maintenance
([source](https://www.aveva.com/en/perspectives/success-stories/suncor/)).

This project applies the same underlying idea — using sensor data to flag at-risk equipment
before it fails — at a much smaller, student-project scale.

## Problem

Given live sensor readings from a piece of equipment (temperature, rotational speed,
torque, tool wear), can we predict whether it's at risk of failure *before* it happens?

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
(UCI Machine Learning Repository) — 10,000 records of milling machine operation with
sensor readings and a binary failure label. Only 3.39% of records are failures, which makes
this a realistic, imbalanced classification problem rather than a toy 50/50 dataset.

## Approach

- Used only live-sensor-style features (type, air/process temperature, rotational speed,
  torque, tool wear) — deliberately excluded the dataset's failure-mode columns
  (`TWF`/`HDF`/`PWF`/`OSF`/`RNF`), since those are only known *after* a failure and would
  leak the answer into the model.
- Stratified train/test split to preserve the rare failure class in both sets.
- Compared a logistic regression baseline against a random forest classifier, both with
  balanced class weights to avoid the model just learning to predict "no failure" every time.
- Evaluated with precision, recall, F1, and ROC-AUC for the failure class specifically —
  accuracy is misleading here, since predicting "no failure" for every row would already be
  96.6% accurate while catching zero real failures.

## Results

| Model | Precision (failure) | Recall (failure) | F1 (failure) |
|---|---|---|---|
| Logistic Regression (baseline) | 0.14 | 0.81 | 0.24 |
| **Random Forest** | **0.55** | **0.72** | **0.62** |

Random Forest ROC-AUC: **0.969**

The random forest catches about 72% of real failures while keeping false alarms low enough
to be usable (55% precision) — a much better tradeoff than the baseline, which catches more
failures but is wrong 86% of the time it raises a flag, which would overwhelm a maintenance
team with false alarms.

**Top predictors of failure:** torque, rotational speed, and tool wear — machines under
unusual mechanical stress relative to their tool wear are the ones most likely to fail.
Temperature readings mattered far less on their own. (See `feature_importance.png`.)

## Limitations & next steps

This dataset is a single snapshot per machine, not a time series. A real predictive
maintenance system (like Suncor's) watches trends over time, which is a harder and more
valuable problem. A natural next step would be a time-series version using something like
the NASA turbofan degradation dataset to predict remaining useful life, and tuning the
decision threshold against a specific cost-of-false-alarm vs. cost-of-missed-failure
tradeoff instead of the default cutoff.

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook predictive_maintenance.ipynb
```

## Files

- `predictive_maintenance.ipynb` — full analysis, from EDA through model evaluation
- `ai4i2020.csv` — dataset (UCI AI4I 2020 Predictive Maintenance Dataset)
- `*.png` — saved charts (class balance, correlation heatmap, confusion matrix, feature importance)
