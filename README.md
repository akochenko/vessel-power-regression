# Vessel Power Consumption Regression

Predicting ship power consumption from speed through water and environmental conditions, using a cleaned 10,000-row vessel telemetry dataset.

> **Note on data.** This work was developed during an AI internship at DeepSea Technologies. The original vessel dataset is confidential and is not included here. `src/generate_synthetic_data.py` produces a stand-in dataset with the same schema and equivalent physical relationships, so every script in this repository runs end to end without it.

## Problem

Fuel and power consumption are the dominant operating cost of a commercial vessel. Power demand rises steeply with speed, but the speed that matters is **speed through water (STW)**, not speed over ground (SOG) — a ship moving with a favourable current does less work for the same tracked speed. The dataset only recorded SOG and current components, so STW had to be derived before any model could be fitted.

## Approach

**1. Derive speed through water.** SOG is decomposed into vector components using the vessel's heading, the sea current vector is added, and the magnitude of the resultant gives STW:

```
SOG_u = SOG · cos(θ)          STW = √( (SOG_u + current_u)² + (SOG_v + current_v)² )
SOG_v = SOG · sin(θ)
```

**2. Clean the data.** Missing numeric values are mean-imputed, physically implausible speeds (> 24 knots) are dropped, and outliers are removed with a combined Z-score (|z| < 3) and IQR filter. Wave height is deliberately **excluded** from outlier filtering — heavy weather is genuinely rare but genuinely real, and removing the tail would discard exactly the conditions that most affect power demand.

**3. Model.** Linear and degree-2 polynomial regression are fitted for power against STW and compared on MSE, MAE, MAPE, and R².

## Results

On the synthetic dataset, STW alone explains roughly 93% of the variance in power demand (R² ≈ 0.93, MAPE ≈ 21%). The polynomial fit outperforms the linear one, which is what hydrodynamics predicts — drag scales with roughly the cube of speed, so a straight line systematically under-predicts at the high end of the speed range.

## Repository layout

```
src/
  generate_synthetic_data.py   Create a stand-in dataset (run this first)
  clean_and_model.py           Cleaning, feature derivation, linear regression
  linear_vs_polynomial.py      Linear vs. degree-2 polynomial comparison
  plot_angle_vs_speed.py       Heading against speed through water
  plot_track_3d.py             3D plot of latitude, longitude and time
```

## Running it

```bash
pip install -r requirements.txt
python src/generate_synthetic_data.py
python src/clean_and_model.py
python src/linear_vs_polynomial.py
```

## Possible extensions

Power is currently modelled from STW alone. Wave height, draft, and hull fouling over time are all known drivers, and a multivariate model would likely close much of the remaining error. Regularised regression or gradient boosting would also be worth benchmarking against the polynomial baseline.
