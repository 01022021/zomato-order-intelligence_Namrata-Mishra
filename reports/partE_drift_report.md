# Part E - Data Drift Monitoring

## Method

The reference dataset is data/train.csv. The original comparison uses
data/test.csv. A separate shifted dataset is created from
data/cancel_test.csv and saved as data/cancel_test_shifted.csv.

Numeric drift is evaluated using the two-sample Kolmogorov-Smirnov test
and Population Stability Index (PSI). PSI uses up to 10 reference
quantile bins, removes duplicate quantile edges, and applies 1e-4
smoothing to avoid zero proportions. promo_used is treated as one bin,
as specified in the assignment.

Weather drift is evaluated using categorical PSI for clear, rain,
heavy_rain, and missing.

## PSI interpretation

- PSI below 0.10: No drift.
- PSI from 0.10 to 0.20: Monitor.
- PSI above 0.20: Significant drift.

## Deliberate shift

The shifted dataset adds 4 km to distance_km and sets exactly 25% of
weather values to heavy_rain using random seed 42. The original files
are preserved.

See drift_numeric_original_test.csv, drift_weather_original_test.csv,
drift_numeric_shifted_test.csv, and drift_weather_shifted_test.csv
for the measured results.

## Retraining rule

Investigate features with PSI above 0.10 and monitor whether the shift
persists. Consider retraining only when significant drift is sustained
and confirmed to affect model performance on newly labelled data;
validate the replacement model before deployment.
