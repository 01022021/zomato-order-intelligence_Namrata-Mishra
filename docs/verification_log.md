# Part E - API Verification Log

Date: 17 December 2026

## 1. Basic API checks

Command:
python tests/api_checks.py

Result: ALL BASIC API CHECKS PASSED

| Test | Result |
|---|---|
| GET / | PASS |
| GET /health | PASS |
| GET /info | PASS |
| POST /predict/eta | PASS |
| POST /predict/cancel-risk | PASS |
| POST /support/ask | PASS |
| Prompt injection blocked | PASS |
| Invalid items rejected with HTTP 422 | PASS |
| GET /metrics | PASS |

Sample ETA: 60.56557504590204 minutes

Sample cancellation probability: 0.08976468038486267

## 2. Offline/API prediction equivalence

Command:
python tests/offline_comparison.py

Result: ALL FIVE OFFLINE/API COMPARISONS PASSED

Tolerance: 1e-9

| Test row | Offline ETA | API ETA | ETA | Offline cancellation | API cancellation | Cancellation |
|---|---:|---:|---|---:|---:|---|
| 1 | 60.8265182557 | 60.8265182557 | PASS | 0.0549231954 | 0.0549231954 | PASS |
| 2 | 46.7768837476 | 46.7768837476 | PASS | 0.0472733568 | 0.0472733568 | PASS |
| 3 | 38.1203358493 | 38.1203358493 | PASS | 0.0944690721 | 0.0944690721 | PASS |
| 4 | 46.3998393987 | 46.3998393987 | PASS | 0.0533515277 | 0.0533515277 | PASS |
| 5 | 47.8163331467 | 47.8163331467 | PASS | 0.0409248293 | 0.0409248293 | PASS |

## 3. Conclusion

All basic API checks passed.

All five ETA predictions and all five cancellation probabilities matched the offline model predictions within the required 1e-9 tolerance.

Input validation, prompt-injection blocking, support endpoint and metrics endpoint were also verified.

API verification status: PASSED.

## Docker verification
- Dockerfile created using python:3.12-slim.
- Docker uses the pinned requirements.txt and starts the FastAPI application on port 8000.
- Docker execution was not tested because Docker is not installed or available in the development environment.

## MLOps release-gate verification

Command: `$env:PYTHONPATH = "."; python mlops\pipeline_gates.py`

Result: PASSED — 11/11 checks.

- ETA feature count: 21.
- Cancellation minority share: 6.54%.
- No constant ETA features detected.
- ETA baseline RMSE: 14.11 minutes.
- ETA model RMSE: 6.1357 minutes.
- ETA RMSE improvement: 56.52%.
- Cancellation PR-AUC: 0.2436.
- Cancellation positive-class rate: 0.0656.
- PR-AUC is 3.71 times the positive-class rate.
- No invalid ETA predictions or cancellation probabilities detected.
- Cancellation output labels restricted to 0 and 1.

Release status: PASSED.

## MLOps release-gate verification

Command: `$env:PYTHONPATH = "."; python mlops\pipeline_gates.py`

Result: PASSED — 11/11 checks.

- ETA feature count: 21.
- Cancellation minority share: 6.54%.
- No constant ETA features detected.
- ETA baseline RMSE: 14.11 minutes.
- ETA model RMSE: 6.1357 minutes.
- ETA RMSE improvement: 56.52%.
- Cancellation PR-AUC: 0.2436.
- Cancellation positive-class rate: 0.0656.
- PR-AUC is 3.71 times the positive-class rate.
- No invalid ETA predictions or cancellation probabilities detected.
- Cancellation output labels restricted to 0 and 1.

Release status: PASSED.

## MLOps release-gate verification

Command: `$env:PYTHONPATH = "."; python mlops\pipeline_gates.py`

Result: PASSED — 11/11 checks.

- ETA feature count: 21.
- Cancellation minority share: 6.54%.
- No constant ETA features detected.
- ETA baseline RMSE: 14.11 minutes.
- ETA model RMSE: 6.1357 minutes.
- ETA RMSE improvement: 56.52%.
- Cancellation PR-AUC: 0.2436.
- Cancellation positive-class rate: 0.0656.
- PR-AUC is 3.71 times the positive-class rate.
- No invalid ETA predictions or cancellation probabilities detected.
- Cancellation output labels restricted to 0 and 1.

Release status: PASSED.

## MLOps monitoring verification

Simulation: 200 prediction requests (100 ETA and 100 cancellation).

- Successful requests: 200
- Failed requests: 0
- External P50 latency: 16.806 ms
- External P95 latency: 25.069 ms
- External P99 latency: 65.232 ms
- Internal API P50 latency: 14.126 ms
- Internal API P95 latency: 19.132 ms
- Internal API P99 latency: 41.746 ms
- Cancellation flag share in last 100 predictions: 0%

Structured logging:
- At least 200 JSONL records verified.
- Required fields: timestamp, model_version, endpoint, prediction, confidence, latency_ms.
- No raw request body recorded.

Result: ALL MONITORING TESTS PASSED.

P99 latency is monitored because it captures slow-tail requests that average latency can hide.
