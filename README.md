# Zomato Order Intelligence Platform
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![API](https://img.shields.io/badge/API-FastAPI-green)
![Status](https://img.shields.io/badge/Project-Completed-success)

An end-to-end machine learning project for delivery-time prediction, cancellation-risk prediction, customer intelligence, and customer support assistance.

## Project Components

- **Part A:** Data cleaning and exploratory data analysis.
- **Part B:** ETA prediction using ElasticNet, cancellation-risk prediction using Logistic Regression, and MLP neural-network challenger.
- **Part C:** KMeans customer segmentation, anomaly detection, and item-based recommendations.
- **Part D:** Support ticket classification, document retrieval, and safety guardrails.
- **Part E:** FastAPI application, monitoring, drift analysis, fairness checks, privacy audit, and release gates.

## Project Architecture

Raw Data
   |
   v
Data Cleaning and EDA
   |
   v
Feature Engineering
   |
   v
Machine Learning Models
   |
   v
Customer Intelligence and Support Assistant
   |
   v
FastAPI Prediction Services
   |
   v
Monitoring, Drift, Fairness and Privacy Checks

## Technology Stack

Python 3.12, pandas, NumPy, scikit-learn, XGBoost, SHAP, FastAPI, Pydantic, Uvicorn and Joblib.

## Key Achievements

- Improved ETA prediction RMSE by 56.52% over baseline.
- Achieved 3.71x baseline PR-AUC for cancellation-risk prediction.
- Implemented customer segmentation using KMeans.
- Built a retrieval-based customer support assistant.
- Passed 11/11 MLOps release gates.
- Successfully tested 200 monitoring requests.
  
## Model Results

### ETA Prediction
- Selected model: ElasticNet
- Baseline RMSE: 14.1100 minutes
- Model RMSE: 6.1357 minutes
- Improvement: 56.52%

### Cancellation Risk
- Selected model: Logistic Regression
- PR-AUC: 0.2436
- Positive-class rate: 0.0656
- PR-AUC improvement over baseline: 3.71x
- Recall at selected threshold: approximately 0.503

### Customer Intelligence
- KMeans segmentation: 3 clusters
- Anomaly detection evaluated using Z-score, IQR and Isolation Forest.
- Item-based recommendation evaluated against a global-mean baseline.

### Support Assistant
Includes ticket classification, retrieval evaluation and safety guardrails. The current answer-generation component is deterministic and retrieval-based, not a production generative LLM. The cross-encoder comparison is a lexical fallback, not a trained neural cross-encoder.

## Run the API

Install dependencies:

```powershell
pip install -r requirements.txt
```

Start the API:

```powershell
uvicorn app.main:app --reload
```

API documentation: http://127.0.0.1:8000/docs

## API Endpoints

- GET `/health`
- GET `/info`
- POST `/predict/eta`
- POST `/predict/cancel-risk`
- POST `/support/ask`
- GET `/metrics`

## Verification

Run the following from the project root:

```powershell
$env:PYTHONPATH = "."
python mlops/pipeline_gates.py
python tests/api_checks.py
python tests/offline_comparison.py
python tests/partE_monitoring_test.py
```

Latest recorded MLOps release gates: **11/11 passed**.

API verification, five offline/API prediction comparisons, and a 200-request monitoring test also passed.

## Responsible AI

The project includes input validation, prompt-injection checks, structured logging without raw request bodies, latency monitoring, drift analysis, city-level fairness analysis, privacy auditing, and human oversight for cancellation-risk decisions.

Fairness metrics should be interpreted cautiously where city-level positive samples are limited.

## Deployment Limitations

A Dockerfile is included, but Docker deployment has not been verified. The support assistant is retrieval-based rather than a fully generative LLM.

## Conclusion

This project demonstrates an end-to-end machine learning workflow, from data preparation and exploratory analysis to model development, API integration, customer intelligence, monitoring, and responsible AI validation.
It showcases practical applications of Python, machine learning, MLOps, and API development in a food-delivery business scenario.
