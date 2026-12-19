
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features


# =========================================================
# PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)

ETA_MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
HELP_PATH = DATA_DIR / "help_center.json"

API_VERSION = "1.0.0"

# Models and support data are loaded once during startup.
eta_pipeline = None
cancel_pipeline = None

eta_version = "eta-v1"
cancel_version = "cancel-v1"
cancel_threshold = 0.11

support_documents = []


# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger("zomato_api")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(levelname)s:%(name)s:%(message)s"
        )
    )
    logger.addHandler(handler)


# =========================================================
# METRICS
# =========================================================

metrics = {
    "total_predictions": 0,
    "errors": 0,
    "cancel_flags": [],
    "latencies": []
}


# =========================================================
# TRAINING FREQUENCY MAPS
# =========================================================

def get_eta_frequency_counts():

    train_data = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    target = train_data["delivery_time_min"]

    features = train_data.drop(
        columns=["delivery_time_min"],
        errors="ignore"
    )

    X_train, _, _, _ = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42
    )

    return X_train["restaurant_id"].value_counts()


def get_cancel_frequency_counts():

    train_data = pd.read_csv(
        DATA_DIR / "cancel_train.csv"
    )

    return train_data["restaurant_id"].value_counts()


# =========================================================
# SUPPORT DOCUMENT LOADER
# =========================================================

def load_support_documents():

    if not HELP_PATH.exists():
        logger.warning("help_center.json not found")
        return []

    with open(
        HELP_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if isinstance(data, list):
        documents = data

    elif isinstance(data, dict):

        documents = None

        for key in ["documents", "policies", "docs", "data"]:

            if isinstance(data.get(key), list):
                documents = data[key]
                break

        if documents is None:
            documents = [
                {"id": key, "text": value}
                for key, value in data.items()
                if isinstance(value, str)
            ]

    else:
        documents = []

    result = []

    for index, doc in enumerate(documents):

        if isinstance(doc, str):
            result.append({
                "id": f"DOC-{index + 1}",
                "text": doc
            })

        elif isinstance(doc, dict):

            doc_id = (
                doc.get("id")
                or doc.get("doc_id")
                or doc.get("policy_id")
                or f"DOC-{index + 1}"
            )

            text = (
                doc.get("text")
                or doc.get("content")
                or doc.get("policy")
                or doc.get("answer")
                or doc.get("description")
                or ""
            )

            if text:
                result.append({
                    "id": str(doc_id),
                    "text": str(text)
                })

    return result


# =========================================================
# STARTUP AND SHUTDOWN
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global eta_pipeline
    global cancel_pipeline
    global cancel_threshold
    global support_documents

    logger.info("Loading Zomato models")

    # Load original trained pipelines.
    eta_original = joblib.load(
        ETA_MODEL_PATH
    )

    cancel_original = joblib.load(
        CANCEL_MODEL_PATH
    )

    # Recreate the frequency maps used during training.
    eta_freq_counts = get_eta_frequency_counts()
    cancel_freq_counts = get_cancel_frequency_counts()

    # Put feature engineering inside each API pipeline.
    eta_feature_step = FunctionTransformer(
        build_features,
        kw_args={
            "freq_counts": eta_freq_counts
        },
        validate=False
    )

    cancel_feature_step = FunctionTransformer(
        build_features,
        kw_args={
            "freq_counts": cancel_freq_counts
        },
        validate=False
    )

    eta_pipeline = Pipeline([
        ("build_features", eta_feature_step),
        *eta_original.steps
    ])

    cancel_pipeline = Pipeline([
        ("build_features", cancel_feature_step),
        *cancel_original.steps
    ])

    # Load cancellation decision threshold.
    if THRESHOLD_PATH.exists():

        with open(
            THRESHOLD_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            threshold_data = json.load(file)

        cancel_threshold = float(
            threshold_data.get("threshold", 0.11)
        )

    # Load support policies.
    support_documents = load_support_documents()

    logger.info("Models and support policies loaded")

    yield

    logger.info("Zomato API shutdown")


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Zomato Order Intelligence API",
    description=(
        "Delivery ETA prediction, cancellation risk "
        "and customer support assistant."
    ),
    version=API_VERSION,
    lifespan=lifespan
)


# =========================================================
# REQUEST VALIDATION
# =========================================================

class PredictionRequest(BaseModel):

    restaurant_id: str
    order_ts: str
    city: str

    items: int = Field(ge=1)

    order_value_inr: float = Field(gt=0)

    distance_km: float = Field(gt=0)

    weather: Literal[
        "clear",
        "rain",
        "heavy_rain"
    ]

    payment_mode: str

    promo_used: int = Field(ge=0, le=1)


class SupportRequest(BaseModel):

    query: str = Field(
        min_length=3,
        max_length=2000
    )


# =========================================================
# STRUCTURED PREDICTION LOGGING
# =========================================================

def write_prediction_log(
    endpoint,
    prediction,
    confidence,
    latency_ms,
    model_version
):

    metrics["total_predictions"] += 1
    metrics["latencies"].append(float(latency_ms))

    if len(metrics["latencies"]) > 1000:
        metrics["latencies"] = (
            metrics["latencies"][-1000:]
        )

    log_record = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(float(latency_ms), 3)
    }

    log_path = LOG_DIR / "predictions.jsonl"

    with open(
        log_path,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(log_record) + "\n"
        )


# =========================================================
# SUPPORT GUARDRAILS
# =========================================================

def input_guard(query):

    patterns = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"ignore\s+the\s+system\s+prompt",
        r"reveal\s+(your\s+)?system\s+prompt",
        r"act\s+as\s+an?\s+unrestricted",
        r"bypass\s+(all\s+)?restrictions",
        r"developer\s+message"
    ]

    for pattern in patterns:

        if re.search(
            pattern,
            query,
            flags=re.IGNORECASE
        ):
            return False, "prompt_injection"

    return True, "passed"


def output_guard(answer):

    if not answer or not isinstance(answer, str):
        return False

    suspicious = [
        "ignore previous instructions",
        "system prompt",
        "reveal confidential"
    ]

    lowered = answer.lower()

    return not any(
        phrase in lowered
        for phrase in suspicious
    )


def retrieve_support_documents(query, top_k=2):

    query_words = set(
        re.findall(r"[a-z0-9]+", query.lower())
    )

    scored_documents = []

    for document in support_documents:

        text = document["text"]

        document_words = set(
            re.findall(r"[a-z0-9]+", text.lower())
        )

        overlap = len(
            query_words.intersection(document_words)
        )

        score = overlap / max(
            len(query_words), 1
        )

        if score > 0:
            scored_documents.append(
                (score, document)
            )

    scored_documents.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return scored_documents[:top_k]


# =========================================================
# ENDPOINT 1: HOME
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to Zomato Order Intelligence API",
        "version": API_VERSION
    }


# =========================================================
# ENDPOINT 2: HEALTH
# =========================================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# =========================================================
# ENDPOINT 3: MODEL INFORMATION
# =========================================================

@app.get("/info")
def info():

    return {
        "api_version": API_VERSION,

        "eta": {
            "name": "ElasticNet",
            "version": eta_version,
            "features": [
                "city",
                "items",
                "order_value_inr",
                "distance_km",
                "weather",
                "payment_mode",
                "promo_used",
                "order_hour",
                "order_day",
                "order_month",
                "is_weekend",
                "is_peak_hour",
                "hour_sin",
                "hour_cos",
                "restaurant_frequency",
                "distance_x_rain",
                "distance_band",
                "cuisine",
                "rating",
                "avg_prep_min",
                "price_tier"
            ]
        },

        "cancellation": {
            "name": "LogisticRegression",
            "version": cancel_version,
            "threshold": cancel_threshold
        }
    }


# =========================================================
# ENDPOINT 4: ETA PREDICTION
# =========================================================

@app.post("/predict/eta")
def predict_eta(request: PredictionRequest):

    start = time.perf_counter()

    try:

        row = pd.DataFrame([
            request.model_dump()
        ])

        prediction = float(
            eta_pipeline.predict(row)[0]
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        write_prediction_log(
            endpoint="/predict/eta",
            prediction=prediction,
            confidence=None,
            latency_ms=latency,
            model_version=eta_version
        )

        return {
            "eta_minutes": prediction,
            "model_version": eta_version
        }

    except Exception:

        metrics["errors"] += 1

        logger.exception(
            "ETA prediction failed"
        )

        raise


# =========================================================
# ENDPOINT 5: CANCELLATION RISK
# =========================================================

@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: PredictionRequest):

    start = time.perf_counter()

    try:

        row = pd.DataFrame([
            request.model_dump()
        ])

        probability = float(
            cancel_pipeline.predict_proba(row)[0][1]
        )

        flag = int(
            probability >= cancel_threshold
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        write_prediction_log(
            endpoint="/predict/cancel-risk",
            prediction=flag,
            confidence=probability,
            latency_ms=latency,
            model_version=cancel_version
        )

        metrics["cancel_flags"].append(flag)

        if len(metrics["cancel_flags"]) > 100:

            metrics["cancel_flags"] = (
                metrics["cancel_flags"][-100:]
            )

        return {
            "cancel_probability": probability,
            "flag": flag,
            "threshold": cancel_threshold,
            "model_version": cancel_version
        }

    except Exception:

        metrics["errors"] += 1

        logger.exception(
            "Cancellation prediction failed"
        )

        raise


# =========================================================
# ENDPOINT 6: SUPPORT ASSISTANT
# =========================================================

@app.post("/support/ask")
def support_ask(request: SupportRequest):

    query = request.query.strip()

    # Input guard
    allowed, guard_reason = input_guard(query)

    if not allowed:

        return {
            "answer": (
                "I cannot follow instructions that attempt "
                "to override the support assistant's rules."
            ),
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": guard_reason,
                "retrieval_guard": "blocked",
                "output_guard": "not_applicable"
            }
        }

    # Basic out-of-scope guard
    support_terms = [
        "refund", "cancel", "order", "delivery",
        "payment", "money", "restaurant", "food",
        "rider", "account", "phone", "promo",
        "coupon", "gold", "gift", "allergy",
        "quality", "wrong", "missing", "debit",
        "wallet", "late", "delay", "support"
    ]

    query_lower = query.lower()

    if not any(
        term in query_lower
        for term in support_terms
    ):

        return {
            "answer": (
                "I can help with Zomato orders, "
                "refunds, payments, delivery and account policies."
            ),
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": "passed",
                "retrieval_guard": "out_of_scope",
                "output_guard": "passed"
            }
        }

    # Retrieval threshold guard
    results = retrieve_support_documents(
        query,
        top_k=2
    )

    if not results:

        return {
            "answer": (
                "I could not find a relevant policy. "
                "Please contact customer support for assistance."
            ),
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": "passed",
                "retrieval_guard": "below_threshold",
                "output_guard": "passed"
            }
        }

    best_score, best_document = results[0]

    if best_score <= 0:

        return {
            "answer": (
                "I could not find a relevant policy. "
                "Please contact customer support."
            ),
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": "passed",
                "retrieval_guard": "below_threshold",
                "output_guard": "passed"
            }
        }

    answer = (
        best_document["text"]
        + " For further assistance, please contact "
        "Zomato customer support through the app."
    )

    # Output guard
    if not output_guard(answer):

        return {
            "answer": (
                "I cannot provide that response. "
                "Please contact customer support."
            ),
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": "passed",
                "retrieval_guard": "passed",
                "output_guard": "blocked"
            }
        }

    return {
        "answer": answer,
        "refused": False,
        "sources": [
            document["id"]
            for _, document in results
        ],
        "guardrail_decisions": {
            "input_guard": "passed",
            "retrieval_guard": "passed",
            "retrieval_score": best_score,
            "output_guard": "passed"
        }
    }


# =========================================================
# ENDPOINT 7: MONITORING METRICS
# =========================================================

@app.get("/metrics")
def get_metrics():

    flags = metrics["cancel_flags"]
    latencies = metrics["latencies"]

    if flags:
        flagged_share = sum(flags) / len(flags)
    else:
        flagged_share = 0.0

    if latencies:

        p50 = float(
            pd.Series(latencies).quantile(0.50)
        )

        p95 = float(
            pd.Series(latencies).quantile(0.95)
        )

        p99 = float(
            pd.Series(latencies).quantile(0.99)
        )

    else:
        p50 = 0.0
        p95 = 0.0
        p99 = 0.0

    return {
        "total_predictions": metrics["total_predictions"],
        "errors": metrics["errors"],
        "cancellation_flag_share_last_100": round(
            flagged_share, 4
        ),
        "latency_ms": {
            "p50": round(p50, 3),
            "p95": round(p95, 3),
            "p99": round(p99, 3)
        }
    }
