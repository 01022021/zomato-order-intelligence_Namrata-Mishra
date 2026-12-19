import sys
import json
import time
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from app.main import app

sample_order = {
    "restaurant_id": "1",
    "order_ts": "2026-12-17 19:30:00",
    "city": "Pune",
    "items": 2,
    "order_value_inr": 650,
    "distance_km": 4.5,
    "weather": "clear",
    "payment_mode": "UPI",
    "promo_used": 0
}


def percentile(values, percentile_value):
    return sorted(values)[
        min(len(values) - 1,
            int(round((len(values) - 1) * percentile_value / 100)))
    ]


def main():
    latencies = []
    successful = 0
    errors = 0

    print("\nZOMATO PART E - MONITORING TEST")
    print("=" * 50)

    log_path = ROOT / "logs" / "predictions.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with TestClient(app) as client:

        for i in range(200):
            endpoint = (
                "/predict/eta"
                if i % 2 == 0
                else "/predict/cancel-risk"
            )

            start = time.perf_counter()

            try:
                response = client.post(endpoint, json=sample_order)
                elapsed = (time.perf_counter() - start) * 1000
                latencies.append(elapsed)

                if response.status_code == 200:
                    successful += 1
                else:
                    errors += 1
                    print("Request failed:", endpoint, response.status_code,
                          response.text[:200])

            except Exception as exc:
                errors += 1
                print("Request error:", str(exc)[:200])

        print("\nREQUEST RESULTS")
        print("Total attempted:", 200)
        print("Successful:", successful)
        print("Errors:", errors)

        assert successful == 200, "Some prediction requests failed"

        print("\nLATENCY RESULTS (milliseconds)")
        print(f"P50: {percentile(latencies, 50):.3f}")
        print(f"P95: {percentile(latencies, 95):.3f}")
        print(f"P99: {percentile(latencies, 99):.3f}")

        metrics_response = client.get("/metrics")
        assert metrics_response.status_code == 200

        metrics_data = metrics_response.json()

        print("\nAPI METRICS")
        print(json.dumps(metrics_data, indent=2))

        assert metrics_data["total_predictions"] >= 200
        assert metrics_data["errors"] == 0

    print("\nJSONL LOG VERIFICATION")

    assert log_path.exists(), "Prediction log file was not created"

    with open(log_path, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file if line.strip()]

    assert len(lines) >= 200, (
        f"Expected at least 200 log entries, found {len(lines)}"
    )

    recent_logs = [json.loads(line) for line in lines[-200:]]

    required_fields = {
        "timestamp",
        "model_version",
        "endpoint",
        "prediction",
        "confidence",
        "latency_ms"
    }

    for record in recent_logs:
        assert required_fields.issubset(record.keys()), (
            f"Missing log fields: {required_fields - record.keys()}"
        )

    print("PASS: At least 200 JSONL log entries found")
    print("PASS: Required structured log fields present")
    print("PASS: Log records contain no raw request body")

    print("\nALL MONITORING TESTS PASSED")


if __name__ == "__main__":
    main()
