import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class PredictionMonitor:
    """Track prediction counts, errors, flags and latency."""

    def __init__(self, log_path="logs/predictions.jsonl"):
        self.total_predictions = 0
        self.errors = 0
        self.cancel_flags = []
        self.latencies = []
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record_prediction(
        self,
        endpoint,
        prediction,
        confidence,
        latency_ms,
        model_version,
        cancel_flag=None
    ):
        self.total_predictions += 1
        self.latencies.append(float(latency_ms))

        if len(self.latencies) > 1000:
            self.latencies = self.latencies[-1000:]

        if cancel_flag is not None:
            self.cancel_flags.append(int(cancel_flag))
            self.cancel_flags = self.cancel_flags[-100:]

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": float(latency_ms)
        }

        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, default=str) + "\n")

    def record_error(self):
        self.errors += 1

    def get_metrics(self):
        if self.latencies:
            p50, p95, p99 = np.percentile(
                self.latencies, [50, 95, 99]
            )
        else:
            p50 = p95 = p99 = 0.0

        flag_share = (
            sum(self.cancel_flags) / len(self.cancel_flags)
            if self.cancel_flags else 0.0
        )

        return {
            "total_predictions": self.total_predictions,
            "errors": self.errors,
            "cancellation_flag_share_last_100": float(flag_share),
            "latency_p50_ms": float(p50),
            "latency_p95_ms": float(p95),
            "latency_p99_ms": float(p99)
        }


monitor = PredictionMonitor()
