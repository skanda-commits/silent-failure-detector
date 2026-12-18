import os
import json
import csv
from collections import deque
from datetime import datetime, timezone

import numpy as np


class TimeSeriesMonitor:
    """
    Version 2: Time-series monitoring with alert lifecycle management.

    Tracks:
    - Prediction confidence
    - Predictive entropy
    - Watchdog failure risk
    - Prediction correctness
    - Rolling failure rate
    - Confidence trends
    - Baseline distribution drift
    - Alert activation, severity changes, and resolution
    """

    def __init__(
        self,
        window_size=100,
        warning_failure_rate=0.20,
        critical_failure_rate=0.40,
        warning_confidence=0.50,
        critical_confidence=0.30,
        warning_risk=0.40,
        critical_risk=0.70
    ):

        self.window_size = window_size

        self.warning_failure_rate = warning_failure_rate
        self.critical_failure_rate = critical_failure_rate

        self.warning_confidence = warning_confidence
        self.critical_confidence = critical_confidence

        self.warning_risk = warning_risk
        self.critical_risk = critical_risk

        self.history = []

        self.confidence_window = deque(maxlen=window_size)
        self.entropy_window = deque(maxlen=window_size)
        self.risk_window = deque(maxlen=window_size)

        # Keep correctness aligned with every prediction.
        # None means that the true label is not yet available.
        self.correctness_window = deque(maxlen=window_size)

        self.alert_history = []

        # Stores currently active alerts by alert type.
        self.active_alerts = {}

        self.baseline_confidence = None
        self.baseline_entropy = None

        self.prediction_count = 0

    # --------------------------------------------------
    # Utility
    # --------------------------------------------------

    @staticmethod
    def _timestamp():
        return datetime.now(timezone.utc).isoformat()

    # --------------------------------------------------
    # Register baseline
    # --------------------------------------------------

    def set_baseline(self, confidence_values, entropy_values):

        confidence_values = np.asarray(
            confidence_values, dtype=float
        )

        entropy_values = np.asarray(
            entropy_values, dtype=float
        )

        if len(confidence_values) == 0 or len(entropy_values) == 0:
            raise ValueError("Baseline values cannot be empty.")

        if not np.all(np.isfinite(confidence_values)):
            raise ValueError("Baseline confidence contains invalid values.")

        if not np.all(np.isfinite(entropy_values)):
            raise ValueError("Baseline entropy contains invalid values.")

        if np.any((confidence_values < 0) | (confidence_values > 1)):
            raise ValueError("Baseline confidence must be between 0 and 1.")

        if np.any(entropy_values < 0):
            raise ValueError("Baseline entropy cannot be negative.")

        self.baseline_confidence = float(
            np.mean(confidence_values)
        )

        self.baseline_entropy = float(
            np.mean(entropy_values)
        )

    # --------------------------------------------------
    # Register a prediction
    # --------------------------------------------------

    def record_prediction(
        self,
        confidence,
        entropy,
        failure_risk,
        prediction=None,
        true_label=None
    ):

        confidence = float(confidence)
        entropy = float(entropy)
        failure_risk = float(failure_risk)

        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

        if not np.isfinite(failure_risk) or not 0 <= failure_risk <= 1:
            raise ValueError("Failure risk must be between 0 and 1.")

        if not np.isfinite(entropy) or entropy < 0:
            raise ValueError("Entropy must be a finite non-negative value.")

        if true_label is not None and prediction is None:
            raise ValueError(
                "Prediction is required when true_label is provided."
            )

        correct = None

        if true_label is not None:
            correct = int(prediction == true_label)

        self.prediction_count += 1

        record = {
            "prediction_id": self.prediction_count,
            "timestamp": self._timestamp(),
            "confidence": confidence,
            "entropy": entropy,
            "failure_risk": failure_risk,
            "prediction": prediction,
            "true_label": true_label,
            "correct": correct
        }

        self.history.append(record)

        self.confidence_window.append(confidence)
        self.entropy_window.append(entropy)
        self.risk_window.append(failure_risk)
        self.correctness_window.append(correct)

        alerts = self.evaluate_alerts()

        return {
            "record": record,
            "alerts": alerts,
            "statistics": self.get_statistics(),
            "active_alerts": self.get_active_alerts()
        }

    # --------------------------------------------------
    # Rolling statistics
    # --------------------------------------------------

    def get_statistics(self):

        confidence = np.asarray(
            self.confidence_window,
            dtype=float
        )

        entropy = np.asarray(
            self.entropy_window,
            dtype=float
        )

        risk = np.asarray(
            self.risk_window,
            dtype=float
        )

        # Exclude predictions whose true labels are not available.
        known_correctness = [
            value
            for value in self.correctness_window
            if value is not None
        ]

        correctness = np.asarray(
            known_correctness,
            dtype=float
        )

        return {
            "total_predictions": self.prediction_count,

            "window_predictions": len(confidence),

            "labeled_predictions": len(correctness),

            "average_confidence": (
                float(np.mean(confidence))
                if len(confidence) else None
            ),

            "average_entropy": (
                float(np.mean(entropy))
                if len(entropy) else None
            ),

            "average_failure_risk": (
                float(np.mean(risk))
                if len(risk) else None
            ),

            "observed_accuracy": (
                float(np.mean(correctness))
                if len(correctness) else None
            ),

            "observed_failure_rate": (
                float(1 - np.mean(correctness))
                if len(correctness) else None
            )
        }

    # --------------------------------------------------
    # Alert event management
    # --------------------------------------------------

    def _update_alert(self, alert_type, new_level, message):

        events = []
        current = self.active_alerts.get(alert_type)

        # Condition has cleared: resolve an active alert.
        if new_level is None:

            if current is not None:

                event = {
                    "event": "RESOLVED",
                    "type": alert_type,
                    "level": current["level"],
                    "message": f"{alert_type} condition has returned to normal.",
                    "prediction_id": self.prediction_count,
                    "timestamp": self._timestamp(),
                    "started_at": current["started_at"]
                }

                self.alert_history.append(event)
                events.append(event)

                del self.active_alerts[alert_type]

            return events

        # New alert: activate it.
        if current is None:

            active_alert = {
                "type": alert_type,
                "level": new_level,
                "message": message,
                "started_at": self._timestamp(),
                "last_updated": self._timestamp()
            }

            self.active_alerts[alert_type] = active_alert

            event = {
                "event": "ACTIVATED",
                "type": alert_type,
                "level": new_level,
                "message": message,
                "prediction_id": self.prediction_count,
                "timestamp": self._timestamp()
            }

            self.alert_history.append(event)
            events.append(event)

            return events

        # Existing alert: only report a change in severity.
        if current["level"] != new_level:

            previous_level = current["level"]

            current["level"] = new_level
            current["message"] = message
            current["last_updated"] = self._timestamp()

            event = {
                "event": "SEVERITY_CHANGED",
                "type": alert_type,
                "previous_level": previous_level,
                "level": new_level,
                "message": message,
                "prediction_id": self.prediction_count,
                "timestamp": self._timestamp()
            }

            self.alert_history.append(event)
            events.append(event)

        return events

    # --------------------------------------------------
    # Evaluate alert conditions
    # --------------------------------------------------

    def evaluate_alerts(self):

        stats = self.get_statistics()
        events = []

        # Wait for a minimum number of predictions.
        if stats["window_predictions"] < 10:
            return events

        avg_confidence = stats["average_confidence"]
        avg_risk = stats["average_failure_risk"]
        failure_rate = stats["observed_failure_rate"]

        conditions = {}

        # Confidence monitoring.
        if avg_confidence <= self.critical_confidence:
            conditions["LOW_CONFIDENCE"] = (
                "CRITICAL",
                "Average prediction confidence is critically low."
            )

        elif avg_confidence <= self.warning_confidence:
            conditions["LOW_CONFIDENCE"] = (
                "WARNING",
                "Average prediction confidence is declining."
            )

        # Watchdog failure-risk monitoring.
        if avg_risk >= self.critical_risk:
            conditions["HIGH_FAILURE_RISK"] = (
                "CRITICAL",
                "Watchdog indicates critically high failure risk."
            )

        elif avg_risk >= self.warning_risk:
            conditions["HIGH_FAILURE_RISK"] = (
                "WARNING",
                "Watchdog indicates elevated failure risk."
            )

        # Actual observed failure rate.
        if (
            failure_rate is not None
            and stats["labeled_predictions"] >= 10
        ):

            if failure_rate >= self.critical_failure_rate:
                conditions["HIGH_OBSERVED_FAILURE_RATE"] = (
                    "CRITICAL",
                    "Observed prediction failure rate is critical."
                )

            elif failure_rate >= self.warning_failure_rate:
                conditions["HIGH_OBSERVED_FAILURE_RATE"] = (
                    "WARNING",
                    "Observed prediction failure rate is elevated."
                )

        # Drift monitoring.
        drift = self.detect_drift()

        if (
            drift.get("available")
            and drift.get("drift_detected")
        ):
            conditions["DISTRIBUTION_DRIFT"] = (
                "WARNING",
                "Prediction statistics have shifted from the baseline."
            )

        # Update all known alert types.
        all_types = set(self.active_alerts.keys())
        all_types.update(conditions.keys())

        for alert_type in sorted(all_types):

            condition = conditions.get(alert_type)

            if condition is None:
                new_level = None
                message = ""
            else:
                new_level, message = condition

            new_events = self._update_alert(
                alert_type,
                new_level,
                message
            )

            events.extend(new_events)

        return events

    # --------------------------------------------------
    # Get currently active alerts
    # --------------------------------------------------

    def get_active_alerts(self):

        return [
            dict(alert)
            for alert in self.active_alerts.values()
        ]

    # --------------------------------------------------
    # Baseline drift detection
    # --------------------------------------------------

    def detect_drift(self):

        if (
            self.baseline_confidence is None
            or self.baseline_entropy is None
        ):
            return {
                "available": False,
                "message": "Baseline has not been configured."
            }

        stats = self.get_statistics()

        if stats["window_predictions"] < 10:
            return {
                "available": False,
                "message": "Not enough predictions for drift detection."
            }

        confidence_change = (
            stats["average_confidence"]
            - self.baseline_confidence
        )

        entropy_change = (
            stats["average_entropy"]
            - self.baseline_entropy
        )

        drift_detected = (
            confidence_change < -0.15
            or entropy_change > 0.25
        )

        return {
            "available": True,
            "drift_detected": bool(drift_detected),
            "baseline_confidence": self.baseline_confidence,
            "current_confidence": stats["average_confidence"],
            "confidence_change": float(confidence_change),
            "baseline_entropy": self.baseline_entropy,
            "current_entropy": stats["average_entropy"],
            "entropy_change": float(entropy_change)
        }

    # --------------------------------------------------
    # Save history
    # --------------------------------------------------

    def save_history(self, output_directory):

        os.makedirs(output_directory, exist_ok=True)

        history_path = os.path.join(
            output_directory,
            "prediction_history.json"
        )

        alerts_path = os.path.join(
            output_directory,
            "alert_history.json"
        )

        active_path = os.path.join(
            output_directory,
            "active_alerts.json"
        )

        with open(history_path, "w", encoding="utf-8") as file:
            json.dump(self.history, file, indent=4)

        with open(alerts_path, "w", encoding="utf-8") as file:
            json.dump(self.alert_history, file, indent=4)

        with open(active_path, "w", encoding="utf-8") as file:
            json.dump(self.get_active_alerts(), file, indent=4)

        print("Prediction history saved:", history_path)
        print("Alert event history saved:", alerts_path)
        print("Active alerts saved:", active_path)

    # --------------------------------------------------
    # Export CSV
    # --------------------------------------------------

    def export_csv(self, output_directory):

        os.makedirs(output_directory, exist_ok=True)

        path = os.path.join(
            output_directory,
            "prediction_history.csv"
        )

        if not self.history:
            print("No prediction history to export.")
            return

        with open(path, "w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.history[0].keys()
            )

            writer.writeheader()
            writer.writerows(self.history)

        print("Prediction CSV exported:", path)


# --------------------------------------------------
# Standalone testing
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("TIME-SERIES MONITOR TEST - VERSION 2")
    print("=" * 65)

    monitor = TimeSeriesMonitor(
        window_size=50
    )

    # Establish normal operating conditions.
    monitor.set_baseline(
        confidence_values=np.full(50, 0.85),
        entropy_values=np.full(50, 0.30)
    )

    rng = np.random.default_rng(42)

    # Three stages:
    # 1. Normal operation: predictions 1-60.
    # 2. Degraded operation: predictions 61-100.
    # 3. Recovery: predictions 101-150.

    for i in range(150):

        if i < 60:

            confidence = rng.uniform(0.70, 0.95)
            entropy = rng.uniform(0.15, 0.55)
            risk = rng.uniform(0.05, 0.35)

        elif i < 100:

            confidence = rng.uniform(0.20, 0.45)
            entropy = rng.uniform(0.90, 1.80)
            risk = rng.uniform(0.65, 0.95)

        else:

            confidence = rng.uniform(0.75, 0.95)
            entropy = rng.uniform(0.15, 0.45)
            risk = rng.uniform(0.05, 0.30)

        prediction = int(rng.integers(0, 10))

        true_label = (
            prediction
            if rng.random() < confidence
            else int((prediction + 1) % 10)
        )

        result = monitor.record_prediction(
            confidence=confidence,
            entropy=entropy,
            failure_risk=risk,
            prediction=prediction,
            true_label=true_label
        )

        # Print only alert lifecycle events.
        for event in result["alerts"]:

            print(
                f"Prediction {i + 1}: "
                f"{event['event']} | "
                f"{event['type']} | "
                f"{event['level']}"
            )

    print("\nFinal statistics:")

    print(
        json.dumps(
            monitor.get_statistics(),
            indent=4
        )
    )

    print("\nDrift detection:")

    print(
        json.dumps(
            monitor.detect_drift(),
            indent=4
        )
    )

    print("\nCurrently active alerts:")

    print(
        json.dumps(
            monitor.get_active_alerts(),
            indent=4
        )
    )

    print("\nAlert event summary:")

    event_counts = {}

    for event in monitor.alert_history:

        event_type = event["event"]

        event_counts[event_type] = (
            event_counts.get(event_type, 0) + 1
        )

    print(
        json.dumps(
            event_counts,
            indent=4
        )
    )

    output_dir = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "artifacts",
        "phase5"
    )

    monitor.save_history(output_dir)
    monitor.export_csv(output_dir)

    print("\nTime-series monitor Version 2 test completed.")