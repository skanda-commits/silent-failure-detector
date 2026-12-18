import os
import json
import csv
import random
from collections import deque
from datetime import datetime, timezone


class TimeSeriesMonitor:
    """
    Time-series monitoring system with:
    - Rolling prediction statistics
    - Confidence and entropy monitoring
    - Watchdog failure-risk monitoring
    - Alert deduplication
    - Alert lifecycle management
    - Severity transitions
    - Alert resolution tracking
    - JSON and CSV exports
    """

    def __init__(
        self,
        window_size=100,
        warning_failure_rate=0.20,
        critical_failure_rate=0.40,
        warning_confidence=0.50,
        critical_confidence=0.30,
        warning_risk=0.40,
        critical_risk=0.70,
    ):
        self.window_size = window_size

        self.warning_failure_rate = warning_failure_rate
        self.critical_failure_rate = critical_failure_rate

        self.warning_confidence = warning_confidence
        self.critical_confidence = critical_confidence

        self.warning_risk = warning_risk
        self.critical_risk = critical_risk

        self.history = []
        self.alert_history = []
        self.active_alerts = {}

        self.confidence_window = deque(maxlen=window_size)
        self.entropy_window = deque(maxlen=window_size)
        self.risk_window = deque(maxlen=window_size)
        self.correctness_window = deque(maxlen=window_size)

        self.baseline_confidence = None
        self.baseline_entropy = None

        self.prediction_count = 0

    @staticmethod
    def timestamp():
        return datetime.now(timezone.utc).isoformat()

    def set_baseline(self, confidence_values, entropy_values):
        if not confidence_values or not entropy_values:
            raise ValueError("Baseline values cannot be empty.")

        self.baseline_confidence = sum(confidence_values) / len(
            confidence_values
        )

        self.baseline_entropy = sum(entropy_values) / len(
            entropy_values
        )

    def record_prediction(
        self,
        confidence,
        entropy,
        failure_risk,
        prediction=None,
        true_label=None,
    ):
        values = {
            "confidence": confidence,
            "entropy": entropy,
            "failure_risk": failure_risk,
        }

        for name, value in values.items():
            if not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be numeric.")

        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1.")

        if not 0 <= failure_risk <= 1:
            raise ValueError("Failure risk must be between 0 and 1.")

        if entropy < 0:
            raise ValueError("Entropy cannot be negative.")

        if true_label is not None and prediction is None:
            raise ValueError("Prediction is required when true_label is provided.")

        record = {
            "timestamp": self.timestamp(),
            "prediction_number": self.prediction_count + 1,
            "confidence": float(confidence),
            "entropy": float(entropy),
            "failure_risk": float(failure_risk),
            "prediction": prediction,
            "true_label": true_label,
            "correct": (
                prediction == true_label
                if true_label is not None
                else None
            ),
        }

        self.history.append(record)

        self.confidence_window.append(float(confidence))
        self.entropy_window.append(float(entropy))
        self.risk_window.append(float(failure_risk))

        if record["correct"] is not None:
            self.correctness_window.append(int(record["correct"]))

        self.prediction_count += 1

        alerts = self.evaluate_alerts()

        return {
            "record": record,
            "alerts": alerts,
            "statistics": self.get_statistics(),
        }

    def get_statistics(self):
        def average(values):
            return (
                sum(values) / len(values)
                if values
                else None
            )

        accuracy = average(self.correctness_window)

        return {
            "total_predictions": self.prediction_count,
            "window_predictions": len(self.confidence_window),
            "average_confidence": average(self.confidence_window),
            "average_entropy": average(self.entropy_window),
            "average_failure_risk": average(self.risk_window),
            "observed_accuracy": accuracy,
            "observed_failure_rate": (
                1 - accuracy if accuracy is not None else None
            ),
            "active_alert_count": len(self.active_alerts),
        }

    def _determine_alerts(self):
        statistics = self.get_statistics()
        conditions = {}

        if statistics["window_predictions"] < 10:
            return conditions

        failure_rate = statistics["observed_failure_rate"]
        confidence = statistics["average_confidence"]
        risk = statistics["average_failure_risk"]

        if failure_rate is not None:
            if failure_rate >= self.critical_failure_rate:
                conditions["HIGH_OBSERVED_FAILURE_RATE"] = {
                    "level": "CRITICAL",
                    "message": "Observed prediction failure rate is critical.",
                }
            elif failure_rate >= self.warning_failure_rate:
                conditions["HIGH_OBSERVED_FAILURE_RATE"] = {
                    "level": "WARNING",
                    "message": "Observed prediction failure rate is elevated.",
                }

        if confidence is not None:
            if confidence < self.critical_confidence:
                conditions["LOW_CONFIDENCE"] = {
                    "level": "CRITICAL",
                    "message": "Average prediction confidence is critically low.",
                }
            elif confidence < self.warning_confidence:
                conditions["LOW_CONFIDENCE"] = {
                    "level": "WARNING",
                    "message": "Average prediction confidence is declining.",
                }

        if risk is not None:
            if risk >= self.critical_risk:
                conditions["HIGH_FAILURE_RISK"] = {
                    "level": "CRITICAL",
                    "message": "Watchdog indicates critical failure risk.",
                }
            elif risk >= self.warning_risk:
                conditions["HIGH_FAILURE_RISK"] = {
                    "level": "WARNING",
                    "message": "Watchdog indicates elevated failure risk.",
                }

        return conditions

    def evaluate_alerts(self):
        conditions = self._determine_alerts()
        current_time = self.timestamp()
        emitted_events = []

        # Activate new alerts and update existing alerts.
        for alert_type, condition in conditions.items():
            level = condition["level"]
            message = condition["message"]

            if alert_type not in self.active_alerts:
                alert = {
                    "alert_id": len(self.alert_history) + 1,
                    "type": alert_type,
                    "level": level,
                    "message": message,
                    "status": "ACTIVE",
                    "created_at": current_time,
                    "last_updated_at": current_time,
                    "resolved_at": None,
                    "duration_seconds": None,
                    "transitions": [],
                }

                self.active_alerts[alert_type] = alert
                self.alert_history.append(alert)

                emitted_events.append({
                    "event": "ACTIVATED",
                    "type": alert_type,
                    "level": level,
                    "message": message,
                })

            else:
                alert = self.active_alerts[alert_type]
                old_level = alert["level"]

                alert["last_updated_at"] = current_time
                alert["message"] = message

                if old_level != level:
                    transition = {
                        "from": old_level,
                        "to": level,
                        "timestamp": current_time,
                    }

                    alert["transitions"].append(transition)
                    alert["level"] = level

                    emitted_events.append({
                        "event": "SEVERITY_CHANGED",
                        "type": alert_type,
                        "from": old_level,
                        "to": level,
                    })

        # Resolve alerts whose conditions are no longer active.
        for alert_type in list(self.active_alerts.keys()):
            if alert_type not in conditions:
                alert = self.active_alerts.pop(alert_type)

                alert["status"] = "RESOLVED"
                alert["resolved_at"] = current_time
                alert["last_updated_at"] = current_time

                start = datetime.fromisoformat(alert["created_at"])
                end = datetime.fromisoformat(current_time)

                alert["duration_seconds"] = (
                    end - start
                ).total_seconds()

                emitted_events.append({
                    "event": "RESOLVED",
                    "type": alert_type,
                    "level": alert["level"],
                    "duration_seconds": alert["duration_seconds"],
                })

        return emitted_events

    def detect_drift(self):
        if (
            self.baseline_confidence is None
            or self.baseline_entropy is None
        ):
            return {
                "available": False,
                "message": "Baseline has not been configured.",
            }

        if len(self.confidence_window) < 10:
            return {
                "available": False,
                "message": "Insufficient predictions for drift detection.",
            }

        statistics = self.get_statistics()

        confidence_change = (
            statistics["average_confidence"]
            - self.baseline_confidence
        )

        entropy_change = (
            statistics["average_entropy"]
            - self.baseline_entropy
        )

        drift_detected = (
            confidence_change < -0.15
            or entropy_change > 0.25
        )

        return {
            "available": True,
            "drift_detected": drift_detected,
            "baseline_confidence": self.baseline_confidence,
            "current_confidence": statistics["average_confidence"],
            "confidence_change": confidence_change,
            "baseline_entropy": self.baseline_entropy,
            "current_entropy": statistics["average_entropy"],
            "entropy_change": entropy_change,
        }

    def save_history(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        prediction_path = os.path.join(
            output_dir,
            "prediction_history.json",
        )

        alert_path = os.path.join(
            output_dir,
            "alert_history.json",
        )

        with open(prediction_path, "w", encoding="utf-8") as file:
            json.dump(self.history, file, indent=4)

        with open(alert_path, "w", encoding="utf-8") as file:
            json.dump(self.alert_history, file, indent=4)

        print(f"Prediction history saved: {prediction_path}")
        print(f"Alert history saved: {alert_path}")

    def export_csv(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        csv_path = os.path.join(
            output_dir,
            "prediction_history.csv",
        )

        if not self.history:
            print("No prediction records available for CSV export.")
            return

        fieldnames = list(self.history[0].keys())

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(self.history)

        print(f"CSV exported: {csv_path}")


def run_demo():
    print("=" * 60)
    print("TIME-SERIES MONITOR TEST - VERSION 2")
    print("=" * 60)

    random.seed(42)

    monitor = TimeSeriesMonitor(window_size=50)

    monitor.set_baseline(
        confidence_values=[0.85] * 50,
        entropy_values=[0.30] * 50,
    )

    for i in range(100):
        if i < 60:
            confidence = random.uniform(0.70, 0.95)
            entropy = random.uniform(0.15, 0.55)
            failure_risk = random.uniform(0.05, 0.35)
        else:
            confidence = random.uniform(0.20, 0.55)
            entropy = random.uniform(0.70, 1.80)
            failure_risk = random.uniform(0.55, 0.95)

        prediction = random.randint(0, 9)

        if confidence > 0.75:
            correct = random.random() < 0.85
        elif confidence > 0.50:
            correct = random.random() < 0.60
        else:
            correct = random.random() < 0.25

        true_label = (
            prediction
            if correct
            else (prediction + random.randint(1, 9)) % 10
        )

        result = monitor.record_prediction(
            confidence=confidence,
            entropy=entropy,
            failure_risk=failure_risk,
            prediction=prediction,
            true_label=true_label,
        )

        if result["alerts"]:
            print(
                f"Prediction {i + 1}: "
                f"{result['alerts']}"
            )

    print("\nFinal statistics:")
    print(
        json.dumps(
            monitor.get_statistics(),
            indent=4,
        )
    )

    print("\nDrift detection:")
    print(
        json.dumps(
            monitor.detect_drift(),
            indent=4,
        )
    )

    print("\nActive alerts:")
    print(
        json.dumps(
            list(monitor.active_alerts.values()),
            indent=4,
        )
    )

    project_root = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
        )
    )

    output_dir = os.path.join(
        project_root,
        "artifacts",
        "phase5",
    )

    monitor.save_history(output_dir)
    monitor.export_csv(output_dir)

    print("\nTime-series monitor test completed.")


if __name__ == "__main__":
    run_demo()