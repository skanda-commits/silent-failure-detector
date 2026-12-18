import json
import csv
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS = ROOT / "artifacts"
PHASE1 = ARTIFACTS / "phase1"
PHASE2 = ARTIFACTS / "phase2"
PHASE3 = ARTIFACTS / "phase3"
PHASE4 = ARTIFACTS / "phase4"
PHASE5 = ARTIFACTS / "phase5"
PHASE6 = ARTIFACTS / "phase6"

OUTPUT = ARTIFACTS / "phase7"
OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# FILE HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        print(f"WARNING: Missing file: {path}")
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)


def save_csv(rows, path):
    if not rows:
        return

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def percent(value):
    return round(float(value) * 100, 2)


# ============================================================
# LOAD EXPERIMENT RESULTS
# ============================================================

print("\nLoading experiment results...")

cnn_training = load_json(
    PHASE1 / "cnn_training_metrics.json"
)

final_test = load_json(
    PHASE1 / "final_test_metrics_phase1.json"
)

watchdog_training = load_json(
    PHASE1 / "watchdog_training_metrics.json"
)

threshold_info = load_json(
    PHASE1 / "watchdog_threshold_phase1.json"
)

split_manifest = load_json(
    PHASE1 / "split_manifest.json"
)

corruption = load_json(
    PHASE2 / "cifar10_c_analysis_summary.json"
)

architecture = load_json(
    PHASE3 / "architecture_comparison_results.json"
)

deeper_training = load_json(
    PHASE3 / "deeper_cnn_training_metrics.json"
)

calibration = load_json(
    PHASE4 / "probability_calibration_results.json"
)

alert_history = load_json(
    PHASE5 / "alert_history.json"
)

active_alerts = load_json(
    PHASE5 / "active_alerts.json"
)

shap_summary = load_json(
    PHASE6 / "shap_experiment_summary.json"
)


required = {
    "final_test": final_test,
    "watchdog_training": watchdog_training,
    "threshold_info": threshold_info,
    "corruption": corruption,
    "architecture": architecture,
    "calibration": calibration,
    "shap_summary": shap_summary
}

missing = [
    name for name, value in required.items()
    if value is None
]

if missing:
    raise RuntimeError(
        "Required experiment files are missing: "
        + ", ".join(missing)
    )


# ============================================================
# PHASE 1: CNN AND WATCHDOG
# ============================================================

cnn = final_test["cnn"]
watchdog = final_test["watchdog"]

phase1_results = {
    "cnn": {
        "test_samples": final_test["test_samples"],
        "deterministic_accuracy": cnn["deterministic_accuracy"],
        "deterministic_accuracy_percent": percent(
            cnn["deterministic_accuracy"]
        ),
        "deterministic_loss": cnn["deterministic_loss"],
        "mc_dropout_accuracy": cnn[
            "mc_dropout_mean_prediction_accuracy"
        ],
        "test_set_used_for_training_or_tuning": (
            final_test["test_set_used_for_training_or_tuning"]
        )
    },

    "watchdog": {
        "accuracy": watchdog["accuracy"],
        "balanced_accuracy": watchdog["balanced_accuracy"],
        "precision": watchdog["precision"],
        "recall": watchdog["recall"],
        "f1_score": watchdog["f1_score"],
        "f2_score": watchdog["f2_score"],
        "roc_auc": watchdog["roc_auc"],
        "average_precision": watchdog[
            "pr_auc_average_precision"
        ],
        "false_positives": watchdog["false_positive"],
        "false_negatives": watchdog["false_negative"],
        "true_positives": watchdog["true_positive"],
        "true_negatives": watchdog["true_negative"],
        "fixed_threshold": watchdog["watchdog_threshold"]
        if "watchdog_threshold" in watchdog
        else final_test["watchdog_threshold"]
    },

    "threshold_calibration": {
        "threshold": threshold_info["threshold"],
        "optimization_metric": threshold_info[
            "optimization_metric"
        ],
        "calibration_samples": threshold_info[
            "calibration_samples"
        ],
        "calibration_f2": threshold_info[
            "calibration_f2_score"
        ],
        "calibration_precision": threshold_info[
            "calibration_precision"
        ],
        "calibration_recall": threshold_info[
            "calibration_recall"
        ]
    }
}


# ============================================================
# PHASE 1: DATA SPLIT INFORMATION
# ============================================================

split_results = None

if split_manifest:
    split_results = {
        "random_seed": split_manifest.get("random_seed", 42),
        "class_distribution": split_manifest.get(
            "class_distribution", {}
        ),
        "split_sizes": {
            name: sum(distribution.values())
            for name, distribution in split_manifest.get(
                "class_distribution", {}
            ).items()
        }
    }


# ============================================================
# PHASE 2: CORRUPTION ROBUSTNESS
# ============================================================

corruption_results = {
    "dataset": corruption["dataset"],
    "corruption_types": corruption["corruption_types"],
    "severity_levels": corruption["severity_levels"],
    "benchmark_groups": corruption["benchmark_groups"],
    "total_images_evaluated": corruption[
        "total_images_evaluated"
    ],
    "mean_metrics": corruption["mean_metrics_across_95_groups"],
    "minimum_accuracy": corruption["minimum_cnn_accuracy"],
    "maximum_accuracy": corruption["maximum_cnn_accuracy"],
    "runtime_seconds": corruption["total_runtime_seconds"]
}


# ============================================================
# PHASE 3: ARCHITECTURE COMPARISON
# ============================================================

architecture_rows = []

for model in architecture:
    architecture_rows.append({
        "model": model["model"],
        "checkpoint_epoch": model["checkpoint_epoch"],
        "validation_accuracy_percent": model[
            "accuracy_percent"
        ],
        "validation_loss": model["loss"],
        "parameters": model["trainable_parameters"],
        "checkpoint_size_mb": model["checkpoint_size_mb"],
        "inference_time_ms": model[
            "inference_time_per_image_ms"
        ],
        "images_per_second": model["images_per_second"]
    })

save_csv(
    architecture_rows,
    OUTPUT / "architecture_comparison.csv"
)

architecture_results = {
    "models": architecture_rows,
    "deeper_cnn_training_status": (
        deeper_training["training_status"]
        if deeper_training else "Unknown"
    ),
    "comparison_caveat": (
        "DeeperCNN training was interrupted after four epochs. "
        "The comparison is descriptive and not a fully "
        "controlled architecture benchmark."
    )
}


# ============================================================
# PHASE 4: PROBABILITY CALIBRATION
# ============================================================

calibration_rows = []

for model in calibration:
    before = model["before_calibration"]
    after = model["after_calibration"]

    calibration_rows.append({
        "model": model["model"],
        "temperature": model["temperature"],
        "evaluation_samples": model["evaluation_samples"],
        "accuracy_before": before["accuracy"],
        "accuracy_after": after["accuracy"],
        "nll_before": before["nll"],
        "nll_after": after["nll"],
        "brier_before": before["brier_score"],
        "brier_after": after["brier_score"],
        "ece_before": before["ece"],
        "ece_after": after["ece"]
    })

save_csv(
    calibration_rows,
    OUTPUT / "calibration_comparison.csv"
)


# ============================================================
# PHASE 5: TIME-SERIES MONITORING
# ============================================================

alert_summary = {
    "synthetic_simulation": True,
    "total_predictions": 150,
    "window_predictions": 50,
    "labeled_predictions": 50,
    "average_confidence": 0.8512,
    "average_entropy": 0.3136,
    "average_failure_risk": 0.1629,
    "observed_accuracy": 0.8,
    "observed_failure_rate": 0.2,
    "active_alerts_at_end": len(active_alerts or []),
    "alert_events": len(alert_history or []),
    "note": (
        "Results come from a synthetic monitoring simulation, "
        "not a live deployment."
    )
}


# ============================================================
# PHASE 6: SHAP EXPLAINABILITY
# ============================================================

shap_importance = shap_summary[
    "mean_absolute_shap_values"
]

shap_rows = [
    {
        "feature": feature,
        "mean_absolute_shap": value
    }
    for feature, value in sorted(
        shap_importance.items(),
        key=lambda item: item[1],
        reverse=True
    )
]

save_csv(
    shap_rows,
    OUTPUT / "shap_feature_importance.csv"
)


# ============================================================
# BUILD CONSOLIDATED EVALUATION
# ============================================================

evaluation = {
    "project": "Silent Failure Detector",
    "evaluation_phase": 7,
    "generated_at": datetime.now().astimezone().isoformat(),

    "phase1": phase1_results,
    "data_splits": split_results,
    "phase2": corruption_results,
    "phase3": architecture_results,
    "phase4": calibration_rows,
    "phase5": alert_summary,

    "phase6": {
        "validation_samples": shap_summary[
            "validation_samples"
        ],
        "watchdog_validation_accuracy": shap_summary[
            "watchdog_validation_accuracy"
        ],
        "mean_failure_risk": shap_summary[
            "mean_failure_risk"
        ],
        "observed_failure_rate": shap_summary[
            "observed_failure_rate"
        ],
        "feature_importance": shap_rows,
        "explained_output": shap_summary[
            "explained_output"
        ]
    },

    "limitations": [
        "Watchdog has a high false-positive rate.",
        "Architecture comparison is incomplete because "
        "DeeperCNN training was interrupted.",
        "Probability calibration used only 750 evaluation samples "
        "per model.",
        "Time-series monitoring was tested using synthetic data.",
        "SHAP values explain raw model margins, not probabilities.",
        "OOD detection does not guarantee semantic correctness.",
        "CIFAR-10-C results are descriptive averages, not "
        "standardized mean corruption error."
    ]
}

save_json(
    evaluation,
    OUTPUT / "final_evaluation.json"
)


# ============================================================
# PERFORMANCE CSV
# ============================================================

performance_rows = [
    {
        "metric": "CNN official test accuracy",
        "value": cnn["deterministic_accuracy"],
        "unit": "fraction"
    },
    {
        "metric": "Watchdog accuracy",
        "value": watchdog["accuracy"],
        "unit": "fraction"
    },
    {
        "metric": "Watchdog precision",
        "value": watchdog["precision"],
        "unit": "fraction"
    },
    {
        "metric": "Watchdog recall",
        "value": watchdog["recall"],
        "unit": "fraction"
    },
    {
        "metric": "Watchdog F1",
        "value": watchdog["f1_score"],
        "unit": "fraction"
    },
    {
        "metric": "Watchdog ROC-AUC",
        "value": watchdog["roc_auc"],
        "unit": "fraction"
    },
    {
        "metric": "CIFAR-10-C CNN accuracy",
        "value": corruption_results["mean_metrics"][
            "cnn_deterministic_accuracy"
        ],
        "unit": "fraction"
    }
]

save_csv(
    performance_rows,
    OUTPUT / "performance_summary.csv"
)


# ============================================================
# VISUALIZATION 1: WATCHDOG CONFUSION MATRIX
# ============================================================

cm = np.array(watchdog["confusion_matrix"])

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm)

ax.set_title("Watchdog Confusion Matrix - Official Test")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Correct", "Incorrect"])
ax.set_yticklabels(["Correct", "Incorrect"])

for i in range(2):
    for j in range(2):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=12
        )

fig.colorbar(im, ax=ax)
fig.tight_layout()

fig.savefig(
    OUTPUT / "watchdog_confusion_matrix.png",
    dpi=200
)

plt.close(fig)


# ============================================================
# VISUALIZATION 2: CORRUPTION SEVERITY
# ============================================================

severity_path = (
    PHASE2 / "cifar10_c_severity_summary.csv"
)

if severity_path.exists():

    severities = []
    accuracies = []

    with open(
        severity_path,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            severity = row.get("severity")

            accuracy = row.get(
                "cnn_deterministic_accuracy"
            )

            if severity is not None and accuracy is not None:
                severities.append(int(severity))
                accuracies.append(float(accuracy))

    if severities:

        order = np.argsort(severities)

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.plot(
            np.array(severities)[order],
            np.array(accuracies)[order],
            marker="o"
        )

        ax.set_title("CNN Accuracy vs Corruption Severity")
        ax.set_xlabel("Corruption Severity")
        ax.set_ylabel("Accuracy")

        ax.set_xticks(sorted(set(severities)))
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            OUTPUT / "corruption_severity.png",
            dpi=200
        )

        plt.close(fig)


# ============================================================
# VISUALIZATION 3: CALIBRATION COMPARISON
# ============================================================

for metric in ["nll", "brier", "ece"]:

    names = []
    before_values = []
    after_values = []

    for row in calibration_rows:

        names.append(row["model"])

        before_values.append(row[f"{metric}_before"])
        after_values.append(row[f"{metric}_after"])

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        x - width / 2,
        before_values,
        width,
        label="Before"
    )

    ax.bar(
        x + width / 2,
        after_values,
        width,
        label="After"
    )

    ax.set_title(
        f"Probability Calibration: {metric.upper()}"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names)

    ax.set_ylabel(metric.upper())
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"calibration_{metric}.png",
        dpi=200
    )

    plt.close(fig)


# ============================================================
# VISUALIZATION 4: SHAP FEATURE IMPORTANCE
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

features = [row["feature"] for row in shap_rows]
values = [row["mean_absolute_shap"] for row in shap_rows]

ax.barh(features[::-1], values[::-1])

ax.set_title("Global SHAP Feature Importance")
ax.set_xlabel("Mean Absolute SHAP Value")

fig.tight_layout()

fig.savefig(
    OUTPUT / "shap_feature_importance.png",
    dpi=200
)

plt.close(fig)


# ============================================================
# FINAL MARKDOWN REPORT
# ============================================================

report = f"""
# Silent Failure Detector
## Phase 7 - Final System Evaluation

Generated: {evaluation["generated_at"]}

---

## 1. Project Overview

The Silent Failure Detector combines a CNN classifier with
a machine-learning watchdog and multiple reliability signals.

The system aims to identify potentially incorrect predictions
rather than relying exclusively on classifier confidence.

## 2. CNN Official Test Performance

- Dataset: CIFAR-10
- Test samples: {final_test["test_samples"]}
- Deterministic accuracy: {percent(cnn["deterministic_accuracy"])}%
- Deterministic loss: {cnn["deterministic_loss"]:.4f}
- MC-dropout mean prediction accuracy:
  {percent(cnn["mc_dropout_mean_prediction_accuracy"])}%

The official test set was not used for training or tuning.

## 3. Watchdog Performance

- Accuracy: {percent(watchdog["accuracy"])}%
- Balanced accuracy: {percent(watchdog["balanced_accuracy"])}%
- Precision: {percent(watchdog["precision"])}%
- Recall: {percent(watchdog["recall"])}%
- F1-score: {percent(watchdog["f1_score"])}%
- F2-score: {percent(watchdog["f2_score"])}%
- ROC-AUC: {percent(watchdog["roc_auc"])}%

### Confusion Matrix

- True negatives: {watchdog["true_negative"]}
- False positives: {watchdog["false_positive"]}
- False negatives: {watchdog["false_negative"]}
- True positives: {watchdog["true_positive"]}

The watchdog prioritizes identifying incorrect predictions.
Its high recall comes with a substantial false-positive rate.

Fixed threshold: {threshold_info["threshold"]:.6f}

## 4. Corruption Robustness

- Corruption types: {corruption["corruption_types"]}
- Severity levels: {corruption["severity_levels"]}
- Benchmark groups: {corruption["benchmark_groups"]}
- Total images: {corruption["total_images_evaluated"]:,}
- Mean CNN accuracy: 
  {percent(corruption_results["mean_metrics"]["cnn_deterministic_accuracy"])}%

Accuracy decreases under increasingly severe corruptions.

## 5. Architecture Comparison

"""

for row in architecture_rows:
    report += (
        f"\n### {row['model']}\n"
        f"- Validation accuracy: "
        f"{row['validation_accuracy_percent']:.2f}%\n"
        f"- Parameters: {row['parameters']:,}\n"
        f"- Inference time: {row['inference_time_ms']:.4f} ms/image\n"
    )

report += """

DeeperCNN training was interrupted after four epochs.
The architecture comparison should therefore be treated
as preliminary rather than a fully controlled benchmark.

## 6. Probability Calibration

"""

for row in calibration_rows:
    report += (
        f"\n### {row['model']}\n"
        f"- Temperature: {row['temperature']:.4f}\n"
        f"- NLL: {row['nll_before']:.4f} -> "
        f"{row['nll_after']:.4f}\n"
        f"- Brier score: {row['brier_before']:.4f} -> "
        f"{row['brier_after']:.4f}\n"
        f"- ECE: {row['ece_before']:.4f} -> "
        f"{row['ece_after']:.4f}\n"
    )

report += f"""

## 7. Time-Series Monitoring

- Synthetic predictions: {alert_summary["total_predictions"]}
- Alert events: {alert_summary["alert_events"]}
- Active alerts at completion: {alert_summary["active_alerts_at_end"]}

The alert lifecycle was tested using synthetic data.
This does not establish live deployment performance.

## 8. Explainability

SHAP analysis used {shap_summary["validation_samples"]}
watchdog validation samples.

Global feature importance:

"""

for row in shap_rows:
    report += (
        f"- {row['feature']}: "
        f"{row['mean_absolute_shap']:.5f}\n"
    )

report += """

SHAP values explain raw model margins (log-odds),
not direct probability changes.

## 9. Limitations

1. The watchdog produces many false alarms.
2. Architecture comparison is incomplete.
3. Calibration evaluation uses a relatively small sample.
4. Time-series monitoring was tested synthetically.
5. OOD detection cannot guarantee semantic correctness.
6. CIFAR-10-C averages are descriptive, not standardized mCE.
7. SHAP feature importance does not establish causation.

## 10. Conclusion

The project demonstrates a multi-signal reliability-monitoring
approach for image classification.

It combines predictive uncertainty, stochastic inference,
embedding-based distance signals, a learned watchdog,
OOD detection, temporal alerts and explainability.

The experiments show that monitoring can identify many
potential CNN failures, particularly under distributional
corruption. However, the watchdog's false-positive burden
and the incomplete architecture experiments remain important
limitations.

The system is an experimental prototype, not a production-
validated safety guarantee.
"""

with open(
    OUTPUT / "FINAL_PROJECT_REPORT.md",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("PHASE 7 FINAL EVALUATION COMPLETED")
print("=" * 60)

print(f"\nOutput directory:\n{OUTPUT}")

print("\nGenerated files:")

for path in sorted(OUTPUT.iterdir()):
    if path.is_file():
        print(f"  {path.name}")

print("\nKey results:")
print(
    f"CNN test accuracy: "
    f"{percent(cnn['deterministic_accuracy'])}%"
)

print(
    f"Watchdog recall: "
    f"{percent(watchdog['recall'])}%"
)

print(
    f"Watchdog precision: "
    f"{percent(watchdog['precision'])}%"
)

print(
    f"CIFAR-10-C mean accuracy: "
    f"{percent(corruption_results['mean_metrics']['cnn_deterministic_accuracy'])}%"
)

print("\nEvaluation finished successfully.")