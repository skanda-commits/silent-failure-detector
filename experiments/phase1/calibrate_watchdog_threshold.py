import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase1"

MODEL_PATH = ARTIFACT_DIR / "watchdog_phase1.joblib"
DATA_PATH = ARTIFACT_DIR / "threshold_calibration_data.npz"

THRESHOLD_OUTPUT = ARTIFACT_DIR / "watchdog_threshold_phase1.json"
METRICS_OUTPUT = ARTIFACT_DIR / "watchdog_threshold_calibration_metrics.json"

BETA = 2.0


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PHASE 1 - WATCHDOG THRESHOLD CALIBRATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    for path in [MODEL_PATH, DATA_PATH]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # --------------------------------------------------------
    # Load trained watchdog
    # --------------------------------------------------------

    print("\nLoading trained watchdog model...")

    watchdog = joblib.load(MODEL_PATH)

    print("Watchdog model loaded successfully.")

    # --------------------------------------------------------
    # Load threshold calibration dataset
    # --------------------------------------------------------

    print("\nLoading threshold calibration dataset...")

    data = np.load(DATA_PATH, allow_pickle=True)

    X = np.asarray(data["X"], dtype=np.float32)
    y_true = np.asarray(data["y_failure"], dtype=np.int64)

    print(f"Feature shape: {X.shape}")
    print(f"Calibration samples: {len(y_true)}")
    print(f"Actual failures: {int(y_true.sum())}")
    print(f"Correct predictions: {int((y_true == 0).sum())}")

    if X.ndim != 2:
        raise ValueError("Feature array must be two-dimensional.")

    if len(X) != len(y_true):
        raise ValueError("Feature and label counts do not match.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Failure labels must contain only 0 and 1.")

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Calibration dataset must contain both classes."
        )

    # --------------------------------------------------------
    # Generate watchdog risk scores
    # --------------------------------------------------------

    print("\nGenerating watchdog risk scores...")

    probabilities = watchdog.predict_proba(X)

    class_labels = list(watchdog.classes_)

    if 1 not in class_labels:
        raise ValueError(
            "Watchdog model does not contain the failure class (1)."
        )

    failure_column = class_labels.index(1)

    risk_scores = probabilities[:, failure_column]

    print("Risk scores generated successfully.")
    print(f"Minimum risk score: {risk_scores.min():.4f}")
    print(f"Maximum risk score: {risk_scores.max():.4f}")

    # --------------------------------------------------------
    # Search possible thresholds
    # --------------------------------------------------------

    print("\nSearching for the best operating threshold...")
    print(f"Optimization objective: F{BETA:.0f}-score")

    # Each unique predicted score is a candidate threshold.
    # This avoids relying on an arbitrary fixed threshold grid.
    thresholds = np.unique(risk_scores)

    results = []

    for threshold in thresholds:

        predictions = (
            risk_scores >= threshold
        ).astype(np.int64)

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0
        )

        f2 = fbeta_score(
            y_true,
            predictions,
            beta=BETA,
            zero_division=0
        )

        results.append({
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f2_score": float(f2),
        })

    # Select maximum F2.
    # If tied, prefer higher precision, then higher threshold.
    best_result = max(
        results,
        key=lambda item: (
            item["f2_score"],
            item["precision"],
            item["threshold"],
        )
    )

    best_threshold = best_result["threshold"]

    # --------------------------------------------------------
    # Evaluate selected threshold on calibration data
    # --------------------------------------------------------

    calibrated_predictions = (
        risk_scores >= best_threshold
    ).astype(np.int64)

    accuracy = accuracy_score(
        y_true,
        calibrated_predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        calibrated_predictions
    )

    precision = precision_score(
        y_true,
        calibrated_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        calibrated_predictions,
        zero_division=0
    )

    f1 = fbeta_score(
        y_true,
        calibrated_predictions,
        beta=1,
        zero_division=0
    )

    f2 = fbeta_score(
        y_true,
        calibrated_predictions,
        beta=BETA,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        risk_scores
    )

    matrix = confusion_matrix(
        y_true,
        calibrated_predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    # --------------------------------------------------------
    # Save selected threshold
    # --------------------------------------------------------

    threshold_information = {
        "threshold": float(best_threshold),
        "optimization_metric": "F2-score",
        "beta": BETA,
        "tie_breaking": [
            "higher F2-score",
            "higher precision",
            "higher threshold"
        ],
        "calibration_samples": int(len(y_true)),
        "calibration_failure_rate": float(y_true.mean()),
        "calibration_f2_score": float(f2),
        "calibration_precision": float(precision),
        "calibration_recall": float(recall),
        "model_file": MODEL_PATH.name,
        "calibration_data_file": DATA_PATH.name,
        "random_seed": 42,
    }

    with open(
        THRESHOLD_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            threshold_information,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Save calibration metrics and threshold search results
    # --------------------------------------------------------

    metrics = {
        "evaluation_type": "threshold calibration",
        "warning": (
            "These metrics are measured on the dataset used to "
            "select the threshold. They are not an independent "
            "final performance estimate."
        ),
        "selected_threshold": float(best_threshold),
        "optimization_metric": "F2-score",
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "f2_score": float(f2),
        "roc_auc": float(roc_auc),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "threshold_search_results": results,
    }

    with open(
        METRICS_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("THRESHOLD CALIBRATION RESULTS")
    print("=" * 70)

    print(f"\nSelected threshold: {best_threshold:.6f}")

    print("\nCalibration metrics:")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"F2 Score:          {f2:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")

    print("\nConfusion Matrix:")
    print(matrix)

    print("\nFailure detection details:")
    print(f"Correctly identified failures: {tp}")
    print(f"Missed failures:              {fn}")
    print(f"False alarms:                 {fp}")
    print(f"Correctly identified safe:    {tn}")

    print("\nSaved files:")
    print(THRESHOLD_OUTPUT)
    print(METRICS_OUTPUT)

    print("\n" + "=" * 70)
    print("THRESHOLD CALIBRATION COMPLETED")
    print("=" * 70)

    print(
        "\nImportant: These calibration metrics are used for "
        "threshold selection. We will use the untouched official "
        "CIFAR-10 test set for final independent evaluation."
    )


if __name__ == "__main__":
    main()