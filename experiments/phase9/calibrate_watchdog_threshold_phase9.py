import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    fbeta_score,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase9"

MODEL_PATH = ARTIFACT_DIR / "watchdog_phase9.joblib"

CALIBRATION_PATH = (
    ARTIFACT_DIR / "threshold_calibration_data_phase9.npz"
)

THRESHOLD_PATH = (
    ARTIFACT_DIR / "watchdog_threshold_phase9.json"
)

METRICS_PATH = (
    ARTIFACT_DIR / "watchdog_calibration_metrics_phase9.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

BETA = 2

FEATURE_NAMES = [
    "entropy",
    "low_confidence",
    "mc_dropout_variance",
    "stochastic_disagreement",
    "embedding_distance",
    "mahalanobis_distance"
]


# ============================================================
# LOAD MODEL AND CALIBRATION DATA
# ============================================================

print("\n" + "=" * 70)
print("PHASE 9 - WATCHDOG THRESHOLD CALIBRATION")
print("=" * 70)

watchdog = joblib.load(MODEL_PATH)

data = np.load(CALIBRATION_PATH)

X_calibration = data["X"]

y_calibration = data["y_failure"]

assert X_calibration.shape == (1500, 6)

assert len(y_calibration) == 1500

assert np.array_equal(
    data["feature_names"],
    FEATURE_NAMES
)

assert np.isfinite(X_calibration).all()

assert set(np.unique(y_calibration)) == {0, 1}

print("\nCalibration samples:", len(y_calibration))

print("Calibration failures:", int(y_calibration.sum()))

print(
    "Calibration failure rate:",
    f"{100 * y_calibration.mean():.2f}%"
)


# ============================================================
# GENERATE WATCHDOG RISK SCORES
# ============================================================

print("\nGenerating watchdog risk scores...")

risk_scores = watchdog.predict_proba(
    X_calibration
)[:, 1]

assert np.isfinite(risk_scores).all()

assert np.all(risk_scores >= 0)

assert np.all(risk_scores <= 1)


# ============================================================
# OPTIMIZE F2 THRESHOLD
# ============================================================

print("\nSearching for optimal F2 threshold...")

candidate_thresholds = np.unique(
    risk_scores
)

best_threshold = None

best_f2 = -1.0

best_precision = -1.0

best_recall = 0.0

for threshold in candidate_thresholds:

    predictions = (
        risk_scores >= threshold
    ).astype(int)

    precision = precision_score(
        y_calibration,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_calibration,
        predictions,
        zero_division=0
    )

    f2 = fbeta_score(
        y_calibration,
        predictions,
        beta=BETA,
        zero_division=0
    )

    # Primary objective: maximize F2.
    # Tie-break 1: maximize precision.
    # Tie-break 2: choose the higher threshold.

    if (
        f2 > best_f2
        or (
            np.isclose(f2, best_f2)
            and precision > best_precision
        )
        or (
            np.isclose(f2, best_f2)
            and np.isclose(precision, best_precision)
            and (
                best_threshold is None
                or threshold > best_threshold
            )
        )
    ):

        best_threshold = float(threshold)

        best_f2 = float(f2)

        best_precision = float(precision)

        best_recall = float(recall)


# ============================================================
# EVALUATE CALIBRATED THRESHOLD
# ============================================================

calibrated_predictions = (
    risk_scores >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_calibration,
    calibrated_predictions
)

balanced_accuracy = balanced_accuracy_score(
    y_calibration,
    calibrated_predictions
)

precision = precision_score(
    y_calibration,
    calibrated_predictions,
    zero_division=0
)

recall = recall_score(
    y_calibration,
    calibrated_predictions,
    zero_division=0
)

f2 = fbeta_score(
    y_calibration,
    calibrated_predictions,
    beta=2,
    zero_division=0
)

confusion = confusion_matrix(
    y_calibration,
    calibrated_predictions
)

tn, fp, fn, tp = confusion.ravel()

false_positive_rate = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else 0.0
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 9 CALIBRATION RESULTS")
print("=" * 70)

print(f"Optimal threshold:  {best_threshold:.8f}")

print(f"Accuracy:           {accuracy:.4f}")

print(f"Balanced accuracy:  {balanced_accuracy:.4f}")

print(f"Precision:          {precision:.4f}")

print(f"Recall:             {recall:.4f}")

print(f"F2-score:           {f2:.4f}")

print(f"False positive rate:{false_positive_rate:.4f}")

print("\nConfusion matrix:")

print(confusion)


# ============================================================
# SAVE THRESHOLD
# ============================================================

threshold_information = {

    "phase": 9,

    "cnn_architecture": "DeeperCNN",

    "watchdog_model": "XGBoost",

    "threshold": best_threshold,

    "optimization_metric": "F2-score",

    "beta": BETA,

    "calibration_samples": len(y_calibration),

    "calibration_failures": int(y_calibration.sum()),

    "random_seed": 42,

    "official_test_set_used": False

}

with open(
    THRESHOLD_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        threshold_information,
        file,
        indent=4
    )


# ============================================================
# SAVE CALIBRATION METRICS
# ============================================================

metrics = {

    "phase": 9,

    "threshold": best_threshold,

    "optimization_metric": "F2-score",

    "accuracy": float(accuracy),

    "balanced_accuracy": float(balanced_accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f2_score": float(f2),

    "false_positive_rate": float(false_positive_rate),

    "confusion_matrix": confusion.tolist(),

    "true_negative": int(tn),

    "false_positive": int(fp),

    "false_negative": int(fn),

    "true_positive": int(tp),

    "calibration_samples": len(y_calibration),

    "calibration_failures": int(y_calibration.sum()),

    "official_test_set_used": False

}

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\nGenerated files:")

print(THRESHOLD_PATH)

print(METRICS_PATH)

print("\nCalibration dataset was used only for threshold selection.")

print("Watchdog model was not retrained.")

print("Official CIFAR-10 test set was not used.")

print("\nPHASE 9 STEP 3 COMPLETED.")
