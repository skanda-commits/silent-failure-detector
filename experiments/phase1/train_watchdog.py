import json
import sys
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

ARTIFACT_DIR = (
    PROJECT_ROOT / "artifacts/phase1"
)

TRAIN_PATH = (
    ARTIFACT_DIR / "watchdog_train_data.npz"
)

VALIDATION_PATH = (
    ARTIFACT_DIR / "watchdog_validation_data.npz"
)

MODEL_PATH = (
    ARTIFACT_DIR / "watchdog_phase1.joblib"
)

METRICS_PATH = (
    ARTIFACT_DIR / "watchdog_training_metrics.json"
)

IMPORTANCE_PATH = (
    ARTIFACT_DIR / "watchdog_feature_importance_phase1.json"
)


# ============================================================
# INITIAL INFORMATION
# ============================================================

print("\n" + "=" * 70)

print("PHASE 1 - XGBOOST WATCHDOG TRAINING")

print("=" * 70)

print("Random seed:", SEED)


# ============================================================
# VERIFY INPUT FILES
# ============================================================

for path in [TRAIN_PATH, VALIDATION_PATH]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required dataset not found: {path}"
        )


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\nLoading watchdog training dataset...")

train_data = np.load(
    TRAIN_PATH,
    allow_pickle=False
)

X_train = train_data["X"].astype(np.float32)

y_train = train_data["y_failure"].astype(np.int64)

feature_names = train_data["feature_names"].tolist()

train_data.close()


# ============================================================
# LOAD VALIDATION DATA
# ============================================================

print("Loading watchdog validation dataset...")

validation_data = np.load(
    VALIDATION_PATH,
    allow_pickle=False
)

X_validation = validation_data["X"].astype(np.float32)

y_validation = validation_data["y_failure"].astype(np.int64)

validation_feature_names = (
    validation_data["feature_names"].tolist()
)

validation_data.close()


# ============================================================
# VERIFY DATA
# ============================================================

assert X_train.ndim == 2

assert X_validation.ndim == 2

assert X_train.shape[1] == len(feature_names)

assert X_validation.shape[1] == len(feature_names)

assert feature_names == validation_feature_names

assert len(X_train) == len(y_train)

assert len(X_validation) == len(y_validation)

assert np.isfinite(X_train).all()

assert np.isfinite(X_validation).all()

assert set(np.unique(y_train)) == {0, 1}

assert set(np.unique(y_validation)) == {0, 1}

print("\nDataset verification successful.")

print("Training feature shape:", X_train.shape)

print("Validation feature shape:", X_validation.shape)

print("Monitoring features:", feature_names)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

train_correct = int(
    np.sum(y_train == 0)
)

train_failures = int(
    np.sum(y_train == 1)
)

validation_correct = int(
    np.sum(y_validation == 0)
)

validation_failures = int(
    np.sum(y_validation == 1)
)

print("\nTraining class distribution:")

print("Correct predictions:", train_correct)

print("Incorrect predictions:", train_failures)

print("\nValidation class distribution:")

print("Correct predictions:", validation_correct)

print("Incorrect predictions:", validation_failures)


# ============================================================
# HANDLE CLASS IMBALANCE
# ============================================================

scale_pos_weight = (
    train_correct / train_failures
)

print("\nClass imbalance adjustment:")

print(
    f"scale_pos_weight: {scale_pos_weight:.4f}"
)


# ============================================================
# INITIALIZE XGBOOST MODEL
# ============================================================

model = xgb.XGBClassifier(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.04,

    subsample=0.85,

    colsample_bytree=0.90,

    objective="binary:logistic",

    eval_metric="logloss",

    scale_pos_weight=scale_pos_weight,

    random_state=SEED,

    n_jobs=4,

    tree_method="hist"
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n" + "=" * 70)

print("TRAINING XGBOOST WATCHDOG")

print("=" * 70)

model.fit(
    X_train,
    y_train,
    verbose=False
)

print("\nXGBoost training completed.")


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

print("\nEvaluating on independent watchdog validation data...")

validation_probabilities = model.predict_proba(
    X_validation
)[:, 1]

# 0.5 is used only as a diagnostic reference threshold.
# The final operating threshold will be selected separately.

validation_predictions = (
    validation_probabilities >= 0.5
).astype(np.int64)


# ============================================================
# CALCULATE VALIDATION METRICS
# ============================================================

accuracy = accuracy_score(
    y_validation,
    validation_predictions
)

balanced_accuracy = balanced_accuracy_score(
    y_validation,
    validation_predictions
)

precision = precision_score(
    y_validation,
    validation_predictions,
    zero_division=0
)

recall = recall_score(
    y_validation,
    validation_predictions,
    zero_division=0
)

f1 = f1_score(
    y_validation,
    validation_predictions,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_validation,
    validation_probabilities
)

pr_auc = average_precision_score(
    y_validation,
    validation_probabilities
)

confusion = confusion_matrix(
    y_validation,
    validation_predictions,
    labels=[0, 1]
)

report = classification_report(
    y_validation,
    validation_predictions,
    labels=[0, 1],
    target_names=[
        "Correct prediction",
        "Incorrect prediction"
    ],
    output_dict=True,
    zero_division=0
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)

print("WATCHDOG VALIDATION RESULTS")

print("=" * 70)

print(f"Accuracy:          {accuracy:.4f}")

print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

print(f"Precision:         {precision:.4f}")

print(f"Recall:            {recall:.4f}")

print(f"F1 Score:          {f1:.4f}")

print(f"ROC-AUC:           {roc_auc:.4f}")

print(f"PR-AUC:            {pr_auc:.4f}")

print("\nConfusion Matrix:")

print(confusion)

print("\nClassification Report:")

print(
    classification_report(
        y_validation,
        validation_predictions,
        labels=[0, 1],
        target_names=[
            "Correct prediction",
            "Incorrect prediction"
        ],
        zero_division=0
    )
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)

print("FEATURE IMPORTANCE")

print("=" * 70)

importance_values = model.feature_importances_

feature_importance = {}

for name, value in sorted(
    zip(feature_names, importance_values),
    key=lambda item: item[1],
    reverse=True
):

    feature_importance[name] = float(value)

    print(
        f"{name:30s}: {value:.6f}"
    )


# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving trained watchdog model...")

joblib.dump(
    model,
    MODEL_PATH
)

print("Model saved:", MODEL_PATH)


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

with open(
    IMPORTANCE_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        feature_importance,
        file,
        indent=4
    )

print("Feature importance saved:", IMPORTANCE_PATH)


# ============================================================
# SAVE TRAINING METRICS
# ============================================================

metrics = {

    "experiment": "Phase 1 XGBoost watchdog",

    "random_seed": SEED,

    "model": "XGBClassifier",

    "training_samples": len(X_train),

    "validation_samples": len(X_validation),

    "number_of_features": len(feature_names),

    "feature_names": feature_names,

    "class_distribution": {

        "training_correct": train_correct,

        "training_incorrect": train_failures,

        "validation_correct": validation_correct,

        "validation_incorrect": validation_failures

    },

    "scale_pos_weight": float(scale_pos_weight),

    "hyperparameters": model.get_params(),

    "validation_threshold": 0.5,

    "validation_metrics": {

        "accuracy": float(accuracy),

        "balanced_accuracy": float(balanced_accuracy),

        "precision": float(precision),

        "recall": float(recall),

        "f1_score": float(f1),

        "roc_auc": float(roc_auc),

        "pr_auc": float(pr_auc),

        "confusion_matrix": confusion.tolist(),

        "classification_report": report

    },

    "feature_importance": feature_importance,

    "threshold_optimized_on_validation": False,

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

print("\nMetrics saved:", METRICS_PATH)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)

print("WATCHDOG TRAINING COMPLETED SUCCESSFULLY")

print("=" * 70)

print("\nGenerated files:")

print(MODEL_PATH)

print(METRICS_PATH)

print(IMPORTANCE_PATH)

print("\nValidation threshold was diagnostic only.")

print("Threshold calibration dataset remains untouched.")

print("Official CIFAR-10 test set remains untouched.")

print("\nPhase 1 watchdog training finished.")
