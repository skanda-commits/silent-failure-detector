import json
from pathlib import Path

import joblib
import numpy as np

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase9"

TRAIN_PATH = ARTIFACT_DIR / "watchdog_train_data_phase9.npz"

VALIDATION_PATH = (
    ARTIFACT_DIR / "watchdog_validation_data_phase9.npz"
)

MODEL_PATH = ARTIFACT_DIR / "watchdog_phase9.joblib"

METRICS_PATH = ARTIFACT_DIR / "watchdog_metrics_phase9.json"

IMPORTANCE_PATH = (
    ARTIFACT_DIR / "watchdog_feature_importance_phase9.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42

FEATURE_NAMES = [
    "entropy",
    "low_confidence",
    "mc_dropout_variance",
    "stochastic_disagreement",
    "embedding_distance",
    "mahalanobis_distance"
]


# ============================================================
# LOAD DATASETS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 9 - XGBOOST WATCHDOG TRAINING")
print("=" * 70)

train_data = np.load(TRAIN_PATH)

validation_data = np.load(VALIDATION_PATH)

X_train = train_data["X"]
y_train = train_data["y_failure"]

X_validation = validation_data["X"]
y_validation = validation_data["y_failure"]

assert X_train.shape == (3000, 6)
assert X_validation.shape == (1500, 6)

assert np.array_equal(
    train_data["feature_names"],
    FEATURE_NAMES
)

assert np.array_equal(
    validation_data["feature_names"],
    FEATURE_NAMES
)

assert np.isfinite(X_train).all()
assert np.isfinite(X_validation).all()

assert set(np.unique(y_train)) == {0, 1}
assert set(np.unique(y_validation)) == {0, 1}

print("\nTraining samples:", len(y_train))
print("Validation samples:", len(y_validation))

print("Training failures:", int(y_train.sum()))
print("Validation failures:", int(y_validation.sum()))


# ============================================================
# CLASS IMBALANCE
# ============================================================

negative_count = int((y_train == 0).sum())

positive_count = int((y_train == 1).sum())

scale_pos_weight = (
    negative_count / positive_count
)

print("\nClass imbalance:")
print("Correct predictions:", negative_count)
print("Incorrect predictions:", positive_count)
print("Scale positive weight:", scale_pos_weight)


# ============================================================
# INITIALIZE XGBOOST
# ============================================================

print("\nInitializing XGBoost...")

watchdog = XGBClassifier(

    n_estimators=300,

    max_depth=4,

    learning_rate=0.04,

    subsample=0.85,

    colsample_bytree=0.90,

    objective="binary:logistic",

    eval_metric="logloss",

    scale_pos_weight=scale_pos_weight,

    random_state=RANDOM_SEED,

    n_jobs=4,

    tree_method="hist"
)


# ============================================================
# TRAIN WATCHDOG
# ============================================================

print("\nTraining watchdog...")

watchdog.fit(
    X_train,
    y_train
)

print("Training completed.")


# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

print("\nEvaluating on validation dataset...")

validation_probabilities = watchdog.predict_proba(
    X_validation
)[:, 1]

diagnostic_threshold = 0.50

validation_predictions = (
    validation_probabilities >= diagnostic_threshold
).astype(int)


# ============================================================
# VALIDATION METRICS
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

f2 = fbeta_score(
    y_validation,
    validation_predictions,
    beta=2,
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
    validation_predictions
)

tn, fp, fn, tp = confusion.ravel()

false_positive_rate = (
    fp / (fp + tn)
    if (fp + tn) > 0
    else 0.0
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PHASE 9 WATCHDOG VALIDATION RESULTS")
print("=" * 70)

print(f"Diagnostic threshold: {diagnostic_threshold:.4f}")

print(f"Accuracy:           {accuracy:.4f}")

print(f"Balanced accuracy:  {balanced_accuracy:.4f}")

print(f"Precision:          {precision:.4f}")

print(f"Recall:             {recall:.4f}")

print(f"F1-score:           {f1:.4f}")

print(f"F2-score:           {f2:.4f}")

print(f"ROC-AUC:            {roc_auc:.4f}")

print(f"PR-AUC:             {pr_auc:.4f}")

print(f"False positive rate:{false_positive_rate:.4f}")

print("\nConfusion matrix:")

print(confusion)

print("\nClassification report:")

print(
    classification_report(
        y_validation,
        validation_predictions,
        target_names=[
            "Correct CNN prediction",
            "Incorrect CNN prediction"
        ],
        zero_division=0
    )
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\nFeature importance:")

feature_importance = {}

for name, importance in zip(
    FEATURE_NAMES,
    watchdog.feature_importances_
):

    feature_importance[name] = float(importance)

    print(
        f"{name:30s}: {importance:.6f}"
    )


# ============================================================
# SAVE WATCHDOG MODEL
# ============================================================

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    watchdog,
    MODEL_PATH
)

print("\nWatchdog model saved:")
print(MODEL_PATH)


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


# ============================================================
# SAVE VALIDATION METRICS
# ============================================================

metrics = {

    "phase": 9,

    "model": "XGBoost Watchdog",

    "cnn_architecture": "DeeperCNN",

    "random_seed": RANDOM_SEED,

    "training_samples": len(y_train),

    "validation_samples": len(y_validation),

    "training_failures": positive_count,

    "validation_failures": int(y_validation.sum()),

    "diagnostic_threshold": diagnostic_threshold,

    "accuracy": float(accuracy),

    "balanced_accuracy": float(balanced_accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "f2_score": float(f2),

    "roc_auc": float(roc_auc),

    "pr_auc": float(pr_auc),

    "false_positive_rate": float(false_positive_rate),

    "confusion_matrix": confusion.tolist(),

    "true_negative": int(tn),

    "false_positive": int(fp),

    "false_negative": int(fn),

    "true_positive": int(tp),

    "feature_names": FEATURE_NAMES,

    "feature_importance": feature_importance,

    "training_dataset": str(TRAIN_PATH),

    "validation_dataset": str(VALIDATION_PATH),

    "calibration_dataset_used": False,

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

print("\n" + "=" * 70)
print("PHASE 9 WATCHDOG TRAINING COMPLETED")
print("=" * 70)

print("\nGenerated files:")

print(MODEL_PATH)

print(METRICS_PATH)

print(IMPORTANCE_PATH)

print("\nValidation dataset was used only for evaluation.")

print("Calibration dataset remains untouched.")

print("Official CIFAR-10 test set was not used.")

print("\nPHASE 9 STEP 2 COMPLETED.")
