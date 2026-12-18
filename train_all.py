import argparse
import json
import os
import random

import joblib
import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import DataLoader, Dataset

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    classification_report,
    roc_curve,
    precision_recall_curve
)

from xgboost import XGBClassifier

from src.model import SmallCNN

from src.data import (
    get_datasets,
    corrupt_pil,
    CLASS_NAMES,
    tensor_transform
)

from src.monitoring import (
    build_embedding_index,
    fit_mahalanobis,
    extract_signals,
    SIGNAL_NAMES
)


# ==================================================
# 1. DATASET FOR CLEAN AND CORRUPTED IMAGES
# ==================================================

class CorruptedSubset(Dataset):

    def __init__(self, base, indices, transform, corrupt=False):
        self.base = base
        self.indices = indices
        self.transform = transform
        self.corrupt = corrupt

    def __len__(self):
        return len(self.indices) * (2 if self.corrupt else 1)

    def __getitem__(self, i):

        idx = self.indices[i % len(self.indices)]

        image = self.base.data[idx]
        label = self.base.targets[idx]

        image = Image.fromarray(image)

        # First half: clean images
        # Second half: corrupted images
        if self.corrupt and i >= len(self.indices):
            image = corrupt_pil(image)

        return self.transform(image), int(label)


# ==================================================
# 2. EXTRACT WATCHDOG FEATURES
# ==================================================

def collect_watchdog_data(
    dataset,
    indices,
    model,
    nn_index,
    mahalanobis_stats,
    device,
    batch_size
):

    eval_dataset = CorruptedSubset(
        dataset,
        indices,
        tensor_transform(),
        corrupt=True
    )

    loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    all_features = []
    all_errors = []

    print(f"Processing {len(eval_dataset)} examples...")

    for x, y in loader:

        features, mean_probs = extract_signals(
            model,
            x,
            nn_index,
            device,
            mc_passes=6,
            mahalanobis_stats=mahalanobis_stats
        )

        predictions = mean_probs.argmax(axis=1)

        errors = (
            predictions != y.numpy()
        ).astype(int)

        all_features.append(features)
        all_errors.extend(errors.tolist())

    X = np.concatenate(all_features, axis=0)

    y_error = np.asarray(all_errors)

    return X, y_error


# ==================================================
# 3. FIND OPTIMAL FAILURE-RISK THRESHOLD
# ==================================================

def find_best_threshold(y_true, risk):

    precisions, recalls, thresholds = precision_recall_curve(
        y_true,
        risk
    )

    best_threshold = 0.5
    best_f2 = -1

    for threshold in thresholds:

        predictions = (
            risk >= threshold
        ).astype(int)

        score = fbeta_score(
            y_true,
            predictions,
            beta=2,
            zero_division=0
        )

        if score > best_f2:

            best_f2 = score
            best_threshold = float(threshold)

    return best_threshold, float(best_f2)


# ==================================================
# 4. MAIN TRAINING PIPELINE
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--watchdog-samples",
        type=int,
        default=2500
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    args = parser.parse_args()

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n===================================")
    print(" SILENT FAILURE DETECTOR")
    print(" MAHALANOBIS WATCHDOG PIPELINE")
    print("===================================\n")

    print("Device:", device)

    os.makedirs("artifacts", exist_ok=True)

    # ==============================================
    # STEP 1: LOAD DATASETS
    # ==============================================

    print("\n[1/8] Loading CIFAR-10 datasets...")

    train_ds, test_ds = get_datasets()

    print("Training images:", len(train_ds))
    print("Test images:", len(test_ds))

    # ==============================================
    # STEP 2: LOAD EXISTING CNN
    # ==============================================

    print("\n[2/8] Loading trained CNN...")

    model_path = "artifacts/base_model.pt"

    if not os.path.exists(model_path):

        raise FileNotFoundError(
            "CNN model not found. "
            "Run your CNN training notebook first."
        )

    checkpoint = torch.load(
        model_path,
        map_location=device
    )

    model = SmallCNN().to(device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:

        state_dict = checkpoint["state_dict"]

    else:

        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.eval()

    # Save checkpoint in app.py-compatible format.
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "class_names": CLASS_NAMES
        },
        model_path
    )

    model.to(device)
    model.eval()

    print("Existing CNN loaded successfully!")

    # ==============================================
    # STEP 3: BUILD EMBEDDING INDEX
    # ==============================================

    print("\n[3/8] Building embedding index...")

    reference_count = min(10000, len(train_ds))

    reference_dataset = torch.utils.data.Subset(
        train_ds,
        range(reference_count)
    )

    reference_loader = DataLoader(
        reference_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    nn_index, reference_embeddings = build_embedding_index(
        model,
        reference_loader,
        device,
        max_items=reference_count
    )

    joblib.dump(
        nn_index,
        "artifacts/embedding_index.joblib"
    )

    print("Embedding index saved!")

    print(
        "Reference shape:",
        reference_embeddings.shape
    )

    # ==============================================
    # STEP 3B: FIT MAHALANOBIS REFERENCE DISTRIBUTION
    # ==============================================

    print("\nFitting Mahalanobis reference distribution...")

    mahalanobis_stats = fit_mahalanobis(
        reference_embeddings
    )

    joblib.dump(
        mahalanobis_stats,
        "artifacts/mahalanobis_stats.joblib"
    )

    print("Mahalanobis reference statistics saved!")

    # ==============================================
    # STEP 4: PREPARE WATCHDOG DATA
    # ==============================================

    print("\n[4/8] Preparing watchdog datasets...")

    n = min(
        args.watchdog_samples,
        len(test_ds)
    )

    indices = np.arange(n)

    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=7
    )

    print(
        "Watchdog training images:",
        len(train_indices)
    )

    print(
        "Watchdog validation images:",
        len(val_indices)
    )

    # ==============================================
    # STEP 5: EXTRACT MONITORING FEATURES
    # ==============================================

    print("\n[5/8] Generating watchdog training features...")

    X_train, y_train = collect_watchdog_data(
        test_ds,
        train_indices,
        model,
        nn_index,
        mahalanobis_stats,
        device,
        args.batch_size
    )

    print("\nGenerating watchdog validation features...")

    X_val, y_val = collect_watchdog_data(
        test_ds,
        val_indices,
        model,
        nn_index,
        mahalanobis_stats,
        device,
        args.batch_size
    )

    print("\nTraining feature shape:", X_train.shape)

    print("Validation feature shape:", X_val.shape)

    print("Expected monitoring features:", len(SIGNAL_NAMES))

    print("Monitoring signals:", SIGNAL_NAMES)

    if X_train.shape[1] != len(SIGNAL_NAMES):

        raise RuntimeError(
            "Training feature count does not match SIGNAL_NAMES. "
            "Check src/monitoring.py."
        )

    if X_val.shape[1] != len(SIGNAL_NAMES):

        raise RuntimeError(
            "Validation feature count does not match SIGNAL_NAMES. "
            "Check src/monitoring.py."
        )

    print(
        "Training error rate:",
        round(y_train.mean(), 4)
    )

    print(
        "Validation error rate:",
        round(y_val.mean(), 4)
    )

    if len(np.unique(y_train)) < 2:

        raise RuntimeError(
            "Training data contains only one error class."
        )

    if len(np.unique(y_val)) < 2:

        raise RuntimeError(
            "Validation data contains only one error class."
        )

    # ==============================================
    # STEP 6: TRAIN XGBOOST WATCHDOG
    # ==============================================

    print("\n[6/8] Training XGBoost watchdog...")

    watchdog = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=7,
        n_jobs=4
    )

    watchdog.fit(
        X_train,
        y_train
    )

    joblib.dump(
        watchdog,
        "artifacts/watchdog.joblib"
    )

    print("Watchdog trained and saved!")

    # ==============================================
    # STEP 7: OPTIMIZE FAILURE-RISK THRESHOLD
    # ==============================================

    print("\n===================================")
    print(" RISK THRESHOLD OPTIMIZATION")
    print("===================================")

    risk = watchdog.predict_proba(X_val)[:, 1]

    best_threshold, best_f2 = find_best_threshold(
        y_val,
        risk
    )

    print("\nOriginal threshold: 0.50")

    print(
        "Optimized threshold:",
        round(best_threshold, 4)
    )

    print(
        "Best F2-score:",
        round(best_f2, 4)
    )

    predicted_errors = (
        risk >= best_threshold
    ).astype(int)

    # ==============================================
    # STEP 8: CALIBRATE OOD THRESHOLDS
    # ==============================================

    print("\n===================================")
    print(" OOD THRESHOLD CALIBRATION")
    print("===================================")

    # collect_watchdog_data stores:
    # First: clean examples
    # Second: corrupted examples

    clean_validation_features = X_val[
        :len(val_indices)
    ]

    # ----------------------------------------------
    # NEAREST-NEIGHBOUR OOD THRESHOLD
    # ----------------------------------------------

    distance_index = SIGNAL_NAMES.index(
        "embedding_distance"
    )

    clean_distances = clean_validation_features[
        :,
        distance_index
    ]

    ood_threshold = float(
        np.percentile(clean_distances, 99)
    )

    print(
        "\nNearest-neighbour OOD threshold:",
        round(ood_threshold, 5)
    )

    print(
        "Clean examples above NN threshold:",
        int(np.sum(clean_distances > ood_threshold)),
        "/",
        len(clean_distances)
    )

    # ----------------------------------------------
    # MAHALANOBIS OOD THRESHOLD
    # ----------------------------------------------

    mahalanobis_index = SIGNAL_NAMES.index(
        "mahalanobis_distance"
    )

    clean_mahalanobis_distances = clean_validation_features[
        :,
        mahalanobis_index
    ]

    mahalanobis_ood_threshold = float(
        np.percentile(
            clean_mahalanobis_distances,
            99
        )
    )

    print(
        "\nMahalanobis OOD threshold:",
        round(mahalanobis_ood_threshold, 5)
    )

    print(
        "Clean examples above Mahalanobis threshold:",
        int(
            np.sum(
                clean_mahalanobis_distances
                > mahalanobis_ood_threshold
            )
        ),
        "/",
        len(clean_mahalanobis_distances)
    )

    # ----------------------------------------------
    # SAVE THRESHOLD CONFIGURATION
    # ----------------------------------------------

    threshold_config = {

        "failure_risk_threshold": best_threshold,

        "ood_distance_threshold": ood_threshold,

        "mahalanobis_ood_threshold": mahalanobis_ood_threshold,

        "ood_percentile": 99,

        "threshold_method": (
            "F2 optimization on watchdog validation data"
        ),

        "ood_method": (
            "99th percentile of clean CIFAR-10 "
            "validation embedding distances"
        ),

        "mahalanobis_method": (
            "99th percentile of clean CIFAR-10 "
            "validation Mahalanobis distances"
        )

    }

    with open(
        "artifacts/thresholds.json",
        "w"
    ) as f:

        json.dump(
            threshold_config,
            f,
            indent=4
        )

    print("\nThreshold configuration saved!")

    # ==============================================
    # FEATURE IMPORTANCE
    # ==============================================

    print("\n===================================")
    print(" FEATURE IMPORTANCE")
    print("===================================")

    importances = watchdog.feature_importances_

    feature_importance = dict(
        zip(SIGNAL_NAMES, importances)
    )

    sorted_importance = sorted(
        feature_importance.items(),
        key=lambda x: x[1],
        reverse=True
    )

    for rank, (name, importance) in enumerate(
        sorted_importance,
        start=1
    ):

        print(
            f"{rank}. {name}: {importance:.4f}"
        )

    plt.figure(figsize=(9, 5))

    plt.barh(
        [x[0] for x in sorted_importance][::-1],
        [x[1] for x in sorted_importance][::-1]
    )

    plt.xlabel("Feature Importance")

    plt.ylabel("Monitoring Signal")

    plt.title(
        "XGBoost Watchdog - Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        "artifacts/feature_importance.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # ==============================================
    # EVALUATION
    # ==============================================

    print("\n===================================")
    print(" WATCHDOG EVALUATION")
    print("===================================")

    cm = confusion_matrix(
        y_val,
        predicted_errors,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(
        y_val,
        predicted_errors
    )

    precision = precision_score(
        y_val,
        predicted_errors,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predicted_errors,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predicted_errors,
        zero_division=0
    )

    auc = roc_auc_score(
        y_val,
        risk
    )

    ap = average_precision_score(
        y_val,
        risk
    )

    report = classification_report(
        y_val,
        predicted_errors,
        labels=[0, 1],
        target_names=[
            "Correct Prediction",
            "Incorrect Prediction"
        ],
        zero_division=0
    )

    print("\nAccuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("F1-score:", round(f1, 4))

    print("F2-score:", round(best_f2, 4))

    print("ROC-AUC:", round(auc, 4))

    print("Average Precision:", round(ap, 4))

    print("\nOptimized Confusion Matrix:")

    print(cm)

    print("\nTrue Negatives:", tn)

    print("False Positives:", fp)

    print("False Negatives:", fn)

    print("True Positives:", tp)

    print("\nClassification Report:")

    print(report)

    # ==============================================
    # SAVE METRICS
    # ==============================================

    metrics = {

        "watchdog_validation_accuracy": float(accuracy),

        "watchdog_validation_precision": float(precision),

        "watchdog_validation_recall": float(recall),

        "watchdog_validation_f1_score": float(f1),

        "watchdog_validation_f2_score": float(best_f2),

        "watchdog_validation_auroc": float(auc),

        "watchdog_validation_average_precision": float(ap),

        "optimized_failure_threshold": float(best_threshold),

        "ood_distance_threshold": float(ood_threshold),

        "mahalanobis_ood_threshold": float(
            mahalanobis_ood_threshold
        ),

        "confusion_matrix": cm.tolist(),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "true_positives": int(tp),

        "classification_report": report,

        "feature_importance": {
            name: float(value)
            for name, value in sorted_importance
        },

        "monitoring_signals": SIGNAL_NAMES,

        "training_error_rate": float(y_train.mean()),

        "validation_error_rate": float(y_val.mean()),

        "note": (
            "Failure threshold selected using watchdog "
            "validation data. Both OOD thresholds are "
            "calibrated using clean CIFAR-10 validation "
            "distances. External OOD performance requires "
            "separate testing. The CIFAR-10 test set was "
            "used for watchdog development. Metrics may "
            "be optimistic because threshold selection "
            "and evaluation use the same validation set."
        )
    }

    with open(
        "artifacts/metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print("\nMetrics saved!")

    # ==============================================
    # ROC CURVE
    # ==============================================

    fpr, tpr, thresholds = roc_curve(
        y_val,
        risk
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"Watchdog (AUC = {auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title(
        "Silent Failure Detector - ROC Curve"
    )

    plt.legend()

    plt.grid(True)

    plt.savefig(
        "artifacts/watchdog_roc_curve.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    # ==============================================
    # FINAL OUTPUT
    # ==============================================

    print("\n===================================")
    print(" ALL TASKS COMPLETED")
    print("===================================")

    print("\nGenerated files:")

    print("1. artifacts/base_model.pt")

    print("2. artifacts/watchdog.joblib")

    print("3. artifacts/embedding_index.joblib")

    print("4. artifacts/mahalanobis_stats.joblib")

    print("5. artifacts/metrics.json")

    print("6. artifacts/watchdog_roc_curve.png")

    print("7. artifacts/feature_importance.png")

    print("8. artifacts/thresholds.json")

    print("\nTo launch the dashboard, run:")

    print("streamlit run app.py")


if __name__ == "__main__":

    main()
