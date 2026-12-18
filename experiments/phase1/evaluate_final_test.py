import sys
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import datasets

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
    classification_report,
)

# ------------------------------------------------------------
# PROJECT PATH
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import SmallCNN
from src.data import tensor_transform
from src.monitoring import extract_signals


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

SEED = 42
BATCH_SIZE = 64
MC_PASSES = 8

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase1"
DATA_DIR = PROJECT_ROOT / "data"

MODEL_PATH = ARTIFACT_DIR / "base_model_phase1.pt"
WATCHDOG_PATH = ARTIFACT_DIR / "watchdog_phase1.joblib"

NN_PATH = ARTIFACT_DIR / "embedding_index_phase1.joblib"
MAHALANOBIS_PATH = ARTIFACT_DIR / "mahalanobis_stats_phase1.joblib"

THRESHOLD_PATH = ARTIFACT_DIR / "watchdog_threshold_phase1.json"

METRICS_PATH = ARTIFACT_DIR / "final_test_metrics_phase1.json"
PREDICTIONS_PATH = ARTIFACT_DIR / "final_test_predictions_phase1.npz"


# ------------------------------------------------------------
# REPRODUCIBILITY
# ------------------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("PHASE 1 - INDEPENDENT FINAL TEST EVALUATION")
    print("=" * 70)

    set_seed(SEED)

    device = torch.device("cpu")

    print(f"\nDevice: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"MC Dropout passes: {MC_PASSES}")

    # --------------------------------------------------------
    # Check required files
    # --------------------------------------------------------

    required_files = [
        MODEL_PATH,
        WATCHDOG_PATH,
        NN_PATH,
        MAHALANOBIS_PATH,
        THRESHOLD_PATH,
    ]

    for path in required_files:

        if not path.exists():
            raise FileNotFoundError(
                f"Required artifact not found: {path}"
            )

    # --------------------------------------------------------
    # Load fixed threshold
    # --------------------------------------------------------

    print("\nLoading previously selected watchdog threshold...")

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
        threshold_info = json.load(file)

    threshold = float(threshold_info["threshold"])

    print(f"Fixed threshold: {threshold:.6f}")

    # --------------------------------------------------------
    # Load model and monitoring artifacts
    # --------------------------------------------------------

    print("\nLoading Phase 1 CNN...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model = SmallCNN(num_classes=10).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("CNN loaded successfully.")

    print("\nLoading XGBoost watchdog...")

    watchdog = joblib.load(WATCHDOG_PATH)

    print("Watchdog loaded successfully.")

    print("\nLoading embedding reference and Mahalanobis statistics...")

    nn_index = joblib.load(NN_PATH)
    mahalanobis_stats = joblib.load(MAHALANOBIS_PATH)

    print("Monitoring artifacts loaded successfully.")

    # --------------------------------------------------------
    # Load official CIFAR-10 test set
    # --------------------------------------------------------

    print("\nLoading official CIFAR-10 test set...")

    test_dataset = datasets.CIFAR10(
        root=str(DATA_DIR),
        train=False,
        download=True,
        transform=tensor_transform(),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"Official test samples: {len(test_dataset)}")

    if len(test_dataset) != 10000:
        raise ValueError(
            "Expected 10,000 official CIFAR-10 test samples."
        )

    # --------------------------------------------------------
    # Evaluation storage
    # --------------------------------------------------------

    deterministic_predictions = []
    mc_predictions = []
    true_labels_all = []

    all_features = []
    all_probabilities = []

    deterministic_loss_sum = 0.0

    # --------------------------------------------------------
    # Evaluate test set
    # --------------------------------------------------------

    print("\nEvaluating official test set...")
    print("This may take several minutes on CPU.")

    processed = 0

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        # ----------------------------------------------------
        # Standard deterministic CNN prediction
        # ----------------------------------------------------

        model.eval()

        with torch.no_grad():

            logits = model(images)

            loss = F.cross_entropy(
                logits,
                labels,
                reduction="sum"
            )

            deterministic_loss_sum += loss.item()

            deterministic_preds = logits.argmax(dim=1)

        # ----------------------------------------------------
        # Generate six monitoring signals and MC probabilities
        # ----------------------------------------------------

        features, mean_probabilities = extract_signals(
            model=model,
            x=images,
            nn_index=nn_index,
            device=device,
            mc_passes=MC_PASSES,
            mahalanobis_stats=mahalanobis_stats,
        )

        mc_preds = np.argmax(mean_probabilities, axis=1)

        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        deterministic_predictions.extend(
            deterministic_preds.cpu().numpy().tolist()
        )

        mc_predictions.extend(mc_preds.tolist())

        true_labels_all.extend(
            labels.cpu().numpy().tolist()
        )

        all_features.append(features)

        all_probabilities.append(mean_probabilities)

        processed += len(labels)

        if processed % 1000 == 0 or processed == len(test_dataset):

            print(
                f"Processed {processed}/{len(test_dataset)} images..."
            )

    # --------------------------------------------------------
    # Convert results to arrays
    # --------------------------------------------------------

    y_true = np.asarray(true_labels_all, dtype=np.int64)

    cnn_predictions = np.asarray(
        deterministic_predictions,
        dtype=np.int64
    )

    mc_predictions = np.asarray(
        mc_predictions,
        dtype=np.int64
    )

    X_test = np.concatenate(all_features, axis=0)

    probabilities = np.concatenate(
        all_probabilities,
        axis=0
    )

    if X_test.shape[1] != 6:
        raise ValueError(
            f"Expected 6 monitoring features, got {X_test.shape[1]}"
        )

    # --------------------------------------------------------
    # CNN metrics
    # --------------------------------------------------------

    print("\nCalculating CNN metrics...")

    cnn_accuracy = accuracy_score(
        y_true,
        cnn_predictions
    )

    cnn_loss = deterministic_loss_sum / len(y_true)

    cnn_confusion = confusion_matrix(
        y_true,
        cnn_predictions,
        labels=list(range(10))
    )

    mc_accuracy = accuracy_score(
        y_true,
        mc_predictions
    )

    # --------------------------------------------------------
    # Watchdog predictions
    # --------------------------------------------------------

    print("Generating watchdog failure-risk scores...")

    watchdog_probabilities = watchdog.predict_proba(X_test)

    class_labels = list(watchdog.classes_)

    if 1 not in class_labels:
        raise ValueError(
            "Watchdog model does not contain failure class 1."
        )

    failure_column = class_labels.index(1)

    risk_scores = watchdog_probabilities[:, failure_column]

    # A failure means the MC-dropout prediction is incorrect.
    y_failure = (
        mc_predictions != y_true
    ).astype(np.int64)

    watchdog_predictions = (
        risk_scores >= threshold
    ).astype(np.int64)

    # --------------------------------------------------------
    # Watchdog metrics
    # --------------------------------------------------------

    print("Calculating watchdog metrics...")

    watchdog_accuracy = accuracy_score(
        y_failure,
        watchdog_predictions
    )

    watchdog_balanced_accuracy = balanced_accuracy_score(
        y_failure,
        watchdog_predictions
    )

    watchdog_precision = precision_score(
        y_failure,
        watchdog_predictions,
        zero_division=0
    )

    watchdog_recall = recall_score(
        y_failure,
        watchdog_predictions,
        zero_division=0
    )

    watchdog_f1 = f1_score(
        y_failure,
        watchdog_predictions,
        zero_division=0
    )

    watchdog_f2 = fbeta_score(
        y_failure,
        watchdog_predictions,
        beta=2,
        zero_division=0
    )

    watchdog_roc_auc = roc_auc_score(
        y_failure,
        risk_scores
    )

    watchdog_pr_auc = average_precision_score(
        y_failure,
        risk_scores
    )

    watchdog_confusion = confusion_matrix(
        y_failure,
        watchdog_predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = watchdog_confusion.ravel()

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_failure,
        watchdog_predictions,
        labels=[0, 1],
        target_names=[
            "Correct CNN prediction",
            "Incorrect CNN prediction",
        ],
        output_dict=True,
        zero_division=0,
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics = {

        "evaluation_type": "independent official CIFAR-10 test",

        "test_samples": int(len(y_true)),

        "test_set_used_for_training_or_tuning": False,

        "random_seed": SEED,

        "mc_dropout_passes": MC_PASSES,

        "watchdog_threshold": threshold,

        "cnn": {
            "deterministic_accuracy": float(cnn_accuracy),
            "deterministic_loss": float(cnn_loss),
            "mc_dropout_mean_prediction_accuracy": float(mc_accuracy),
            "deterministic_confusion_matrix": cnn_confusion.tolist(),
        },

        "watchdog": {
            "accuracy": float(watchdog_accuracy),
            "balanced_accuracy": float(watchdog_balanced_accuracy),
            "precision": float(watchdog_precision),
            "recall": float(watchdog_recall),
            "f1_score": float(watchdog_f1),
            "f2_score": float(watchdog_f2),
            "roc_auc": float(watchdog_roc_auc),
            "pr_auc_average_precision": float(watchdog_pr_auc),
            "confusion_matrix": watchdog_confusion.tolist(),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
            "classification_report": report,
        },

        "failure_definition": (
            "An incorrect MC-dropout mean-probability CNN prediction."
        ),

        "important_note": (
            "The watchdog threshold was selected using a separate "
            "threshold-calibration partition and was not changed "
            "using the official test set."
        ),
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

    # --------------------------------------------------------
    # Save per-image predictions
    # --------------------------------------------------------

    np.savez_compressed(
        PREDICTIONS_PATH,

        true_labels=y_true,

        cnn_deterministic_predictions=cnn_predictions,

        cnn_mc_predictions=mc_predictions,

        failure_labels=y_failure,

        watchdog_predictions=watchdog_predictions,

        watchdog_risk_scores=risk_scores,

        monitoring_features=X_test,

        cnn_mc_probabilities=probabilities,

        watchdog_threshold=np.asarray(threshold),
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL CNN TEST RESULTS")
    print("=" * 70)

    print(f"Test samples:                 {len(y_true)}")
    print(f"Deterministic CNN accuracy:   {cnn_accuracy:.4f}")
    print(f"Deterministic CNN loss:       {cnn_loss:.4f}")
    print(f"MC mean prediction accuracy:  {mc_accuracy:.4f}")

    print("\n" + "=" * 70)
    print("FINAL WATCHDOG TEST RESULTS")
    print("=" * 70)

    print(f"Fixed threshold:       {threshold:.6f}")
    print(f"Accuracy:              {watchdog_accuracy:.4f}")
    print(f"Balanced Accuracy:     {watchdog_balanced_accuracy:.4f}")
    print(f"Precision:             {watchdog_precision:.4f}")
    print(f"Recall:                {watchdog_recall:.4f}")
    print(f"F1 Score:              {watchdog_f1:.4f}")
    print(f"F2 Score:              {watchdog_f2:.4f}")
    print(f"ROC-AUC:               {watchdog_roc_auc:.4f}")
    print(f"PR-AUC:                {watchdog_pr_auc:.4f}")

    print("\nWatchdog confusion matrix:")
    print(watchdog_confusion)

    print("\nFailure detection details:")
    print(f"Correctly identified failures: {tp}")
    print(f"Missed failures:              {fn}")
    print(f"False alarms:                 {fp}")
    print(f"Correctly identified safe:    {tn}")

    print("\nSaved files:")
    print(METRICS_PATH)
    print(PREDICTIONS_PATH)

    print("\n" + "=" * 70)
    print("INDEPENDENT FINAL TEST EVALUATION COMPLETED")
    print("=" * 70)

    print(
        "\nDo not use these test results to tune the model or threshold. "
        "The official test set is now our final independent benchmark."
    )


if __name__ == "__main__":
    main()