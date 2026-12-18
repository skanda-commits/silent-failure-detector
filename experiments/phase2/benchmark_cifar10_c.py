import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import SmallCNN
from src.monitoring import extract_signals, SIGNAL_NAMES


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "cifar10_c"
    / "extracted"
    / "CIFAR-10-C"
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase1"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "phase2"

MODEL_PATH = ARTIFACT_DIR / "base_model_phase1.pt"
WATCHDOG_PATH = ARTIFACT_DIR / "watchdog_phase1.joblib"
NN_PATH = ARTIFACT_DIR / "embedding_index_phase1.joblib"
MAHALANOBIS_PATH = ARTIFACT_DIR / "mahalanobis_stats_phase1.joblib"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

FAILURE_THRESHOLD = 0.228048

MC_PASSES = 8
BATCH_SIZE = 128

PILOT_CORRUPTION = "gaussian_noise"
PILOT_SEVERITY = 1
PILOT_SAMPLES = 1000

CORRUPTIONS = [
    "brightness",
    "contrast",
    "defocus_blur",
    "elastic_transform",
    "fog",
    "frost",
    "gaussian_blur",
    "gaussian_noise",
    "glass_blur",
    "impulse_noise",
    "jpeg_compression",
    "motion_blur",
    "pixelate",
    "saturate",
    "shot_noise",
    "snow",
    "spatter",
    "speckle_noise",
    "zoom_blur",
]

DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# REPRODUCIBILITY
# ---------------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------
# LOAD MODEL AND MONITORING ARTIFACTS
# ---------------------------------------------------------

def load_nearest_neighbor_index(path):
    obj = joblib.load(path)

    if hasattr(obj, "kneighbors"):
        return obj

    if isinstance(obj, dict):
        for key in ["nn_index", "index", "embedding_index"]:
            candidate = obj.get(key)

            if hasattr(candidate, "kneighbors"):
                return candidate

    if isinstance(obj, (tuple, list)):
        for candidate in obj:
            if hasattr(candidate, "kneighbors"):
                return candidate

    raise TypeError(
        "Could not locate a NearestNeighbors index "
        "inside embedding_index_phase1.joblib"
    )


def load_artifacts():
    required_paths = [
        MODEL_PATH,
        WATCHDOG_PATH,
        NN_PATH,
        MAHALANOBIS_PATH,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Required Phase 1 artifact not found: {path}"
            )

    print("\nLoading Phase 1 CNN...")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

    model = SmallCNN(num_classes=10)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print("CNN loaded successfully.")

    print("\nLoading watchdog...")
    watchdog = joblib.load(WATCHDOG_PATH)
    print("Watchdog loaded successfully.")

    print("\nLoading nearest-neighbor index...")
    nn_index = load_nearest_neighbor_index(NN_PATH)
    print("Nearest-neighbor index loaded successfully.")

    print("\nLoading Mahalanobis statistics...")
    mahalanobis_stats = joblib.load(MAHALANOBIS_PATH)
    print("Mahalanobis statistics loaded successfully.")

    return model, watchdog, nn_index, mahalanobis_stats


# ---------------------------------------------------------
# PREPROCESS CIFAR-10-C IMAGES
# ---------------------------------------------------------

def preprocess_images(images):
    """
    Convert NHWC uint8 images into normalized NCHW tensors.
    """

    image_array = np.array(images, copy=True)

    tensor = torch.from_numpy(image_array)
    tensor = tensor.permute(0, 3, 1, 2)
    tensor = tensor.float() / 255.0

    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)

    tensor = (tensor - mean) / std

    return tensor.to(DEVICE)


# ---------------------------------------------------------
# METRICS
# ---------------------------------------------------------

def calculate_metrics(
    labels,
    deterministic_predictions,
    mc_predictions,
    risk_scores,
):
    """
    Failure label:
    1 = MC mean-probability prediction is incorrect.
    0 = MC mean-probability prediction is correct.
    """

    failure_labels = (
        mc_predictions != labels
    ).astype(np.int64)

    failure_predictions = (
        risk_scores >= FAILURE_THRESHOLD
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        failure_labels,
        failure_predictions,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "cnn_deterministic_accuracy": float(
            accuracy_score(labels, deterministic_predictions)
        ),
        "cnn_mc_accuracy": float(
            accuracy_score(labels, mc_predictions)
        ),
        "watchdog_accuracy": float(
            accuracy_score(failure_labels, failure_predictions)
        ),
        "watchdog_balanced_accuracy": float(
            balanced_accuracy_score(
                failure_labels,
                failure_predictions,
            )
        ),
        "watchdog_precision": float(
            precision_score(
                failure_labels,
                failure_predictions,
                zero_division=0,
            )
        ),
        "watchdog_recall": float(
            recall_score(
                failure_labels,
                failure_predictions,
                zero_division=0,
            )
        ),
        "watchdog_f1": float(
            f1_score(
                failure_labels,
                failure_predictions,
                zero_division=0,
            )
        ),
        "watchdog_f2": float(
            fbeta_score(
                failure_labels,
                failure_predictions,
                beta=2,
                zero_division=0,
            )
        ),
        "watchdog_roc_auc": float(
            roc_auc_score(failure_labels, risk_scores)
        ),
        "watchdog_average_precision": float(
            average_precision_score(failure_labels, risk_scores)
        ),
        "false_positive_rate": float(
            fp / (fp + tn) if (fp + tn) else 0.0
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "failure_threshold": FAILURE_THRESHOLD,
        "samples": int(len(labels)),
    }

    return metrics


# ---------------------------------------------------------
# EVALUATE ONE CORRUPTION AND SEVERITY
# ---------------------------------------------------------

def evaluate_group(
    model,
    watchdog,
    nn_index,
    mahalanobis_stats,
    corruption,
    severity,
    max_samples=None,
):
    file_path = DATA_DIR / f"{corruption}.npy"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    print("\n" + "=" * 65)
    print(f"Corruption: {corruption}")
    print(f"Severity:   {severity}")
    print("=" * 65)

    images = np.load(file_path, mmap_mode="r")
    labels_all = np.load(DATA_DIR / "labels.npy", mmap_mode="r")

    start = (severity - 1) * 10000
    end = severity * 10000

    if max_samples is not None:
        end = min(start + max_samples, end)

    images = images[start:end]
    labels = np.asarray(labels_all[start:end], dtype=np.int64)

    sample_count = len(labels)

    deterministic_predictions = []
    mc_predictions = []
    risk_scores = []

    started = time.time()

    for batch_start in range(0, sample_count, BATCH_SIZE):
        batch_end = min(
            batch_start + BATCH_SIZE,
            sample_count,
        )

        batch_images = preprocess_images(
            images[batch_start:batch_end]
        )

        batch_labels = labels[batch_start:batch_end]

        # One deterministic CNN forward pass.
        model.eval()

        with torch.no_grad():
            deterministic_logits = model(batch_images)
            deterministic_preds = (
                deterministic_logits.argmax(dim=1)
                .cpu()
                .numpy()
            )

        # Six monitoring features and MC mean probabilities.
        features, mean_probabilities = extract_signals(
            model=model,
            x=batch_images,
            nn_index=nn_index,
            device=DEVICE,
            mc_passes=MC_PASSES,
            mahalanobis_stats=mahalanobis_stats,
        )

        batch_mc_predictions = mean_probabilities.argmax(axis=1)

        batch_risk = watchdog.predict_proba(features)[:, 1]

        deterministic_predictions.extend(
            deterministic_preds.tolist()
        )

        mc_predictions.extend(
            batch_mc_predictions.tolist()
        )

        risk_scores.extend(batch_risk.tolist())

        processed = batch_end

        if processed % 512 == 0 or processed == sample_count:
            elapsed = time.time() - started

            print(
                f"Processed {processed}/{sample_count} "
                f"images | elapsed: {elapsed:.1f}s"
            )

    deterministic_predictions = np.asarray(
        deterministic_predictions,
        dtype=np.int64,
    )

    mc_predictions = np.asarray(
        mc_predictions,
        dtype=np.int64,
    )

    risk_scores = np.asarray(
        risk_scores,
        dtype=np.float64,
    )

    metrics = calculate_metrics(
        labels,
        deterministic_predictions,
        mc_predictions,
        risk_scores,
    )

    metrics["corruption"] = corruption
    metrics["severity"] = severity
    metrics["runtime_seconds"] = round(
        time.time() - started, 2
    )

    print("\nRESULTS")
    print("-" * 50)
    print(
        f"CNN deterministic accuracy: "
        f"{metrics['cnn_deterministic_accuracy']:.4f}"
    )
    print(
        f"CNN MC accuracy:             "
        f"{metrics['cnn_mc_accuracy']:.4f}"
    )
    print(
        f"Watchdog precision:          "
        f"{metrics['watchdog_precision']:.4f}"
    )
    print(
        f"Watchdog recall:             "
        f"{metrics['watchdog_recall']:.4f}"
    )
    print(
        f"Watchdog F1:                 "
        f"{metrics['watchdog_f1']:.4f}"
    )
    print(
        f"Watchdog ROC-AUC:            "
        f"{metrics['watchdog_roc_auc']:.4f}"
    )
    print(
        f"Runtime:                     "
        f"{metrics['runtime_seconds']:.2f} seconds"
    )

    return metrics


# ---------------------------------------------------------
# SAVE RESULTS
# ---------------------------------------------------------

def save_results(results, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUTPUT_DIR / filename

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nJSON results saved: {json_path}")

    csv_path = json_path.with_suffix(".csv")

    if results:
        fieldnames = list(results[0].keys())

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
            writer.writerows(results)

        print(f"CSV results saved:  {csv_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10-C robustness benchmark"
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Evaluate all 19 corruptions and 5 severities.",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(42)
    torch.set_num_threads(4)

    print("=" * 65)
    print("SILENT FAILURE DETECTOR")
    print("CIFAR-10-C ROBUSTNESS BENCHMARK")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"MC dropout passes: {MC_PASSES}")
    print(f"Fixed watchdog threshold: {FAILURE_THRESHOLD}")

    model, watchdog, nn_index, mahalanobis_stats = load_artifacts()

    # Verify the feature order used by the watchdog.
    train_data_path = ARTIFACT_DIR / "watchdog_train_data.npz"

    with np.load(train_data_path, allow_pickle=True) as data:
        training_feature_names = [
            str(name) for name in data["feature_names"].tolist()
        ]

    if training_feature_names != SIGNAL_NAMES:
        raise ValueError(
            "Monitoring feature order does not match "
            "the Phase 1 watchdog training data."
        )

    print("\nMonitoring feature order verified:")
    print(training_feature_names)

    if not args.full:
        print("\nRUNNING PILOT BENCHMARK")
        print(
            f"Corruption: {PILOT_CORRUPTION}, "
            f"severity: {PILOT_SEVERITY}, "
            f"samples: {PILOT_SAMPLES}"
        )

        result = evaluate_group(
            model,
            watchdog,
            nn_index,
            mahalanobis_stats,
            PILOT_CORRUPTION,
            PILOT_SEVERITY,
            max_samples=PILOT_SAMPLES,
        )

        save_results(
            [result],
            "cifar10_c_pilot_results.json",
        )

        print("\nPILOT COMPLETE")
        print(
            "Use the measured runtime to estimate the "
            "full benchmark duration."
        )

    else:
        print("\nRUNNING FULL BENCHMARK")
        print("19 corruption types x 5 severity levels.")
        print("Total groups: 95")
        print("Total images: 950,000")

        results = []

        for corruption in CORRUPTIONS:
            for severity in range(1, 6):
                result = evaluate_group(
                    model,
                    watchdog,
                    nn_index,
                    mahalanobis_stats,
                    corruption,
                    severity,
                    max_samples=None,
                )

                results.append(result)

                # Save after every group so progress is preserved.
                save_results(
                    results,
                    "cifar10_c_full_results.json",
                )

        print("\nFULL CIFAR-10-C BENCHMARK COMPLETE")

    print("\nAll benchmark processing finished.")


if __name__ == "__main__":
    main()