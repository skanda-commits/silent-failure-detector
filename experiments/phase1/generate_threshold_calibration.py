import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import SmallCNN

from src.monitoring import (
    extract_signals,
    SIGNAL_NAMES
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 64
MC_PASSES = 8

ARTIFACT_DIR = PROJECT_ROOT / "artifacts/phase1"

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_PATH = ARTIFACT_DIR / "split_manifest.json"

MODEL_PATH = ARTIFACT_DIR / "base_model_phase1.pt"

INDEX_PATH = ARTIFACT_DIR / "embedding_index_phase1.joblib"

MAHALANOBIS_PATH = (
    ARTIFACT_DIR / "mahalanobis_stats_phase1.joblib"
)

OUTPUT_PATH = (
    ARTIFACT_DIR / "threshold_calibration_data.npz"
)

METADATA_PATH = (
    ARTIFACT_DIR / "threshold_calibration_metadata.json"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)

CIFAR_STD = (0.2470, 0.2435, 0.2616)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# INITIAL INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("PHASE 1 - THRESHOLD CALIBRATION DATA GENERATION")
print("=" * 70)

print("Device:", DEVICE)
print("Random seed:", SEED)
print("MC Dropout passes:", MC_PASSES)


# ============================================================
# VERIFY REQUIRED FILES
# ============================================================

required_files = [
    MANIFEST_PATH,
    MODEL_PATH,
    INDEX_PATH,
    MAHALANOBIS_PATH
]

for path in required_files:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# ============================================================
# LOAD SPLIT MANIFEST
# ============================================================

print("\nLoading split manifest...")

with open(
    MANIFEST_PATH,
    "r",
    encoding="utf-8"
) as file:

    manifest = json.load(file)

calibration_indices = manifest["splits"][
    "threshold_calibration"
]

print(
    "Calibration samples:",
    len(calibration_indices)
)


# ============================================================
# LOAD CIFAR-10
# ============================================================

print("\nLoading CIFAR-10...")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        CIFAR_MEAN,
        CIFAR_STD
    )
])

dataset = datasets.CIFAR10(
    root=str(DATA_ROOT),
    train=True,
    download=False,
    transform=transform
)

assert len(dataset) == 50000

calibration_dataset = Subset(
    dataset,
    calibration_indices
)

calibration_loader = DataLoader(
    calibration_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# LOAD CNN
# ============================================================

print("\nLoading Phase 1 CNN...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model = SmallCNN(
    num_classes=10
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("CNN loaded successfully.")


# ============================================================
# LOAD REFERENCE ARTIFACTS
# ============================================================

print("\nLoading embedding reference artifacts...")

nn_index = joblib.load(
    INDEX_PATH
)

mahalanobis_stats = joblib.load(
    MAHALANOBIS_PATH
)

print("Reference artifacts loaded successfully.")


# ============================================================
# GENERATE CALIBRATION FEATURES
# ============================================================

print("\nGenerating calibration features...")

feature_chunks = []
failure_chunks = []
prediction_chunks = []
true_label_chunks = []
probability_chunks = []

total_samples = 0

for batch_number, (images, true_labels) in enumerate(
    calibration_loader
):

    true_labels_np = true_labels.numpy()

    features, mean_probabilities = extract_signals(
        model=model,
        x=images,
        nn_index=nn_index,
        device=DEVICE,
        mc_passes=MC_PASSES,
        mahalanobis_stats=mahalanobis_stats
    )

    predictions = np.argmax(
        mean_probabilities,
        axis=1
    )

    failures = (
        predictions != true_labels_np
    ).astype(np.int64)

    feature_chunks.append(features)

    failure_chunks.append(failures)

    prediction_chunks.append(predictions)

    true_label_chunks.append(true_labels_np)

    probability_chunks.append(mean_probabilities)

    total_samples += len(images)

    if (batch_number + 1) % 5 == 0:

        print(
            f"Processed {total_samples} samples..."
        )


# ============================================================
# COMBINE RESULTS
# ============================================================

X = np.concatenate(
    feature_chunks,
    axis=0
)

y_failure = np.concatenate(
    failure_chunks,
    axis=0
)

predictions = np.concatenate(
    prediction_chunks,
    axis=0
)

true_labels = np.concatenate(
    true_label_chunks,
    axis=0
)

probabilities = np.concatenate(
    probability_chunks,
    axis=0
)


# ============================================================
# VERIFY DATA
# ============================================================

assert X.shape == (
    len(calibration_indices),
    len(SIGNAL_NAMES)
)

assert len(y_failure) == len(calibration_indices)

assert np.isfinite(X).all()

assert np.isfinite(probabilities).all()

assert np.array_equal(
    y_failure,
    (predictions != true_labels).astype(np.int64)
)

assert np.array_equal(
    np.sort(calibration_indices),
    np.sort(np.asarray(calibration_indices))
)


# ============================================================
# DISPLAY DISTRIBUTION
# ============================================================

failures = int(y_failure.sum())

correct = len(y_failure) - failures

failure_rate = (
    100.0 * failures / len(y_failure)
)

print("\n" + "=" * 70)
print("CALIBRATION DATA SUMMARY")
print("=" * 70)

print("Total samples:", len(y_failure))

print("Correct predictions:", correct)

print("Incorrect predictions:", failures)

print(
    f"Failure rate: {failure_rate:.2f}%"
)

print("Feature shape:", X.shape)


# ============================================================
# SAVE CALIBRATION DATA
# ============================================================

np.savez_compressed(
    OUTPUT_PATH,

    X=X,

    y_failure=y_failure,

    predictions=predictions,

    true_labels=true_labels,

    probabilities=probabilities,

    feature_names=np.asarray(SIGNAL_NAMES),

    sample_indices=np.asarray(calibration_indices)
)

print("\nCalibration dataset saved:")
print(OUTPUT_PATH)


# ============================================================
# SAVE METADATA
# ============================================================

metadata = {

    "experiment": "Phase 1 threshold calibration data",

    "random_seed": SEED,

    "samples": len(y_failure),

    "correct_predictions": correct,

    "incorrect_predictions": failures,

    "failure_rate_percent": failure_rate,

    "features": SIGNAL_NAMES,

    "mc_dropout_passes": MC_PASSES,

    "cnn_checkpoint": str(MODEL_PATH),

    "official_test_set_used": False

}

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("THRESHOLD CALIBRATION DATA GENERATION COMPLETED")
print("=" * 70)

print("\nGenerated files:")

print(OUTPUT_PATH)

print(METADATA_PATH)

print("\nThe watchdog model was not retrained.")

print("The official CIFAR-10 test set remains untouched.")

print("\nPhase 1 calibration data generation finished.")
