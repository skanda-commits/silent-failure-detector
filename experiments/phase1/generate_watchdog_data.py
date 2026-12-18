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
# PROJECT IMPORT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import SmallCNN

from src.monitoring import (
    build_embedding_index,
    fit_mahalanobis,
    extract_signals,
    SIGNAL_NAMES
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 64

MC_PASSES = 8

DATA_ROOT = PROJECT_ROOT / "data"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts/phase1"

MANIFEST_PATH = ARTIFACT_DIR / "split_manifest.json"

MODEL_PATH = ARTIFACT_DIR / "base_model_phase1.pt"

REFERENCE_INDEX_PATH = (
    ARTIFACT_DIR / "embedding_index_phase1.joblib"
)

MAHALANOBIS_PATH = (
    ARTIFACT_DIR / "mahalanobis_stats_phase1.joblib"
)

REFERENCE_INFO_PATH = (
    ARTIFACT_DIR / "reference_info_phase1.json"
)

TRAIN_OUTPUT_PATH = (
    ARTIFACT_DIR / "watchdog_train_data.npz"
)

VALIDATION_OUTPUT_PATH = (
    ARTIFACT_DIR / "watchdog_validation_data.npz"
)

METADATA_PATH = (
    ARTIFACT_DIR / "watchdog_data_metadata.json"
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

print("PHASE 1 - WATCHDOG DATA GENERATION")

print("=" * 70)

print("Project directory:", PROJECT_ROOT)

print("Device:", DEVICE)

print("Random seed:", SEED)

print("MC Dropout passes:", MC_PASSES)


# ============================================================
# VERIFY REQUIRED FILES
# ============================================================

required_files = [
    MANIFEST_PATH,
    MODEL_PATH
]

for file_path in required_files:

    if not file_path.exists():

        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DATASET SPLIT MANIFEST
# ============================================================

print("\nLoading dataset split manifest...")

with open(
    MANIFEST_PATH,
    "r",
    encoding="utf-8"
) as file:

    manifest = json.load(file)

splits = manifest["splits"]

assert manifest["random_seed"] == SEED

print("Dataset manifest loaded successfully.")

print("CNN training samples:", len(splits["cnn_train"]))

print("Watchdog training samples:", len(splits["watchdog_train"]))

print(
    "Watchdog validation samples:",
    len(splits["watchdog_validation"])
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

labels = np.asarray(dataset.targets)


# ============================================================
# INITIALIZE CNN MODEL
# ============================================================

print("\nLoading Phase 1 CNN checkpoint...")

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

print("CNN checkpoint loaded successfully.")

print("Checkpoint epoch:", checkpoint["epoch"])

print(
    "Checkpoint validation accuracy:",
    checkpoint["validation_accuracy"]
)


# ============================================================
# CREATE DATA SUBSETS
# ============================================================

reference_dataset = Subset(
    dataset,
    splits["cnn_train"]
)

watchdog_train_dataset = Subset(
    dataset,
    splits["watchdog_train"]
)

watchdog_validation_dataset = Subset(
    dataset,
    splits["watchdog_validation"]
)


# ============================================================
# CREATE DATALOADERS
# ============================================================

reference_loader = DataLoader(
    reference_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

watchdog_train_loader = DataLoader(
    watchdog_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

watchdog_validation_loader = DataLoader(
    watchdog_validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# BUILD REFERENCE EMBEDDING INDEX
# ============================================================

print("\n" + "=" * 70)

print("BUILDING REFERENCE EMBEDDING INDEX")

print("=" * 70)

print("Reference dataset:", len(reference_dataset))

print("Maximum reference embeddings: 10000")

nn_index, reference_embeddings = build_embedding_index(
    model=model,
    loader=reference_loader,
    device=DEVICE,
    max_items=10000
)

print(
    "Reference embeddings shape:",
    reference_embeddings.shape
)

print("Nearest-neighbour index created successfully.")


# ============================================================
# FIT MAHALANOBIS DISTRIBUTION
# ============================================================

print("\nFitting Mahalanobis reference distribution...")

mahalanobis_stats = fit_mahalanobis(
    reference_embeddings
)

print("Mahalanobis distribution fitted successfully.")

print(
    "Reference mean shape:",
    mahalanobis_stats["mean"].shape
)


# ============================================================
# SAVE REFERENCE ARTIFACTS
# ============================================================

print("\nSaving reference artifacts...")

joblib.dump(
    nn_index,
    REFERENCE_INDEX_PATH
)

joblib.dump(
    mahalanobis_stats,
    MAHALANOBIS_PATH
)

reference_info = {

    "experiment": "Phase 1 reference embeddings",

    "random_seed": SEED,

    "reference_partition": "cnn_train",

    "reference_samples_available": len(reference_dataset),

    "reference_embeddings_used": len(reference_embeddings),

    "embedding_dimensions": int(
        reference_embeddings.shape[1]
    ),

    "distance_metric": "euclidean",

    "mahalanobis_estimator": "LedoitWolf",

    "cnn_checkpoint": str(MODEL_PATH)

}

with open(
    REFERENCE_INFO_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        reference_info,
        file,
        indent=4
    )

print("Reference artifacts saved.")


# ============================================================
# GENERATE WATCHDOG DATASET
# ============================================================

def generate_watchdog_dataset(
    loader,
    partition_name
):

    print("\n" + "=" * 70)

    print("GENERATING:", partition_name.upper())

    print("=" * 70)

    feature_chunks = []

    failure_chunks = []

    true_label_chunks = []

    prediction_chunks = []

    probability_chunks = []

    total_samples = 0

    for batch_number, (images, true_labels) in enumerate(loader):

        true_labels_np = true_labels.numpy()

        # ----------------------------------------
        # Extract six monitoring signals
        # ----------------------------------------

        features, mean_probabilities = extract_signals(
            model=model,
            x=images,
            nn_index=nn_index,
            device=DEVICE,
            mc_passes=MC_PASSES,
            mahalanobis_stats=mahalanobis_stats
        )

        # ----------------------------------------
        # Generate CNN predictions
        # ----------------------------------------

        predictions = np.argmax(
            mean_probabilities,
            axis=1
        )

        # ----------------------------------------
        # Generate failure labels
        # ----------------------------------------

        failure_labels = (
            predictions != true_labels_np
        ).astype(np.int64)

        # ----------------------------------------
        # Store batch results
        # ----------------------------------------

        feature_chunks.append(features)

        failure_chunks.append(failure_labels)

        true_label_chunks.append(true_labels_np)

        prediction_chunks.append(predictions)

        probability_chunks.append(mean_probabilities)

        total_samples += len(images)

        if (batch_number + 1) % 10 == 0:

            print(
                f"Processed {total_samples} samples..."
            )

    # ----------------------------------------
    # Combine all batches
    # ----------------------------------------

    X = np.concatenate(
        feature_chunks,
        axis=0
    )

    y_failure = np.concatenate(
        failure_chunks,
        axis=0
    )

    true_labels = np.concatenate(
        true_label_chunks,
        axis=0
    )

    predictions = np.concatenate(
        prediction_chunks,
        axis=0
    )

    probabilities = np.concatenate(
        probability_chunks,
        axis=0
    )

    # ----------------------------------------
    # Verify generated data
    # ----------------------------------------

    assert X.shape == (
        total_samples,
        len(SIGNAL_NAMES)
    )

    assert len(y_failure) == total_samples

    assert len(true_labels) == total_samples

    assert len(predictions) == total_samples

    assert probabilities.shape == (
        total_samples,
        10
    )

    assert np.isfinite(X).all()

    assert np.isfinite(probabilities).all()

    assert set(np.unique(y_failure)).issubset({0, 1})

    # ----------------------------------------
    # Verify failure labels
    # ----------------------------------------

    expected_failures = (
        predictions != true_labels
    ).astype(np.int64)

    assert np.array_equal(
        y_failure,
        expected_failures
    )

    # ----------------------------------------
    # Calculate summary
    # ----------------------------------------

    failures = int(y_failure.sum())

    correct = int(
        total_samples - failures
    )

    failure_rate = (
        100.0 * failures / total_samples
    )

    print("\nPartition:", partition_name)

    print("Total samples:", total_samples)

    print("Correct predictions:", correct)

    print("Incorrect predictions:", failures)

    print(
        f"Failure rate: {failure_rate:.2f}%"
    )

    print("Feature matrix shape:", X.shape)

    print("Feature names:", SIGNAL_NAMES)

    return {

        "X": X,

        "y_failure": y_failure,

        "true_labels": true_labels,

        "predictions": predictions,

        "probabilities": probabilities,

        "summary": {

            "samples": total_samples,

            "correct_predictions": correct,

            "incorrect_predictions": failures,

            "failure_rate_percent": failure_rate
        }
    }


# ============================================================
# GENERATE TRAINING DATA
# ============================================================

train_results = generate_watchdog_dataset(
    loader=watchdog_train_loader,
    partition_name="watchdog_train"
)


# ============================================================
# SAVE TRAINING DATA
# ============================================================

print("\nSaving watchdog training dataset...")

np.savez_compressed(
    TRAIN_OUTPUT_PATH,

    X=train_results["X"],

    y_failure=train_results["y_failure"],

    true_labels=train_results["true_labels"],

    predictions=train_results["predictions"],

    probabilities=train_results["probabilities"],

    feature_names=np.asarray(SIGNAL_NAMES),

    sample_indices=np.asarray(
        splits["watchdog_train"]
    )
)

print("Training dataset saved.")


# ============================================================
# GENERATE VALIDATION DATA
# ============================================================

validation_results = generate_watchdog_dataset(
    loader=watchdog_validation_loader,
    partition_name="watchdog_validation"
)


# ============================================================
# SAVE VALIDATION DATA
# ============================================================

print("\nSaving watchdog validation dataset...")

np.savez_compressed(
    VALIDATION_OUTPUT_PATH,

    X=validation_results["X"],

    y_failure=validation_results["y_failure"],

    true_labels=validation_results["true_labels"],

    predictions=validation_results["predictions"],

    probabilities=validation_results["probabilities"],

    feature_names=np.asarray(SIGNAL_NAMES),

    sample_indices=np.asarray(
        splits["watchdog_validation"]
    )
)

print("Validation dataset saved.")


# ============================================================
# VERIFY TRAINING / VALIDATION SEPARATION
# ============================================================

train_indices = set(
    splits["watchdog_train"]
)

validation_indices = set(
    splits["watchdog_validation"]
)

assert train_indices.isdisjoint(
    validation_indices
)

print("\nTraining and validation indices are separate.")


# ============================================================
# SAVE EXPERIMENT METADATA
# ============================================================

metadata = {

    "experiment": "Phase 1 watchdog dataset generation",

    "random_seed": SEED,

    "cnn_checkpoint": str(MODEL_PATH),

    "cnn_checkpoint_epoch": checkpoint["epoch"],

    "cnn_validation_accuracy": checkpoint[
        "validation_accuracy"
    ],

    "monitoring_features": SIGNAL_NAMES,

    "number_of_features": len(SIGNAL_NAMES),

    "mc_dropout_passes": MC_PASSES,

    "batch_size": BATCH_SIZE,

    "reference_samples": len(reference_embeddings),

    "training": train_results["summary"],

    "validation": validation_results["summary"],

    "failure_label_definition": {

        "0": "CNN prediction is correct",

        "1": "CNN prediction is incorrect"

    },

    "official_cifar10_test_used": False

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

print("WATCHDOG DATA GENERATION COMPLETED")

print("=" * 70)

print("\nGenerated files:")

print(TRAIN_OUTPUT_PATH)

print(VALIDATION_OUTPUT_PATH)

print(REFERENCE_INDEX_PATH)

print(MAHALANOBIS_PATH)

print(REFERENCE_INFO_PATH)

print(METADATA_PATH)

print("\nAll six monitoring signals generated successfully.")

print("Original project artifacts remain untouched.")

print("\nOfficial CIFAR-10 test set was not used.")

print("\nPhase 1 watchdog data generation finished.")
