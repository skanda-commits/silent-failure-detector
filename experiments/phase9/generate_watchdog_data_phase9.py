import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import LedoitWolf


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.phase3.models_phase3 import DeeperCNN


ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase9"
PHASE1_DIR = PROJECT_ROOT / "artifacts" / "phase1"
PHASE8_DIR = PROJECT_ROOT / "artifacts" / "phase8"

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_PATH = PHASE1_DIR / "split_manifest.json"

MODEL_PATH = PHASE8_DIR / "deeper_cnn_phase8_best.pt"


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 128

MC_PASSES = 8

MAX_REFERENCE_EMBEDDINGS = 10000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# OUTPUT FILES
# ============================================================

INDEX_PATH = ARTIFACT_DIR / "embedding_index_phase9.joblib"

MAHALANOBIS_PATH = (
    ARTIFACT_DIR / "mahalanobis_stats_phase9.joblib"
)

REFERENCE_INFO_PATH = (
    ARTIFACT_DIR / "reference_info_phase9.json"
)

TRAIN_PATH = ARTIFACT_DIR / "watchdog_train_data_phase9.npz"

VALIDATION_PATH = (
    ARTIFACT_DIR / "watchdog_validation_data_phase9.npz"
)

CALIBRATION_PATH = (
    ARTIFACT_DIR / "threshold_calibration_data_phase9.npz"
)

METADATA_PATH = (
    ARTIFACT_DIR / "watchdog_data_metadata_phase9.json"
)


# ============================================================
# MONITORING SIGNAL NAMES
# ============================================================

SIGNAL_NAMES = [
    "entropy",
    "low_confidence",
    "mc_dropout_variance",
    "stochastic_disagreement",
    "embedding_distance",
    "mahalanobis_distance"
]


# ============================================================
# INITIAL INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("PHASE 9 - DEEPERCNN WATCHDOG DATA GENERATION")
print("=" * 70)

print("Project:", PROJECT_ROOT)
print("Device:", DEVICE)
print("Random seed:", SEED)
print("Batch size:", BATCH_SIZE)
print("MC Dropout passes:", MC_PASSES)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    raise RuntimeError(
        "GPU not detected. Run this experiment on Google Colab T4."
    )


# ============================================================
# VERIFY REQUIRED FILES
# ============================================================

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

for path in [
    MANIFEST_PATH,
    MODEL_PATH
]:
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

splits = manifest["splits"]

assert manifest["random_seed"] == SEED

reference_indices = splits["cnn_train"]

train_indices = splits["watchdog_train"]

validation_indices = splits["watchdog_validation"]

calibration_indices = splits["threshold_calibration"]

assert len(reference_indices) == 40000
assert len(train_indices) == 3000
assert len(validation_indices) == 1500
assert len(calibration_indices) == 1500

# Verify all four partitions are disjoint.

partitions = [
    set(reference_indices),
    set(train_indices),
    set(validation_indices),
    set(calibration_indices)
]

for i in range(len(partitions)):
    for j in range(i + 1, len(partitions)):
        assert partitions[i].isdisjoint(partitions[j])

print("Split manifest verified.")

print("Reference samples:", len(reference_indices))
print("Watchdog training:", len(train_indices))
print("Watchdog validation:", len(validation_indices))
print("Threshold calibration:", len(calibration_indices))


# ============================================================
# LOAD CIFAR-10
# ============================================================

print("\nLoading CIFAR-10...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

CIFAR_MEAN = tuple(
    checkpoint["normalization_mean"]
)

CIFAR_STD = tuple(
    checkpoint["normalization_std"]
)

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
    download=True,
    transform=transform
)

assert len(dataset) == 50000

print("CIFAR-10 loaded.")
print("Normalization mean:", CIFAR_MEAN)
print("Normalization std:", CIFAR_STD)


# ============================================================
# LOAD DEEPERCNN
# ============================================================

print("\nLoading DeeperCNN checkpoint...")

model = DeeperCNN(
    num_classes=10
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("DeeperCNN loaded successfully.")

print("Best training epoch:", checkpoint["epoch"])

print(
    "Best validation accuracy:",
    checkpoint["validation_accuracy"]
)

print("Embedding dimensions: 256")


# ============================================================
# CREATE DATALOADERS
# ============================================================

def create_loader(indices):

    subset = Subset(
        dataset,
        indices
    )

    return DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )


reference_loader = create_loader(
    reference_indices
)

train_loader = create_loader(
    train_indices
)

validation_loader = create_loader(
    validation_indices
)

calibration_loader = create_loader(
    calibration_indices
)


# ============================================================
# BUILD REFERENCE EMBEDDINGS
# ============================================================

print("\n" + "=" * 70)
print("BUILDING DEEPERCNN REFERENCE EMBEDDINGS")
print("=" * 70)

reference_chunks = []

model.eval()

with torch.inference_mode():

    for batch_number, (images, _) in enumerate(
        reference_loader
    ):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        _, embeddings = model(
            images,
            return_embedding=True
        )

        reference_chunks.append(
            embeddings.cpu().numpy()
        )

        if (batch_number + 1) % 25 == 0:
            print(
                "Reference batches processed:",
                batch_number + 1
            )

reference_embeddings = np.concatenate(
    reference_chunks,
    axis=0
)

reference_embeddings = reference_embeddings[
    :MAX_REFERENCE_EMBEDDINGS
]

assert reference_embeddings.shape == (
    MAX_REFERENCE_EMBEDDINGS,
    256
)

assert np.isfinite(reference_embeddings).all()

print("\nReference embedding shape:")
print(reference_embeddings.shape)


# ============================================================
# BUILD NEAREST-NEIGHBOUR INDEX
# ============================================================

print("\nBuilding nearest-neighbour index...")

nn_index = NearestNeighbors(
    n_neighbors=1,
    metric="euclidean"
)

nn_index.fit(
    reference_embeddings
)

joblib.dump(
    nn_index,
    INDEX_PATH
)

print("Nearest-neighbour index saved.")


# ============================================================
# FIT MAHALANOBIS DISTRIBUTION
# ============================================================

print("\nFitting Mahalanobis reference distribution...")

reference_float64 = reference_embeddings.astype(
    np.float64
)

estimator = LedoitWolf()

estimator.fit(
    reference_float64
)

mahalanobis_stats = {
    "mean": estimator.location_,
    "precision": estimator.precision_
}

joblib.dump(
    mahalanobis_stats,
    MAHALANOBIS_PATH
)

print("Mahalanobis distribution fitted and saved.")


# ============================================================
# SAVE REFERENCE INFORMATION
# ============================================================

reference_info = {

    "experiment": "Phase 9 DeeperCNN reference embeddings",

    "random_seed": SEED,

    "reference_partition": "cnn_train",

    "reference_samples_available": len(reference_indices),

    "reference_embeddings_used": len(reference_embeddings),

    "embedding_dimensions": 256,

    "distance_metric": "euclidean",

    "mahalanobis_estimator": "LedoitWolf",

    "cnn_checkpoint": str(MODEL_PATH),

    "official_test_set_used": False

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


# ============================================================
# CALCULATE MAHALANOBIS DISTANCE
# ============================================================

def calculate_mahalanobis(embeddings):

    embeddings = np.asarray(
        embeddings,
        dtype=np.float64
    )

    difference = (
        embeddings - mahalanobis_stats["mean"]
    )

    squared_distance = np.einsum(
        "bi,ij,bj->b",
        difference,
        mahalanobis_stats["precision"],
        difference
    )

    squared_distance = np.maximum(
        squared_distance,
        0.0
    )

    return np.sqrt(
        squared_distance
    )


# ============================================================
# EXTRACT SIX MONITORING SIGNALS
# ============================================================

def extract_signals(images):

    images = images.to(
        DEVICE,
        non_blocking=True
    )

    # ----------------------------------------
    # 1. Deterministic embeddings
    # ----------------------------------------

    model.eval()

    with torch.inference_mode():

        _, embeddings = model(
            images,
            return_embedding=True
        )

    embeddings_np = embeddings.cpu().numpy()

    # ----------------------------------------
    # 2. MC Dropout
    # ----------------------------------------

    # Keep the complete model in evaluation mode.
    # Enable only Dropout modules.

    model.eval()

    for module in model.modules():

        if isinstance(module, nn.Dropout):
            module.train()

    probabilities_list = []

    with torch.inference_mode():

        for _ in range(MC_PASSES):

            logits = model(images)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            probabilities_list.append(
                probabilities.cpu().numpy()
            )

    # Restore evaluation mode.
    model.eval()

    probabilities = np.stack(
        probabilities_list,
        axis=0
    )

    mean_probabilities = probabilities.mean(
        axis=0
    )

    # ----------------------------------------
    # 3. Predictive entropy
    # ----------------------------------------

    epsilon = 1e-10

    entropy = -(
        mean_probabilities *
        np.log(mean_probabilities + epsilon)
    ).sum(axis=1)

    # ----------------------------------------
    # 4. Low confidence
    # ----------------------------------------

    max_confidence = mean_probabilities.max(
        axis=1
    )

    low_confidence = (
        1.0 - max_confidence
    )

    # ----------------------------------------
    # 5. MC Dropout variance
    # ----------------------------------------

    variance = probabilities.var(
        axis=0
    ).mean(axis=1)

    # ----------------------------------------
    # 6. Stochastic disagreement
    # ----------------------------------------

    pass_predictions = probabilities.argmax(
        axis=2
    )

    majority_predictions = mean_probabilities.argmax(
        axis=1
    )

    disagreement = (
        pass_predictions != majority_predictions[None, :]
    ).mean(axis=0)

    # ----------------------------------------
    # 7. Nearest-neighbour distance
    # ----------------------------------------

    nn_distances = nn_index.kneighbors(
        embeddings_np,
        return_distance=True
    )[0][:, 0]

    # ----------------------------------------
    # 8. Mahalanobis distance
    # ----------------------------------------

    mahalanobis_distances = calculate_mahalanobis(
        embeddings_np
    )

    # ----------------------------------------
    # Combine six features
    # ----------------------------------------

    features = np.column_stack([
        entropy,
        low_confidence,
        variance,
        disagreement,
        nn_distances,
        mahalanobis_distances
    ])

    return features, mean_probabilities


# ============================================================
# GENERATE DATASET
# ============================================================

def generate_dataset(loader, indices, partition_name):

    print("\n" + "=" * 70)
    print("GENERATING:", partition_name.upper())
    print("=" * 70)

    feature_chunks = []
    failure_chunks = []
    prediction_chunks = []
    true_label_chunks = []
    probability_chunks = []

    total_samples = 0

    for batch_number, (images, true_labels) in enumerate(
        loader
    ):

        true_labels_np = true_labels.numpy()

        features, mean_probabilities = extract_signals(
            images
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

    assert X.shape == (
        len(indices),
        len(SIGNAL_NAMES)
    )

    assert probabilities.shape == (
        len(indices),
        10
    )

    assert np.isfinite(X).all()

    assert np.isfinite(probabilities).all()

    assert np.array_equal(
        y_failure,
        (predictions != true_labels).astype(np.int64)
    )

    failures = int(y_failure.sum())

    correct = len(y_failure) - failures

    failure_rate = (
        100.0 * failures / len(y_failure)
    )

    print("\nPartition:", partition_name)
    print("Samples:", total_samples)
    print("Correct predictions:", correct)
    print("Incorrect predictions:", failures)
    print(f"Failure rate: {failure_rate:.2f}%")
    print("Feature shape:", X.shape)

    return {

        "X": X,

        "y_failure": y_failure,

        "predictions": predictions,

        "true_labels": true_labels,

        "probabilities": probabilities,

        "sample_indices": np.asarray(indices),

        "summary": {

            "samples": len(y_failure),

            "correct_predictions": correct,

            "incorrect_predictions": failures,

            "failure_rate_percent": failure_rate

        }
    }


# ============================================================
# GENERATE TRAINING DATA
# ============================================================

train_results = generate_dataset(
    train_loader,
    train_indices,
    "watchdog_train"
)


# ============================================================
# SAVE TRAINING DATA
# ============================================================

np.savez_compressed(
    TRAIN_PATH,

    X=train_results["X"],

    y_failure=train_results["y_failure"],

    predictions=train_results["predictions"],

    true_labels=train_results["true_labels"],

    probabilities=train_results["probabilities"],

    feature_names=np.asarray(SIGNAL_NAMES),

    sample_indices=train_results["sample_indices"]
)


# ============================================================
# GENERATE VALIDATION DATA
# ============================================================

validation_results = generate_dataset(
    validation_loader,
    validation_indices,
    "watchdog_validation"
)


# ============================================================
# SAVE VALIDATION DATA
# ============================================================

np.savez_compressed(
    VALIDATION_PATH,

    X=validation_results["X"],

    y_failure=validation_results["y_failure"],

    predictions=validation_results["predictions"],

    true_labels=validation_results["true_labels"],

    probabilities=validation_results["probabilities"],

    feature_names=np.asarray(SIGNAL_NAMES),

    sample_indices=validation_results["sample_indices"]
)


# ============================================================
# GENERATE THRESHOLD CALIBRATION DATA
# ============================================================

calibration_results = generate_dataset(
    calibration_loader,
    calibration_indices,
    "threshold_calibration"
)


# ============================================================
# SAVE CALIBRATION DATA
# ============================================================

np.savez_compressed(
    CALIBRATION_PATH,

    X=calibration_results["X"],

    y_failure=calibration_results["y_failure"],

    predictions=calibration_results["predictions"],

    true_labels=calibration_results["true_labels"],

    probabilities=calibration_results["probabilities"],

    feature_names=np.asarray(SIGNAL_NAMES),

    sample_indices=calibration_results["sample_indices"]
)


# ============================================================
# SAVE METADATA
# ============================================================

metadata = {

    "experiment": "Phase 9 DeeperCNN watchdog data generation",

    "random_seed": SEED,

    "cnn_architecture": "DeeperCNN",

    "cnn_checkpoint": str(MODEL_PATH),

    "cnn_checkpoint_epoch": checkpoint["epoch"],

    "embedding_dimensions": 256,

    "reference_embeddings_used": len(reference_embeddings),

    "monitoring_features": SIGNAL_NAMES,

    "mc_dropout_passes": MC_PASSES,

    "batch_size": BATCH_SIZE,

    "training": train_results["summary"],

    "validation": validation_results["summary"],

    "calibration": calibration_results["summary"],

    "failure_label_definition": {

        "0": "CNN prediction is correct",

        "1": "CNN prediction is incorrect"

    },

    "mc_dropout_batchnorm_policy": (
        "Dropout enabled; BatchNorm kept in evaluation mode."
    ),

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
print("PHASE 9 FEATURE GENERATION COMPLETED")
print("=" * 70)

print("\nGenerated files:")

print(INDEX_PATH)
print(MAHALANOBIS_PATH)
print(REFERENCE_INFO_PATH)
print(TRAIN_PATH)
print(VALIDATION_PATH)
print(CALIBRATION_PATH)
print(METADATA_PATH)

print("\nAll six monitoring features generated.")

print("Training, validation and calibration remain separate.")

print("Official CIFAR-10 test set was not used.")

print("\nPHASE 9 STEP 1 COMPLETED.")