import json
import joblib
import torch
import numpy as np

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from src.model import SmallCNN


# ==================================================
# 1. CONFIGURATION
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 128

DATA_ROOT = "./data"
ARTIFACT_ROOT = "./artifacts"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ==================================================
# 2. LOAD DATASETS
# ==================================================

print("Loading CIFAR-10 and CIFAR-100 datasets...")

id_dataset = datasets.CIFAR10(
    root=DATA_ROOT,
    train=False,
    download=True,
    transform=transform
)

ood_dataset = datasets.CIFAR100(
    root=DATA_ROOT,
    train=False,
    download=True,
    transform=transform
)

id_loader = DataLoader(
    id_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

ood_loader = DataLoader(
    ood_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==================================================
# 3. LOAD TRAINED CNN
# ==================================================

print("Loading CNN model...")

model = SmallCNN(num_classes=10).to(DEVICE)

checkpoint = torch.load(
    f"{ARTIFACT_ROOT}/base_model.pt",
    map_location=DEVICE
)

if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.eval()


# ==================================================
# 4. LOAD OOD DETECTION ARTIFACTS
# ==================================================

print("Loading OOD detection artifacts...")

nn_index = joblib.load(
    f"{ARTIFACT_ROOT}/embedding_index.joblib"
)

mahalanobis_stats = joblib.load(
    f"{ARTIFACT_ROOT}/mahalanobis_stats.joblib"
)

with open(
    f"{ARTIFACT_ROOT}/thresholds.json",
    "r"
) as f:

    thresholds = json.load(f)


nn_threshold = thresholds["ood_distance_threshold"]

maha_threshold = thresholds["mahalanobis_ood_threshold"]


# ==================================================
# 5. EXTRACT THREE OOD SCORES
# ==================================================

def calculate_distances(loader, dataset_name):

    nn_distances = []
    maha_distances = []
    msp_scores = []

    print(f"Evaluating {dataset_name}...")

    with torch.no_grad():

        for images, _ in loader:

            images = images.to(DEVICE)

            # CNN prediction and embeddings
            logits, embeddings = model(
                images,
                return_embedding=True
            )

            embeddings = embeddings.cpu().numpy()

            # --------------------------------------
            # Method 1: Nearest-Neighbour
            # --------------------------------------

            distances, _ = nn_index.kneighbors(
                embeddings
            )

            nn_distances.extend(
                distances[:, 0]
            )

            # --------------------------------------
            # Method 2: Mahalanobis Distance
            # --------------------------------------

            difference = (
                embeddings - mahalanobis_stats["mean"]
            )

            maha_squared = np.einsum(
                "bi,ij,bj->b",
                difference,
                mahalanobis_stats["precision"],
                difference
            )

            maha_distances.extend(
                np.sqrt(
                    np.maximum(maha_squared, 0)
                )
            )

            # --------------------------------------
            # Method 3: Maximum Softmax Probability
            # --------------------------------------

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            maximum_probability = probabilities.max(
                dim=1
            ).values

            # Higher score = potentially more unfamiliar
            ood_score = 1.0 - maximum_probability

            msp_scores.extend(
                ood_score.cpu().numpy()
            )

    return (
        np.array(nn_distances),
        np.array(maha_distances),
        np.array(msp_scores)
    )


# ==================================================
# 6. RUN EVALUATION
# ==================================================

id_nn, id_maha, id_msp = calculate_distances(
    id_loader,
    "CIFAR-10 (In-Distribution)"
)

ood_nn, ood_maha, ood_msp = calculate_distances(
    ood_loader,
    "CIFAR-100 (OOD)"
)


# ==================================================
# 7. PREPARE EVALUATION LABELS
# ==================================================

# 0 = In-Distribution
# 1 = Out-of-Distribution

y_true = np.concatenate([
    np.zeros(len(id_nn)),
    np.ones(len(ood_nn))
])

nn_scores = np.concatenate([
    id_nn,
    ood_nn
])

maha_scores = np.concatenate([
    id_maha,
    ood_maha
])

msp_all_scores = np.concatenate([
    id_msp,
    ood_msp
])


# ==================================================
# 8. CALCULATE AUROC AND AVERAGE PRECISION
# ==================================================

nn_auc = roc_auc_score(
    y_true,
    nn_scores
)

maha_auc = roc_auc_score(
    y_true,
    maha_scores
)

msp_auc = roc_auc_score(
    y_true,
    msp_all_scores
)


nn_ap = average_precision_score(
    y_true,
    nn_scores
)

maha_ap = average_precision_score(
    y_true,
    maha_scores
)

msp_ap = average_precision_score(
    y_true,
    msp_all_scores
)


# ==================================================
# 9. FIXED THRESHOLD EVALUATION
# ==================================================

# Existing thresholds for distance detectors

id_nn_alerts = id_nn > nn_threshold
ood_nn_alerts = ood_nn > nn_threshold

id_maha_alerts = id_maha > maha_threshold
ood_maha_alerts = ood_maha > maha_threshold


# MSP threshold loaded from clean CIFAR-10 validation calibration.
msp_threshold = thresholds["msp_ood_threshold"]

id_msp_alerts = id_msp > msp_threshold
ood_msp_alerts = ood_msp > msp_threshold


# Combined distance detector

id_combined = id_nn_alerts | id_maha_alerts
ood_combined = ood_nn_alerts | ood_maha_alerts


# ==================================================
# 10. CALCULATE FPR AND OOD RECALL
# ==================================================

def calculate_rates(id_alerts, ood_alerts):

    false_positive_rate = np.mean(id_alerts)

    detection_rate = np.mean(ood_alerts)

    return (
        float(false_positive_rate),
        float(detection_rate)
    )


nn_fpr, nn_tpr = calculate_rates(
    id_nn_alerts,
    ood_nn_alerts
)

maha_fpr, maha_tpr = calculate_rates(
    id_maha_alerts,
    ood_maha_alerts
)

msp_fpr, msp_tpr = calculate_rates(
    id_msp_alerts,
    ood_msp_alerts
)

combined_fpr, combined_tpr = calculate_rates(
    id_combined,
    ood_combined
)


# ==================================================
# 11. DISPLAY RESULTS
# ==================================================

print("\n" + "=" * 65)

print("       SILENT FAILURE DETECTOR - OOD EVALUATION")

print("=" * 65)

print(f"\nID samples:  {len(id_nn)}")
print(f"OOD samples: {len(ood_nn)}")


print("\nAUROC COMPARISON")

print("-" * 65)

print(f"Nearest-Neighbour AUROC : {nn_auc:.4f}")
print(f"Mahalanobis AUROC       : {maha_auc:.4f}")
print(f"MSP AUROC               : {msp_auc:.4f}")


print("\nAVERAGE PRECISION")

print("-" * 65)

print(f"Nearest-Neighbour AP : {nn_ap:.4f}")
print(f"Mahalanobis AP       : {maha_ap:.4f}")
print(f"MSP AP               : {msp_ap:.4f}")


print("\nFIXED-THRESHOLD DETECTION RESULTS")

print("-" * 65)

print(f"Nearest-Neighbour threshold: {nn_threshold:.4f}")
print(f"Mahalanobis threshold      : {maha_threshold:.4f}")
print(f"MSP threshold              : {msp_threshold:.4f}")

print("\nDetector              FPR        OOD Recall")

print(
    f"Nearest-Neighbour     {nn_fpr:.4f}     {nn_tpr:.4f}"
)

print(
    f"Mahalanobis           {maha_fpr:.4f}     {maha_tpr:.4f}"
)

print(
    f"MSP                   {msp_fpr:.4f}     {msp_tpr:.4f}"
)

print(
    f"Combined Distance     {combined_fpr:.4f}     {combined_tpr:.4f}"
)


# ==================================================
# 12. SAVE RESULTS
# ==================================================

results = {

    "dataset": "CIFAR-10 vs CIFAR-100",

    "id_samples": int(len(id_nn)),

    "ood_samples": int(len(ood_nn)),

    "nearest_neighbour": {

        "auroc": float(nn_auc),

        "average_precision": float(nn_ap),

        "false_positive_rate": nn_fpr,

        "ood_recall": nn_tpr,

        "threshold": float(nn_threshold)
    },

    "mahalanobis": {

        "auroc": float(maha_auc),

        "average_precision": float(maha_ap),

        "false_positive_rate": maha_fpr,

        "ood_recall": maha_tpr,

        "threshold": float(maha_threshold)
    },

    "msp": {

        "auroc": float(msp_auc),

        "average_precision": float(msp_ap),

        "false_positive_rate": msp_fpr,

        "ood_recall": msp_tpr,

        "threshold": float(msp_threshold)
    },

    "combined_distance": {

        "false_positive_rate": combined_fpr,

        "ood_recall": combined_tpr
    }
}


with open(
    f"{ARTIFACT_ROOT}/ood_evaluation_results.json",
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


print("\nResults saved to:")

print("artifacts/ood_evaluation_results.json")

print("\nOOD evaluation completed successfully!")
