import json
import torch
import numpy as np
import torchvision

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from src.model import SmallCNN


# ==================================================
# 1. CONFIGURATION
# ==================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ARTIFACT_ROOT = Path("artifacts")

print("Device:", DEVICE)


# ==================================================
# 2. LOAD CIFAR-10 DATASET
# ==================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )
])

train_dataset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=True,
    transform=transform
)


# ==================================================
# 3. RECREATE ORIGINAL VALIDATION SPLIT
# ==================================================

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(train_dataset),
    generator=generator
).tolist()

val_indices = indices[45000:]

val_subset = Subset(
    train_dataset,
    val_indices
)

val_loader = DataLoader(
    val_subset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

print("Validation images:", len(val_subset))


# ==================================================
# 4. LOAD TRAINED CNN
# ==================================================

print("\nLoading CNN model...")

model = SmallCNN(num_classes=10).to(DEVICE)

checkpoint = torch.load(
    ARTIFACT_ROOT / "base_model.pt",
    map_location=DEVICE
)

if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.eval()

print("CNN loaded successfully!")


# ==================================================
# 5. CALCULATE MSP UNCERTAINTY SCORES
# ==================================================

uncertainty_scores = []

print("\nCalculating validation uncertainty...")

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        logits = model(images)

        probabilities = torch.softmax(logits, dim=1)

        max_probability = probabilities.max(dim=1).values

        uncertainty = 1.0 - max_probability

        uncertainty_scores.extend(
            uncertainty.cpu().numpy()
        )


uncertainty_scores = np.array(uncertainty_scores)


# ==================================================
# 6. CALIBRATE MSP THRESHOLD
# ==================================================

msp_threshold = float(
    np.percentile(uncertainty_scores, 99)
)

print("\nMSP CALIBRATION RESULTS")
print("------------------------------")

print("Validation samples:", len(uncertainty_scores))

print(
    "Mean uncertainty:",
    round(float(np.mean(uncertainty_scores)), 4)
)

print(
    "99th percentile threshold:",
    round(msp_threshold, 4)
)


# ==================================================
# 7. SAVE THRESHOLD
# ==================================================

threshold_path = ARTIFACT_ROOT / "thresholds.json"

with open(threshold_path, "r") as f:
    thresholds = json.load(f)

thresholds["msp_ood_threshold"] = msp_threshold

thresholds["msp_method"] = (
    "99th percentile of clean CIFAR-10 validation uncertainty"
)

with open(threshold_path, "w") as f:
    json.dump(thresholds, f, indent=4)

print("\nMSP threshold saved successfully!")
print("File:", threshold_path)