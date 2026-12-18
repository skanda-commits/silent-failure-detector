import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ============================================================
# PROJECT IMPORT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import SmallCNN


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_PATH = (
    PROJECT_ROOT / "artifacts/phase1/split_manifest.json"
)

MODEL_PATH = (
    PROJECT_ROOT / "artifacts/phase1/base_model_phase1.pt"
)

METRICS_PATH = (
    PROJECT_ROOT / "artifacts/phase1/cnn_training_metrics.json"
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

if torch.cuda.is_available():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# INITIAL INFORMATION
# ============================================================

print("\n" + "=" * 65)
print("PHASE 1 - CNN TRAINING")
print("=" * 65)

print("Project directory:", PROJECT_ROOT)
print("Device:", DEVICE)
print("Random seed:", SEED)


# ============================================================
# LOAD DATASET SPLIT MANIFEST
# ============================================================

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(
        f"Split manifest not found: {MANIFEST_PATH}"
    )

with open(
    MANIFEST_PATH,
    "r",
    encoding="utf-8"
) as file:

    manifest = json.load(file)

assert manifest["random_seed"] == SEED

splits = manifest["splits"]

print("\nDataset manifest loaded successfully.")


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        CIFAR_MEAN,
        CIFAR_STD
    )
])


# ============================================================
# LOAD CIFAR-10 TRAINING DATA
# ============================================================

print("\nLoading CIFAR-10...")

dataset = datasets.CIFAR10(
    root=str(DATA_ROOT),
    train=True,
    download=False,
    transform=transform
)

assert len(dataset) == 50000


# ============================================================
# CREATE TRAINING AND VALIDATION SUBSETS
# ============================================================

train_indices = splits["cnn_train"]

validation_indices = splits["cnn_validation"]

train_dataset = Subset(
    dataset,
    train_indices
)

validation_dataset = Subset(
    dataset,
    validation_indices
)

print("\nDataset sizes:")
print("CNN training:", len(train_dataset))
print("CNN validation:", len(validation_dataset))


# ============================================================
# CREATE DATALOADERS
# ============================================================

generator = torch.Generator()

generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# INITIALIZE MODEL
# ============================================================

model = SmallCNN(
    num_classes=10
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nModel:", model.__class__.__name__)
print("Optimizer: Adam")
print("Learning rate:", LEARNING_RATE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    epoch_loss = running_loss / total

    epoch_accuracy = 100.0 * correct / total

    return epoch_loss, epoch_accuracy


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def validate_model():

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    validation_loss = running_loss / total

    validation_accuracy = 100.0 * correct / total

    return validation_loss, validation_accuracy


# ============================================================
# TRAINING LOOP
# ============================================================

history = []

best_accuracy = -1.0
best_epoch = 0

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

print("\nStarting CNN training...\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate_model()

    epoch_results = {

        "epoch": epoch + 1,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "validation_loss": val_loss,

        "validation_accuracy": val_accuracy
    }

    history.append(epoch_results)

    print("\n" + "=" * 60)

    print(f"Epoch [{epoch + 1}/{EPOCHS}]")

    print(f"Training Loss: {train_loss:.4f}")

    print(f"Training Accuracy: {train_accuracy:.2f}%")

    print(f"Validation Loss: {val_loss:.4f}")

    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        best_epoch = epoch + 1

        torch.save(
            {
                "model_state_dict": model.state_dict(),

                "epoch": best_epoch,

                "validation_accuracy": best_accuracy,

                "random_seed": SEED,

                "class_names": dataset.classes,

                "normalization_mean": CIFAR_MEAN,

                "normalization_std": CIFAR_STD

            },
            MODEL_PATH
        )

        print("\nNew best model checkpoint saved.")


# ============================================================
# SAVE TRAINING METRICS
# ============================================================

metrics = {

    "experiment": "Phase 1 CNN retraining",

    "architecture": "SmallCNN",

    "random_seed": SEED,

    "device": str(DEVICE),

    "training_samples": len(train_dataset),

    "validation_samples": len(validation_dataset),

    "batch_size": BATCH_SIZE,

    "epochs": EPOCHS,

    "learning_rate": LEARNING_RATE,

    "best_epoch": best_epoch,

    "best_validation_accuracy": best_accuracy,

    "history": history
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

print("\n" + "=" * 65)

print("CNN TRAINING COMPLETED")

print("=" * 65)

print("Best epoch:", best_epoch)

print(
    f"Best validation accuracy: {best_accuracy:.2f}%"
)

print("\nSaved model:")

print(MODEL_PATH)

print("\nSaved metrics:")

print(METRICS_PATH)

print("\nOriginal CNN checkpoint remains untouched.")

print("\nPhase 1 CNN training finished successfully.")
