import os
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
from torchvision.models import resnet18


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0005
EARLY_STOPPING_PATIENCE = 7
DROPOUT_RATE = 0.30

DATA_ROOT = PROJECT_ROOT / "data"

MANIFEST_PATH = (
    PROJECT_ROOT / "artifacts" / "phase1" / "split_manifest.json"
)

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase8"

MODEL_PATH = ARTIFACT_DIR / "resnet18_phase8.pt"

METRICS_PATH = ARTIFACT_DIR / "training_metrics.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_THREADS = min(4, os.cpu_count() or 1)

torch.set_num_threads(NUM_THREADS)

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

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ============================================================
# RESNET18 MODEL
# ============================================================

class Phase8ResNet18(nn.Module):

    def __init__(self, num_classes=10, dropout_rate=0.30):

        super().__init__()

        self.resnet = resnet18(weights=None)

        self.resnet.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.resnet.maxpool = nn.Identity()

        self.resnet.fc = nn.Identity()

        self.dropout = nn.Dropout(p=dropout_rate)

        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x, return_embedding=False):

        embedding = self.resnet(x)

        logits = self.classifier(
            self.dropout(embedding)
        )

        if return_embedding:
            return logits, embedding

        return logits


# ============================================================
# IMAGE TRANSFORMATIONS
# ============================================================

train_transform = transforms.Compose([

    transforms.RandomCrop(32, padding=4),

    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

    transforms.Normalize(
        CIFAR_MEAN,
        CIFAR_STD
    )

])

validation_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        CIFAR_MEAN,
        CIFAR_STD
    )

])


# ============================================================
# LOAD DATASET MANIFEST
# ============================================================

print("\n" + "=" * 65)
print("PHASE 8 - RESNET18 PERFORMANCE OPTIMIZATION")
print("=" * 65)

print("Project:", PROJECT_ROOT)
print("Device:", DEVICE)
print("CPU threads:", NUM_THREADS)
print("Random seed:", SEED)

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

if manifest["random_seed"] != SEED:
    raise ValueError(
        "Dataset split seed does not match experiment seed."
    )

splits = manifest["splits"]

train_indices = splits["cnn_train"]
validation_indices = splits["cnn_validation"]

print("\nDataset manifest loaded successfully.")


# ============================================================
# LOAD DATASETS
# ============================================================

print("\nLoading CIFAR-10...")

train_base = datasets.CIFAR10(
    root=str(DATA_ROOT),
    train=True,
    download=False,
    transform=train_transform
)

validation_base = datasets.CIFAR10(
    root=str(DATA_ROOT),
    train=True,
    download=False,
    transform=validation_transform
)

train_dataset = Subset(
    train_base,
    train_indices
)

validation_dataset = Subset(
    validation_base,
    validation_indices
)

print("\nDataset sizes:")
print("Training:", len(train_dataset))
print("Validation:", len(validation_dataset))


# ============================================================
# DATALOADERS
# ============================================================

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator,
    pin_memory=False
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)


# ============================================================
# INITIALIZE MODEL
# ============================================================

model = Phase8ResNet18(
    num_classes=10,
    dropout_rate=DROPOUT_RATE
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=0.00001
)

print("\nModel: Phase8ResNet18")
print("Optimizer: AdamW")
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Batch size:", BATCH_SIZE)
print("Maximum epochs:", EPOCHS)
print("Dropout:", DROPOUT_RATE)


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

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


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

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return running_loss / total, 100.0 * correct / total


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(metrics):

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)


# ============================================================
# TRAINING INITIALIZATION
# ============================================================

ARTIFACT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

history = []

best_accuracy = -1.0
best_epoch = 0

epochs_without_improvement = 0

metrics = {

    "experiment": "Phase 8 ResNet18 optimization",

    "architecture": "CIFAR10-ResNet18",

    "random_seed": SEED,

    "device": str(DEVICE),

    "training_samples": len(train_dataset),

    "validation_samples": len(validation_dataset),

    "batch_size": BATCH_SIZE,

    "maximum_epochs": EPOCHS,

    "learning_rate": LEARNING_RATE,

    "weight_decay": WEIGHT_DECAY,

    "dropout_rate": DROPOUT_RATE,

    "history": history

}


# ============================================================
# MAIN TRAINING LOOP
# ============================================================

print("\nStarting Phase 8 training...\n")

for epoch in range(EPOCHS):

    current_lr = optimizer.param_groups[0]["lr"]

    train_loss, train_accuracy = train_one_epoch()

    val_loss, val_accuracy = validate_model()

    scheduler.step()

    epoch_results = {

        "epoch": epoch + 1,

        "learning_rate": current_lr,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "validation_loss": val_loss,

        "validation_accuracy": val_accuracy

    }

    history.append(epoch_results)

    print("\n" + "=" * 65)
    print(f"Epoch [{epoch + 1}/{EPOCHS}]")
    print(f"Learning Rate: {current_lr:.7f}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy
        best_epoch = epoch + 1

        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": best_epoch,
                "validation_accuracy": best_accuracy,
                "random_seed": SEED,
                "class_names": train_base.classes,
                "normalization_mean": CIFAR_MEAN,
                "normalization_std": CIFAR_STD,
                "architecture": "Phase8ResNet18",
                "dropout_rate": DROPOUT_RATE
            },
            MODEL_PATH
        )

        print("\nNew best model checkpoint saved.")

    else:

        epochs_without_improvement += 1

    metrics["best_epoch"] = best_epoch
    metrics["best_validation_accuracy"] = best_accuracy
    metrics["completed_epochs"] = epoch + 1

    save_metrics(metrics)

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print("\nEarly stopping activated.")
        break


# ============================================================
# FINAL SUMMARY
# ============================================================

metrics["early_stopping_patience"] = EARLY_STOPPING_PATIENCE
metrics["training_status"] = "completed"

save_metrics(metrics)

print("\n" + "=" * 65)
print("PHASE 8 TRAINING COMPLETED")
print("=" * 65)

print("Best epoch:", best_epoch)

print(
    f"Best validation accuracy: {best_accuracy:.2f}%"
)

print("\nSaved model:")
print(MODEL_PATH)

print("\nSaved metrics:")
print(METRICS_PATH)

print("\nOriginal Phase 1 artifacts remain untouched.")
print("\nPhase 8 experiment finished successfully.")