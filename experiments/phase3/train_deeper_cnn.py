import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import tensor_transform
from experiments.phase3.models_phase3 import DeeperCNN

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "phase3"
MANIFEST_PATH = PROJECT_ROOT / "artifacts" / "phase1" / "split_manifest.json"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = ARTIFACT_DIR / "deeper_cnn_phase3.pt"
METRICS_PATH = ARTIFACT_DIR / "deeper_cnn_training_metrics.json"

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_WORKERS = 0

DEVICE = torch.device("cpu")

# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    print("\nLoading CIFAR-10 dataset...")

    with open(MANIFEST_PATH, "r") as file:
        manifest = json.load(file)

    train_indices = manifest["splits"]["cnn_train"]
    validation_indices = manifest["splits"]["cnn_validation"]

    dataset = datasets.CIFAR10(
        root=str(PROJECT_ROOT / "data"),
        train=True,
        download=True,
        transform=tensor_transform(),
    )

    train_dataset = Subset(dataset, train_indices)
    validation_dataset = Subset(dataset, validation_indices)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    print("Training images:", len(train_dataset))
    print("Validation images:", len(validation_dataset))

    return train_loader, validation_loader


# --------------------------------------------------
# TRAIN ONE EPOCH
# --------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            running_loss += loss.item() * images.size(0)

            predictions = logits.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    validation_loss = running_loss / total
    validation_accuracy = correct / total

    return validation_loss, validation_accuracy


# --------------------------------------------------
# MAIN TRAINING PIPELINE
# --------------------------------------------------

def main():

    set_seed(SEED)

    torch.set_num_threads(4)

    print("=" * 60)
    print("PHASE 3 - DEEPERCNN TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    train_loader, validation_loader = load_data()

    model = DeeperCNN(num_classes=10).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_validation_accuracy = 0.0
    best_epoch = 0

    history = []

    training_start = time.time()

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        validation_loss, validation_accuracy = evaluate(
            model,
            validation_loader,
            criterion,
        )

        epoch_time = time.time() - epoch_start

        print(
            f"\nEpoch [{epoch}/{EPOCHS}]"
            f"\nTrain Loss: {train_loss:.4f}"
            f"\nTrain Accuracy: {train_accuracy * 100:.2f}%"
            f"\nValidation Loss: {validation_loss:.4f}"
            f"\nValidation Accuracy: {validation_accuracy * 100:.2f}%"
            f"\nEpoch Time: {epoch_time:.2f} seconds"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "epoch_time_seconds": epoch_time,
        })

        # Save the best checkpoint using validation accuracy.
        if validation_accuracy > best_validation_accuracy:

            best_validation_accuracy = validation_accuracy
            best_epoch = epoch

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "architecture": "DeeperCNN",
                "epoch": epoch,
                "validation_accuracy": validation_accuracy,
                "random_seed": SEED,
                "class_names": [
                    "airplane", "automobile", "bird", "cat", "deer",
                    "dog", "frog", "horse", "ship", "truck"
                ],
                "normalization_mean": [0.4914, 0.4822, 0.4465],
                "normalization_std": [0.2470, 0.2435, 0.2616],
            }

            torch.save(checkpoint, CHECKPOINT_PATH)

            print("Best checkpoint saved.")

    total_training_time = time.time() - training_start

    # --------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------

    metrics = {
        "architecture": "DeeperCNN",
        "random_seed": SEED,
        "epochs_completed": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "training_samples": 40000,
        "validation_samples": 4000,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "total_training_time_seconds": total_training_time,
        "device": str(DEVICE),
        "history": history,
    }

    with open(METRICS_PATH, "w") as file:
        json.dump(metrics, file, indent=4)

    print("\n" + "=" * 60)
    print("DEEPERCNN TRAINING COMPLETE")
    print("=" * 60)

    print("Best epoch:", best_epoch)
    print(
        "Best validation accuracy:",
        f"{best_validation_accuracy * 100:.2f}%"
    )

    print(
        "Total training time:",
        f"{total_training_time / 60:.2f} minutes"
    )

    print("\nCheckpoint:", CHECKPOINT_PATH)
    print("Metrics:", METRICS_PATH)


if __name__ == "__main__":
    main()