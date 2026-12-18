import os
import sys
import json
import time
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

# --------------------------------------------------
# Project paths and imports
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

sys.path.insert(0, PROJECT_ROOT)

from src.model import SmallCNN
from src.data import get_datasets
from experiments.phase3.models_phase3 import DeeperCNN

ARTIFACT_DIR = os.path.join(PROJECT_ROOT, "artifacts")
PHASE1_DIR = os.path.join(ARTIFACT_DIR, "phase1")
PHASE3_DIR = os.path.join(ARTIFACT_DIR, "phase3")

MANIFEST_PATH = os.path.join(
    PHASE1_DIR, "split_manifest.json"
)

BATCH_SIZE = 128
NUM_WORKERS = 0
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
torch.set_num_threads(4)

DEVICE = torch.device("cpu")


# --------------------------------------------------
# Load validation dataset
# --------------------------------------------------

def load_validation_data():

    print("\nLoading CIFAR-10 dataset...")

    train_dataset, _ = get_datasets(
        root=os.path.join(PROJECT_ROOT, "data")
    )

    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    validation_indices = manifest["splits"]["cnn_validation"]

    validation_dataset = Subset(
        train_dataset,
        validation_indices
    )

    loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False
    )

    print("Validation samples:", len(validation_dataset))

    return loader


# --------------------------------------------------
# Model evaluation
# --------------------------------------------------

def evaluate_model(name, model, checkpoint_path, loader):

    print("\n" + "=" * 60)
    print("Evaluating:", name)
    print("=" * 60)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss = 0.0
    correct = 0
    total = 0

    # Count trainable parameters
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # Checkpoint size
    checkpoint_size_mb = (
        os.path.getsize(checkpoint_path) / (1024 ** 2)
    )

    # Warm-up
    with torch.inference_mode():

        for images, _ in list(loader)[:2]:

            images = images.to(DEVICE)
            model(images)

    # Actual evaluation
    start_time = time.perf_counter()

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    elapsed_time = time.perf_counter() - start_time

    accuracy = correct / total
    average_loss = total_loss / total

    time_per_image_ms = (
        elapsed_time / total
    ) * 1000

    throughput = total / elapsed_time

    results = {
        "model": name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "validation_samples": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100,
        "loss": average_loss,
        "trainable_parameters": parameters,
        "checkpoint_size_mb": checkpoint_size_mb,
        "inference_time_seconds": elapsed_time,
        "inference_time_per_image_ms": time_per_image_ms,
        "images_per_second": throughput
    }

    print("\nResults:")
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Loss:", round(average_loss, 4))
    print("Parameters:", f"{parameters:,}")
    print("Checkpoint size:", round(checkpoint_size_mb, 2), "MB")
    print("Inference time:", round(elapsed_time, 2), "seconds")
    print("Time per image:", round(time_per_image_ms, 4), "ms")
    print("Throughput:", round(throughput, 2), "images/sec")

    return results


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    print("=" * 60)
    print("PHASE 3: ARCHITECTURE COMPARISON")
    print("=" * 60)

    loader = load_validation_data()

    models_to_evaluate = [

        (
            "SmallCNN",
            SmallCNN(num_classes=10),
            os.path.join(
                PHASE1_DIR,
                "base_model_phase1.pt"
            )
        ),

        (
            "DeeperCNN",
            DeeperCNN(num_classes=10),
            os.path.join(
                PHASE3_DIR,
                "deeper_cnn_phase3.pt"
            )
        )
    ]

    all_results = []

    for name, model, checkpoint_path in models_to_evaluate:

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)

        results = evaluate_model(
            name,
            model,
            checkpoint_path,
            loader
        )

        all_results.append(results)

    # Save JSON results
    json_path = os.path.join(
        PHASE3_DIR,
        "architecture_comparison_results.json"
    )

    with open(json_path, "w") as f:

        json.dump(
            all_results,
            f,
            indent=4
        )

    # Save CSV results
    import csv

    csv_path = os.path.join(
        PHASE3_DIR,
        "architecture_comparison_results.csv"
    )

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    # Final comparison
    print("\n" + "=" * 60)
    print("FINAL ARCHITECTURE COMPARISON")
    print("=" * 60)

    print(
        f"{'Model':<15}"
        f"{'Accuracy':<15}"
        f"{'Loss':<12}"
        f"{'Parameters':<18}"
        f"{'Images/sec':<15}"
    )

    for result in all_results:

        print(
            f"{result['model']:<15}"
            f"{result['accuracy_percent']:.2f}%{'':<10}"
            f"{result['loss']:<12.4f}"
            f"{result['trainable_parameters']:<18,}"
            f"{result['images_per_second']:<15.2f}"
        )

    print("\nResults saved:")
    print(json_path)
    print(csv_path)

    print("\nArchitecture comparison completed successfully.")


if __name__ == "__main__":
    main()
