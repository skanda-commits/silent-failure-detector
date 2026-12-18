import os
import sys
import json
import random

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

# --------------------------------------------------
# Project imports
# --------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

sys.path.insert(0, PROJECT_ROOT)

from src.model import SmallCNN
from src.data import get_datasets
from experiments.phase3.models_phase3 import DeeperCNN


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PHASE1_DIR = os.path.join(
    PROJECT_ROOT, "artifacts", "phase1"
)

PHASE3_DIR = os.path.join(
    PROJECT_ROOT, "artifacts", "phase3"
)

PHASE4_DIR = os.path.join(
    PROJECT_ROOT, "artifacts", "phase4"
)

os.makedirs(PHASE4_DIR, exist_ok=True)

MANIFEST_PATH = os.path.join(
    PHASE1_DIR, "split_manifest.json"
)

BATCH_SIZE = 128
RANDOM_SEED = 42
NUM_BINS = 15

DEVICE = torch.device("cpu")

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

torch.set_num_threads(4)


# --------------------------------------------------
# Load calibration data
# --------------------------------------------------

def load_calibration_data():

    print("\nLoading CIFAR-10 dataset...")

    train_dataset, _ = get_datasets(
        root=os.path.join(PROJECT_ROOT, "data")
    )

    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    indices = manifest["splits"]["threshold_calibration"]

    # Deterministically divide the 1500 samples.
    rng = np.random.default_rng(RANDOM_SEED)

    shuffled_indices = rng.permutation(indices)

    fit_indices = shuffled_indices[:750].tolist()
    evaluation_indices = shuffled_indices[750:].tolist()

    fit_dataset = Subset(train_dataset, fit_indices)
    evaluation_dataset = Subset(
        train_dataset, evaluation_indices
    )

    fit_loader = DataLoader(
        fit_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Temperature fitting samples:", len(fit_dataset))
    print("Calibration evaluation samples:", len(evaluation_dataset))

    return fit_loader, evaluation_loader


# --------------------------------------------------
# Extract model logits
# --------------------------------------------------

def extract_logits(model, loader):

    model.eval()

    all_logits = []
    all_labels = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(DEVICE)

            logits = model(images)

            all_logits.append(logits.cpu())
            all_labels.append(labels)

    return (
        torch.cat(all_logits),
        torch.cat(all_labels)
    )


# --------------------------------------------------
# Temperature scaling
# --------------------------------------------------

def fit_temperature(logits, labels):

    temperature = nn.Parameter(
        torch.ones(1, dtype=torch.float32)
    )

    optimizer = torch.optim.LBFGS(
        [temperature],
        lr=0.01,
        max_iter=100
    )

    criterion = nn.CrossEntropyLoss()

    def closure():

        optimizer.zero_grad()

        # Clamp to ensure a positive temperature.
        safe_temperature = torch.clamp(
            temperature, min=0.05, max=10.0
        )

        loss = criterion(
            logits / safe_temperature,
            labels
        )

        loss.backward()

        return loss

    optimizer.step(closure)

    return float(
        torch.clamp(
            temperature.detach(), min=0.05, max=10.0
        ).item()
    )


# --------------------------------------------------
# Calibration metrics
# --------------------------------------------------

def calculate_ece(probabilities, labels):

    confidences, predictions = probabilities.max(dim=1)

    accuracies = predictions.eq(labels).float()

    ece = 0.0

    bin_edges = torch.linspace(
        0.0, 1.0, NUM_BINS + 1
    )

    bin_data = []

    for i in range(NUM_BINS):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == 0:
            mask = (
                (confidences >= lower) &
                (confidences <= upper)
            )
        else:
            mask = (
                (confidences > lower) &
                (confidences <= upper)
            )

        if mask.sum() == 0:
            continue

        bin_accuracy = accuracies[mask].mean().item()

        bin_confidence = confidences[mask].mean().item()

        proportion = mask.float().mean().item()

        ece += proportion * abs(
            bin_accuracy - bin_confidence
        )

        bin_data.append({
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "accuracy": bin_accuracy,
            "confidence": bin_confidence,
            "samples": int(mask.sum())
        })

    return ece, bin_data


def calculate_brier_score(probabilities, labels):

    num_classes = probabilities.shape[1]

    one_hot = torch.nn.functional.one_hot(
        labels, num_classes=num_classes
    ).float()

    return torch.mean(
        torch.sum(
            (probabilities - one_hot) ** 2,
            dim=1
        )
    ).item()


def evaluate_probabilities(logits, labels, temperature):

    probabilities = torch.softmax(
        logits / temperature, dim=1
    )

    predictions = probabilities.argmax(dim=1)

    accuracy = (
        predictions == labels
    ).float().mean().item()

    nll = nn.CrossEntropyLoss()(
        logits / temperature, labels
    ).item()

    brier = calculate_brier_score(
        probabilities, labels
    )

    ece, bin_data = calculate_ece(
        probabilities, labels
    )

    return {
        "accuracy": accuracy,
        "accuracy_percent": accuracy * 100,
        "nll": nll,
        "brier_score": brier,
        "ece": ece,
        "ece_percent": ece * 100,
        "reliability_bins": bin_data
    }


# --------------------------------------------------
# Reliability diagram
# --------------------------------------------------

def save_reliability_diagram(
    model_name,
    before_bins,
    after_bins
):

    plt.figure(figsize=(8, 7))

    def plot_bins(bins, label):

        x = [item["confidence"] for item in bins]

        y = [item["accuracy"] for item in bins]

        plt.plot(
            x,
            y,
            marker="o",
            label=label
        )

    plot_bins(before_bins, "Before calibration")
    plot_bins(after_bins, "After calibration")

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.xlabel("Mean predicted confidence")
    plt.ylabel("Observed accuracy")

    plt.title(
        f"{model_name} Reliability Diagram"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    filename = (
        model_name.lower() + "_reliability_diagram.png"
    )

    path = os.path.join(PHASE4_DIR, filename)

    plt.savefig(path, dpi=200)
    plt.close()

    print("Saved reliability diagram:", path)


# --------------------------------------------------
# Evaluate one architecture
# --------------------------------------------------

def run_experiment(
    model_name,
    model,
    checkpoint_path,
    fit_loader,
    evaluation_loader
):

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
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

    # Extract logits from both separate partitions.
    fit_logits, fit_labels = extract_logits(
        model, fit_loader
    )

    eval_logits, eval_labels = extract_logits(
        model, evaluation_loader
    )

    # Fit temperature using fitting partition only.
    temperature = fit_temperature(
        fit_logits, fit_labels
    )

    print("Learned temperature:", round(temperature, 5))

    # Evaluate uncalibrated probabilities.
    before = evaluate_probabilities(
        eval_logits, eval_labels, 1.0
    )

    # Evaluate calibrated probabilities.
    after = evaluate_probabilities(
        eval_logits, eval_labels, temperature
    )

    print("\nBEFORE CALIBRATION")
    print("Accuracy:", round(before["accuracy_percent"], 2), "%")
    print("NLL:", round(before["nll"], 5))
    print("Brier score:", round(before["brier_score"], 5))
    print("ECE:", round(before["ece"], 5))

    print("\nAFTER CALIBRATION")
    print("Accuracy:", round(after["accuracy_percent"], 2), "%")
    print("NLL:", round(after["nll"], 5))
    print("Brier score:", round(after["brier_score"], 5))
    print("ECE:", round(after["ece"], 5))

    save_reliability_diagram(
        model_name,
        before["reliability_bins"],
        after["reliability_bins"]
    )

    return {
        "model": model_name,
        "temperature": temperature,
        "fitting_samples": len(fit_labels),
        "evaluation_samples": len(eval_labels),
        "before_calibration": before,
        "after_calibration": after
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("=" * 60)
    print("PHASE 4: PROBABILITY CALIBRATION")
    print("=" * 60)

    fit_loader, evaluation_loader = load_calibration_data()

    models = [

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

    for name, model, checkpoint_path in models:

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)

        results = run_experiment(
            name,
            model,
            checkpoint_path,
            fit_loader,
            evaluation_loader
        )

        all_results.append(results)

    output_path = os.path.join(
        PHASE4_DIR,
        "probability_calibration_results.json"
    )

    with open(output_path, "w") as f:

        json.dump(
            all_results,
            f,
            indent=4
        )

    print("\n" + "=" * 60)
    print("PHASE 4 CALIBRATION COMPLETED")
    print("=" * 60)

    print("Results saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
