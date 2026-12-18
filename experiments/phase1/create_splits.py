import json
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision.datasets import CIFAR10


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

DATA_ROOT = "data"

OUTPUT_FILE = Path(
    "artifacts/phase1/split_manifest.json"
)

SPLIT_SIZES = {
    "cnn_train": 40000,
    "cnn_validation": 4000,
    "watchdog_train": 3000,
    "watchdog_validation": 1500,
    "threshold_calibration": 1500,
}

TOTAL_SAMPLES = 50000


# ============================================================
# LOAD CIFAR-10
# ============================================================

print("\nLoading CIFAR-10 training dataset...")

dataset = CIFAR10(
    root=DATA_ROOT,
    train=True,
    download=False
)

labels = np.array(dataset.targets)

indices = np.arange(len(dataset))

print("Total samples:", len(dataset))
print("Number of classes:", len(dataset.classes))


# ============================================================
# CREATE STRATIFIED DATASET SPLITS
# ============================================================

remaining = indices.copy()

splits = {}

for position, (name, size) in enumerate(SPLIT_SIZES.items()):

    print(f"\nCreating partition: {name}")

    # Assign all remaining samples to the final partition.
    if position == len(SPLIT_SIZES) - 1:

        selected = remaining.copy()
        remaining = np.array([], dtype=int)

    else:

        remaining_labels = labels[remaining]

        selected, remaining = train_test_split(
            remaining,
            train_size=size,
            random_state=SEED + position,
            stratify=remaining_labels
        )

    splits[name] = selected


# ============================================================
# VERIFY SPLIT SIZES
# ============================================================

print("\n" + "=" * 60)
print("DATASET SPLIT SUMMARY")
print("=" * 60)

for name, selected in splits.items():

    print(f"{name:25s}: {len(selected):6d} samples")

    assert len(selected) == SPLIT_SIZES[name]


# ============================================================
# VERIFY NO OVERLAPPING INDICES
# ============================================================

all_indices = np.concatenate(
    list(splits.values())
)

assert len(all_indices) == TOTAL_SAMPLES

assert len(np.unique(all_indices)) == TOTAL_SAMPLES

assert np.array_equal(
    np.sort(all_indices),
    indices
)

print("\nNo overlapping indices detected.")

print("All 50,000 training samples accounted for.")


# ============================================================
# VERIFY CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

class_names = dataset.classes

class_distribution = {}

for name, selected in splits.items():

    counts = Counter(labels[selected])

    class_distribution[name] = {
        class_names[class_id]: counts[class_id]
        for class_id in range(len(class_names))
    }

    print(f"\n{name}")

    for class_name in class_names:

        print(
            f"  {class_name:12s}: "
            f"{counts[class_names.index(class_name)]}"
        )


# ============================================================
# CREATE REPRODUCIBLE SPLIT MANIFEST
# ============================================================

manifest = {

    "dataset": "CIFAR-10",

    "dataset_description": (
        "Original CIFAR-10 training dataset"
    ),

    "random_seed": SEED,

    "total_training_samples": TOTAL_SAMPLES,

    "official_test_samples": 10000,

    "official_test_used_during_development": False,

    "split_sizes": SPLIT_SIZES,

    "splits": {
        name: selected.tolist()
        for name, selected in splits.items()
    },

    "class_names": class_names,

    "class_distribution": class_distribution
}


# ============================================================
# SAVE MANIFEST
# ============================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        manifest,
        file,
        indent=4
    )


# ============================================================
# FINAL VERIFICATION
# ============================================================

with open(
    OUTPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    saved_manifest = json.load(file)

assert saved_manifest["total_training_samples"] == 50000

assert len(saved_manifest["splits"]) == 5

print("\n" + "=" * 60)
print("DATASET SPLITTING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nSaved manifest:")
print(OUTPUT_FILE)

print("\nRandom seed:", SEED)

print("Number of partitions:", len(splits))

print("Total samples:", TOTAL_SAMPLES)

print("\nAll verification checks passed.")