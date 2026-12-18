import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "cifar10_c" / "extracted" / "CIFAR-10-C"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "phase2"

CORRUPTIONS = [
    "brightness",
    "contrast",
    "defocus_blur",
    "elastic_transform",
    "fog",
    "frost",
    "gaussian_blur",
    "gaussian_noise",
    "glass_blur",
    "impulse_noise",
    "jpeg_compression",
    "motion_blur",
    "pixelate",
    "saturate",
    "shot_noise",
    "snow",
    "spatter",
    "speckle_noise",
    "zoom_blur",
]

IMAGES_PER_SEVERITY = 10000
NUM_SEVERITIES = 5
TOTAL_LABELS = IMAGES_PER_SEVERITY * NUM_SEVERITIES
EXPECTED_IMAGE_SHAPE = (50000, 32, 32, 3)


def main():
    print("=" * 65)
    print("CIFAR-10-C DATASET VALIDATION")
    print("=" * 65)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels_path = DATA_DIR / "labels.npy"

    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels file: {labels_path}")

    labels = np.load(labels_path)

    print(f"\nLabels shape: {labels.shape}")
    print(f"Labels dtype: {labels.dtype}")

    if labels.shape != (TOTAL_LABELS,):
        raise ValueError(
            f"Expected labels shape {(TOTAL_LABELS,)}, "
            f"got {labels.shape}"
        )

    # CIFAR-10-C repeats the original 10,000 labels for
    # each of its five severity levels.
    reference_labels = labels[:IMAGES_PER_SEVERITY]

    for severity in range(NUM_SEVERITIES):
        start = severity * IMAGES_PER_SEVERITY
        end = start + IMAGES_PER_SEVERITY
        severity_labels = labels[start:end]

        if not np.array_equal(severity_labels, reference_labels):
            raise ValueError(
                f"Label sequence mismatch at severity {severity + 1}"
            )

    unique_labels, label_counts = np.unique(
        reference_labels, return_counts=True
    )

    if not np.array_equal(unique_labels, np.arange(10)):
        raise ValueError("Labels do not contain the expected classes 0-9.")

    if not np.all(label_counts == 1000):
        raise ValueError("Unexpected class distribution in labels.")

    print("Label classes: 0 through 9")
    print("Images per class per severity: 1000")
    print("Five repeated label sequences: VALID")

    print("\nChecking corruption files...")

    results = []
    missing_files = []

    for corruption in CORRUPTIONS:
        file_path = DATA_DIR / f"{corruption}.npy"

        if not file_path.exists():
            missing_files.append(corruption)
            print(f"MISSING: {corruption}.npy")
            continue

        images = np.load(file_path, mmap_mode="r")

        if images.shape != EXPECTED_IMAGE_SHAPE:
            raise ValueError(
                f"Invalid shape for {corruption}: {images.shape}"
            )

        if images.dtype != np.uint8:
            raise ValueError(
                f"Invalid dtype for {corruption}: {images.dtype}"
            )

        results.append({
            "corruption": corruption,
            "shape": list(images.shape),
            "dtype": str(images.dtype),
            "images_per_severity": IMAGES_PER_SEVERITY,
            "severity_levels": NUM_SEVERITIES,
        })

        print(
            f"VALID: {corruption:20s} "
            f"shape={images.shape}, dtype={images.dtype}"
        )

        del images

    if missing_files:
        raise FileNotFoundError(
            f"Missing corruption files: {missing_files}"
        )

    actual_files = list(DATA_DIR.glob("*.npy"))
    expected_file_count = len(CORRUPTIONS) + 1

    if len(actual_files) != expected_file_count:
        raise ValueError(
            f"Expected {expected_file_count} NPY files, "
            f"found {len(actual_files)}"
        )

    report = {
        "dataset": "CIFAR-10-C",
        "validation_status": "PASSED",
        "corruption_count": len(results),
        "severity_levels": NUM_SEVERITIES,
        "images_per_severity": IMAGES_PER_SEVERITY,
        "images_per_corruption": EXPECTED_IMAGE_SHAPE[0],
        "total_corrupted_images": (
            len(results) * EXPECTED_IMAGE_SHAPE[0]
        ),
        "labels_shape": list(labels.shape),
        "images_per_class_per_severity": 1000,
        "corruptions": results,
    }

    report_path = OUTPUT_DIR / "cifar10_c_validation.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("VALIDATION PASSED")
    print("=" * 65)
    print(f"Corruption types:       {len(results)}")
    print(f"Severity levels:        {NUM_SEVERITIES}")
    print(f"Images per corruption:  {EXPECTED_IMAGE_SHAPE[0]:,}")
    print(f"Total corrupted images: {report['total_corrupted_images']:,}")
    print(f"Validation report:      {report_path}")


if __name__ == "__main__":
    main()