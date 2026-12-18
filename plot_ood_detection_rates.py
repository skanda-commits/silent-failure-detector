import json
import matplotlib.pyplot as plt
import numpy as np

# Load evaluation results
with open("artifacts/ood_evaluation_results.json", "r") as f:
    results = json.load(f)

methods = [
    "Nearest-Neighbour",
    "Mahalanobis",
    "MSP",
    "Combined Distance"
]

keys = [
    "nearest_neighbour",
    "mahalanobis",
    "msp",
    "combined_distance"
]

fpr = [
    results[k]["false_positive_rate"] * 100
    for k in keys
]

recall = [
    results[k]["ood_recall"] * 100
    for k in keys
]

x = np.arange(len(methods))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    fpr,
    width,
    label="False Positive Rate"
)

plt.bar(
    x + width / 2,
    recall,
    width,
    label="OOD Recall"
)

plt.xticks(x, methods, rotation=12)
plt.ylabel("Percentage (%)")
plt.title("OOD Detection: False Positive Rate vs Recall")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "artifacts/ood_detection_rates.png",
    dpi=300
)

plt.show()

print("Graph saved: artifacts/ood_detection_rates.png")