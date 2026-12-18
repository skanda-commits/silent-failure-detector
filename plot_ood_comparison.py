import json
import matplotlib.pyplot as plt
from pathlib import Path

# Load evaluation results
results_path = Path("artifacts/ood_evaluation_results.json")

with open(results_path, "r") as f:
    results = json.load(f)

# Extract AUROC values
methods = ["Nearest-Neighbour", "Mahalanobis", "MSP"]

auroc_values = [
    results["nearest_neighbour"]["auroc"],
    results["mahalanobis"]["auroc"],
    results["msp"]["auroc"]
]

# Create comparison chart
plt.figure(figsize=(9, 5))

bars = plt.bar(methods, auroc_values)

plt.axhline(
    y=0.5,
    linestyle="--",
    label="Random ranking (AUROC = 0.5)"
)

plt.ylim(0, 1)
plt.ylabel("AUROC")
plt.xlabel("OOD Detection Method")
plt.title("OOD Detection Performance Comparison")

plt.legend()
plt.grid(axis="y", alpha=0.3)

# Add values above bars
for bar, value in zip(bars, auroc_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value:.4f}",
        ha="center"
    )

plt.tight_layout()

# Save graph
output_path = Path("artifacts/ood_auroc_comparison.png")

plt.savefig(output_path, dpi=300)

plt.show()

print("Graph saved successfully:", output_path)