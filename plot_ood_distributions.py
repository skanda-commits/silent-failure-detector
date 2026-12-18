import json
import joblib
import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.model import SmallCNN


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

print("Loading datasets...")

id_dataset = datasets.CIFAR10(
    "./data", train=False, download=True, transform=transform
)

ood_dataset = datasets.CIFAR100(
    "./data", train=False, download=True, transform=transform
)

id_loader = DataLoader(id_dataset, batch_size=BATCH_SIZE)
ood_loader = DataLoader(ood_dataset, batch_size=BATCH_SIZE)


print("Loading model...")

model = SmallCNN(num_classes=10).to(DEVICE)

checkpoint = torch.load(
    "artifacts/base_model.pt",
    map_location=DEVICE
)

if "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.eval()


print("Loading monitoring artifacts...")

nn_index = joblib.load("artifacts/embedding_index.joblib")

maha_stats = joblib.load("artifacts/mahalanobis_stats.joblib")

with open("artifacts/thresholds.json") as f:
    thresholds = json.load(f)


def get_distances(loader):

    nn_values = []
    maha_values = []

    with torch.no_grad():

        for images, _ in loader:

            images = images.to(DEVICE)

            _, embeddings = model(
                images,
                return_embedding=True
            )

            embeddings = embeddings.cpu().numpy()

            distances, _ = nn_index.kneighbors(embeddings)

            nn_values.extend(distances[:, 0])

            difference = embeddings - maha_stats["mean"]

            maha_squared = np.einsum(
                "bi,ij,bj->b",
                difference,
                maha_stats["precision"],
                difference
            )

            maha_values.extend(
                np.sqrt(np.maximum(maha_squared, 0))
            )

    return np.array(nn_values), np.array(maha_values)


print("Calculating CIFAR-10 distances...")

id_nn, id_maha = get_distances(id_loader)

print("Calculating CIFAR-100 distances...")

ood_nn, ood_maha = get_distances(ood_loader)


# Nearest-neighbour distribution

plt.figure(figsize=(10, 6))

plt.hist(id_nn, bins=60, alpha=0.6, density=True, label="CIFAR-10")
plt.hist(ood_nn, bins=60, alpha=0.6, density=True, label="CIFAR-100")

plt.axvline(
    thresholds["ood_distance_threshold"],
    linestyle="--",
    label="OOD Threshold"
)

plt.xlabel("Nearest-Neighbour Distance")
plt.ylabel("Density")
plt.title("Nearest-Neighbour OOD Distance Distribution")
plt.legend()
plt.tight_layout()

plt.savefig("artifacts/nn_ood_distribution.png")
plt.close()


# Mahalanobis distribution

plt.figure(figsize=(10, 6))

plt.hist(id_maha, bins=60, alpha=0.6, density=True, label="CIFAR-10")
plt.hist(ood_maha, bins=60, alpha=0.6, density=True, label="CIFAR-100")

plt.axvline(
    thresholds["mahalanobis_ood_threshold"],
    linestyle="--",
    label="OOD Threshold"
)

plt.xlabel("Mahalanobis Distance")
plt.ylabel("Density")
plt.title("Mahalanobis OOD Distance Distribution")
plt.legend()
plt.tight_layout()

plt.savefig("artifacts/mahalanobis_ood_distribution.png")
plt.close()


print("\nGraphs saved successfully!")
print("artifacts/nn_ood_distribution.png")
print("artifacts/mahalanobis_ood_distribution.png")