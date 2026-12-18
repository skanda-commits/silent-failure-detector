import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


def build_embedding_index(model, loader, device, max_items=10000):
    """
    Build a nearest-neighbour index using training image embeddings.

    Args:
        model: Trained CNN model.
        loader: DataLoader containing training images.
        device: CPU or CUDA device.
        max_items: Maximum number of embeddings to index.

    Returns:
        nn_index: Fitted nearest-neighbour index.
        reference: Reference embeddings.
    """

    was_training = model.training

    try:
        model.eval()

        chunks = []
        seen = 0

        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)

                _, emb = model(x, return_embedding=True)

                chunks.append(emb.cpu().numpy())
                seen += len(x)

                if seen >= max_items:
                    break

        if not chunks:
            raise ValueError("No images found in the provided DataLoader.")

        reference = np.concatenate(chunks, axis=0)[:max_items]

        nn_index = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean"
        )

        nn_index.fit(reference)

        return nn_index, reference

    finally:
        model.train(was_training)


def extract_signals(model, x, nn_index, device, mc_passes=8):
    """
    Extract monitoring signals without needing the true label.

    Signals:
        1. Predictive entropy
        2. Low confidence
        3. MC dropout variance
        4. Stochastic disagreement
        5. Embedding distance
    """

    if mc_passes < 1:
        raise ValueError("mc_passes must be at least 1.")

    was_training = model.training

    try:
        x = x.to(device)

        # Step 1: Extract deterministic embeddings.
        # Dropout is disabled so embeddings match the reference index.
        model.eval()

        with torch.no_grad():
            _, embeddings = model(
                x,
                return_embedding=True
            )

            embeddings = embeddings.cpu().numpy()

        # Step 2: Enable dropout for stochastic predictions.
        model.train()

        probs_list = []

        with torch.no_grad():
            for _ in range(mc_passes):
                logits = model(x)

                probabilities = torch.softmax(
                    logits,
                    dim=1
                )

                probs_list.append(
                    probabilities.cpu().numpy()
                )

        # Shape: passes x batch_size x classes
        probs = np.stack(probs_list, axis=0)

        # Average prediction probabilities.
        mean_probs = probs.mean(axis=0)

        # Step 3: Calculate monitoring signals.
        eps = 1e-10

        # Predictive entropy
        entropy = -(
            mean_probs * np.log(mean_probs + eps)
        ).sum(axis=1)

        # Low confidence
        max_confidence = mean_probs.max(axis=1)
        low_confidence = 1.0 - max_confidence

        # MC dropout variance
        variance = probs.var(
            axis=0
        ).mean(axis=1)

        # Stochastic disagreement
        pass_predictions = probs.argmax(axis=2)
        majority = mean_probs.argmax(axis=1)

        disagreement = (
            pass_predictions != majority[None, :]
        ).mean(axis=0)

        # Embedding distance from nearest training example
        distances = nn_index.kneighbors(
            embeddings,
            return_distance=True
        )[0][:, 0]

        # Combine all five signals.
        features = np.column_stack([
            entropy,
            low_confidence,
            variance,
            disagreement,
            distances
        ])

        return features, mean_probs

    finally:
        # Restore the model's original state.
        model.train(was_training)


# Names of the five monitoring signals.
SIGNAL_NAMES = [
    "entropy",
    "low_confidence",
    "mc_dropout_variance",
    "stochastic_disagreement",
    "embedding_distance"
]
