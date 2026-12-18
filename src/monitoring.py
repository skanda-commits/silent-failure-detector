import numpy as np
import torch

from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import LedoitWolf


# ==========================================
# 1. BUILD EMBEDDING REFERENCE INDEX
# ==========================================

def build_embedding_index(model, loader, device, max_items=10000):
    """
    Build a nearest-neighbour index using training embeddings.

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

                _, emb = model(
                    x,
                    return_embedding=True
                )

                chunks.append(
                    emb.cpu().numpy()
                )

                seen += len(x)

                if seen >= max_items:
                    break

        if not chunks:
            raise ValueError(
                "No images found in the provided DataLoader."
            )

        reference = np.concatenate(
            chunks,
            axis=0
        )[:max_items]

        nn_index = NearestNeighbors(
            n_neighbors=1,
            metric="euclidean"
        )

        nn_index.fit(reference)

        return nn_index, reference

    finally:
        model.train(was_training)


# ==========================================
# 2. FIT MAHALANOBIS REFERENCE DISTRIBUTION
# ==========================================

def fit_mahalanobis(reference):
    """
    Fit a Gaussian reference distribution to CNN embeddings.

    LedoitWolf covariance estimation provides a more stable
    covariance estimate for high-dimensional embeddings.

    Returns:
        Dictionary containing mean and precision matrix.
    """

    reference = np.asarray(
        reference,
        dtype=np.float64
    )

    if reference.ndim != 2:
        raise ValueError(
            "Reference embeddings must be a 2D array."
        )

    if len(reference) < 2:
        raise ValueError(
            "At least two reference embeddings are required."
        )

    estimator = LedoitWolf()

    estimator.fit(reference)

    stats = {
        "mean": estimator.location_,
        "precision": estimator.precision_
    }

    return stats


# ==========================================
# 3. CALCULATE MAHALANOBIS DISTANCE
# ==========================================

def calculate_mahalanobis(embeddings, stats):
    """
    Calculate Mahalanobis distance for CNN embeddings.

    Larger values indicate embeddings that are farther
    from the estimated reference distribution.
    """

    embeddings = np.asarray(
        embeddings,
        dtype=np.float64
    )

    mean = stats["mean"]
    precision = stats["precision"]

    difference = embeddings - mean

    squared_distance = np.einsum(
        "bi,ij,bj->b",
        difference,
        precision,
        difference
    )

    # Protect against tiny negative numerical errors.
    squared_distance = np.maximum(
        squared_distance,
        0.0
    )

    return np.sqrt(squared_distance)


# ==========================================
# 4. EXTRACT MONITORING SIGNALS
# ==========================================

def extract_signals(
    model,
    x,
    nn_index,
    device,
    mc_passes=8,
    mahalanobis_stats=None
):
    """
    Extract monitoring signals without needing true labels.

    Signals:
        1. Predictive entropy
        2. Low confidence
        3. MC dropout variance
        4. Stochastic disagreement
        5. Nearest-neighbour embedding distance
        6. Mahalanobis embedding distance

    The sixth signal is included only when
    mahalanobis_stats is provided.
    """

    if mc_passes < 1:
        raise ValueError(
            "mc_passes must be at least 1."
        )

    was_training = model.training

    try:

        x = x.to(device)

        # ----------------------------------
        # A. Deterministic embedding extraction
        # ----------------------------------

        model.eval()

        with torch.no_grad():

            _, embeddings = model(
                x,
                return_embedding=True
            )

            embeddings = embeddings.cpu().numpy()


        # ----------------------------------
        # B. MC Dropout predictions
        # ----------------------------------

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

        probs = np.stack(
            probs_list,
            axis=0
        )

        mean_probs = probs.mean(axis=0)

        # ----------------------------------
        # C. Predictive entropy
        # ----------------------------------

        eps = 1e-10

        entropy = -(
            mean_probs * np.log(mean_probs + eps)
        ).sum(axis=1)

        # ----------------------------------
        # D. Low confidence
        # ----------------------------------

        max_confidence = mean_probs.max(axis=1)

        low_confidence = (
            1.0 - max_confidence
        )

        # ----------------------------------
        # E. MC dropout variance
        # ----------------------------------

        variance = probs.var(
            axis=0
        ).mean(axis=1)

        # ----------------------------------
        # F. Stochastic disagreement
        # ----------------------------------

        pass_predictions = probs.argmax(axis=2)

        majority = mean_probs.argmax(axis=1)

        disagreement = (
            pass_predictions != majority[None, :]
        ).mean(axis=0)

        # ----------------------------------
        # G. Nearest-neighbour distance
        # ----------------------------------

        nn_distances = nn_index.kneighbors(
            embeddings,
            return_distance=True
        )[0][:, 0]

        # ----------------------------------
        # H. Combine monitoring signals
        # ----------------------------------

        signal_list = [
            entropy,
            low_confidence,
            variance,
            disagreement,
            nn_distances
        ]

        # Add Mahalanobis distance when available.
        if mahalanobis_stats is not None:

            mahalanobis_distances = (
                calculate_mahalanobis(
                    embeddings,
                    mahalanobis_stats
                )
            )

            signal_list.append(
                mahalanobis_distances
            )

        features = np.column_stack(
            signal_list
        )

        return features, mean_probs

    finally:

        model.train(was_training)


# ==========================================
# 5. MONITORING SIGNAL NAMES
# ==========================================

SIGNAL_NAMES = [
    "entropy",
    "low_confidence",
    "mc_dropout_variance",
    "stochastic_disagreement",
    "embedding_distance",
    "mahalanobis_distance"
]