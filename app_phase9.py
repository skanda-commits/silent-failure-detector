import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch

from PIL import Image
from torchvision import transforms

from torch import nn

from experiments.phase3.models_phase3 import DeeperCNN


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

PHASE8_DIR = PROJECT_DIR / "artifacts" / "phase8"
PHASE9_DIR = PROJECT_DIR / "artifacts" / "phase9"

MODEL_PATH = PHASE8_DIR / "deeper_cnn_phase8_best.pt"

WATCHDOG_PATH = PHASE9_DIR / "watchdog_phase9.joblib"

NN_INDEX_PATH = PHASE9_DIR / "embedding_index_phase9.joblib"

MAHALANOBIS_PATH = (
    PHASE9_DIR / "mahalanobis_stats_phase9.joblib"
)

THRESHOLD_PATH = (
    PHASE9_DIR / "watchdog_threshold_phase9.json"
)

MC_PASSES = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SIGNAL_NAMES = [
    "entropy",
    "low_confidence",
    "mc_dropout_variance",
    "stochastic_disagreement",
    "embedding_distance",
    "mahalanobis_distance"
]


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Silent Failure Detector | Phase 9",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Silent Failure Detector")

st.subheader(
    "Phase 9 — DeeperCNN Reliability Monitoring"
)

st.markdown(
    """
    An intelligent monitoring system that evaluates CNN predictions
    and estimates the probability that the classifier is incorrect.

    The system combines DeeperCNN, Monte Carlo Dropout,
    embedding-based monitoring and an XGBoost watchdog.
    """
)

st.divider()


# ============================================================
# 3. LOAD MODEL AND MONITORING ARTIFACTS
# ============================================================

@st.cache_resource
def load_artifacts():

    required_files = [
        MODEL_PATH,
        WATCHDOG_PATH,
        NN_INDEX_PATH,
        MAHALANOBIS_PATH,
        THRESHOLD_PATH
    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Required artifact missing: {path}"
            )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    model = DeeperCNN(
        num_classes=10
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    watchdog = joblib.load(
        WATCHDOG_PATH
    )

    nn_index = joblib.load(
        NN_INDEX_PATH
    )

    mahalanobis_stats = joblib.load(
        MAHALANOBIS_PATH
    )

    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        threshold_info = json.load(file)

    mean = tuple(
        checkpoint["normalization_mean"]
    )

    std = tuple(
        checkpoint["normalization_std"]
    )

    class_names = checkpoint["class_names"]

    image_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    explainer = shap.TreeExplainer(
        watchdog
    )

    return (
        model,
        watchdog,
        nn_index,
        mahalanobis_stats,
        threshold_info,
        image_transform,
        class_names,
        checkpoint,
        explainer
    )


try:

    (
        model,
        watchdog,
        nn_index,
        mahalanobis_stats,
        threshold_info,
        image_transform,
        CLASS_NAMES,
        checkpoint,
        shap_explainer

    ) = load_artifacts()

except Exception as error:

    st.error(
        f"Unable to load Phase 9 artifacts: {error}"
    )

    st.stop()


FAILURE_THRESHOLD = float(
    threshold_info["threshold"]
)


# ============================================================
# 4. MODEL INFORMATION
# ============================================================

with st.expander(
    "Model and experiment configuration",
    expanded=False
):

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "CNN Architecture",
        "DeeperCNN"
    )

    col2.metric(
        "Best Epoch",
        checkpoint["epoch"]
    )

    col3.metric(
        "Validation Accuracy",
        f"{checkpoint['validation_accuracy'] * 100:.2f}%"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Watchdog",
        "XGBoost"
    )

    col2.metric(
        "MC Dropout Passes",
        MC_PASSES
    )

    col3.metric(
        "Failure Threshold",
        f"{FAILURE_THRESHOLD:.4f}"
    )

    st.caption(
        f"Inference device: {DEVICE}"
    )

    st.caption(
        "Reference embeddings: 10,000 | Embedding dimensions: 256"
    )


st.divider()


# ============================================================
# 5. MAHALANOBIS DISTANCE
# ============================================================

def calculate_mahalanobis(embeddings):

    embeddings = np.asarray(
        embeddings,
        dtype=np.float64
    )

    difference = (
        embeddings - mahalanobis_stats["mean"]
    )

    squared_distance = np.einsum(
        "bi,ij,bj->b",
        difference,
        mahalanobis_stats["precision"],
        difference
    )

    squared_distance = np.maximum(
        squared_distance,
        0.0
    )

    return np.sqrt(
        squared_distance
    )


# ============================================================
# 6. EXTRACT SIX MONITORING SIGNALS
# ============================================================

def extract_signals(image_tensor):

    image_tensor = image_tensor.to(
        DEVICE
    )

    # ----------------------------------------
    # Deterministic embedding
    # ----------------------------------------

    model.eval()

    with torch.inference_mode():

        _, embedding = model(
            image_tensor,
            return_embedding=True
        )

    embedding_np = embedding.cpu().numpy()

    # ----------------------------------------
    # MC Dropout
    # ----------------------------------------

    model.eval()

    for module in model.modules():

        if isinstance(module, nn.Dropout):

            module.train()

    probabilities_list = []

    with torch.inference_mode():

        for _ in range(MC_PASSES):

            logits = model(
                image_tensor
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            probabilities_list.append(
                probabilities.cpu().numpy()
            )

    model.eval()

    probabilities = np.stack(
        probabilities_list,
        axis=0
    )

    mean_probabilities = probabilities.mean(
        axis=0
    )

    # ----------------------------------------
    # Predictive entropy
    # ----------------------------------------

    epsilon = 1e-10

    entropy = -(
        mean_probabilities *
        np.log(mean_probabilities + epsilon)
    ).sum(axis=1)

    # ----------------------------------------
    # Low confidence
    # ----------------------------------------

    max_confidence = mean_probabilities.max(
        axis=1
    )

    low_confidence = (
        1.0 - max_confidence
    )

    # ----------------------------------------
    # MC Dropout variance
    # ----------------------------------------

    variance = probabilities.var(
        axis=0
    ).mean(axis=1)

    # ----------------------------------------
    # Stochastic disagreement
    # ----------------------------------------

    pass_predictions = probabilities.argmax(
        axis=2
    )

    majority_predictions = mean_probabilities.argmax(
        axis=1
    )

    disagreement = (
        pass_predictions != majority_predictions[None, :]
    ).mean(axis=0)

    # ----------------------------------------
    # Nearest-neighbour distance
    # ----------------------------------------

    nn_distances = nn_index.kneighbors(
        embedding_np,
        return_distance=True
    )[0][:, 0]

    # ----------------------------------------
    # Mahalanobis distance
    # ----------------------------------------

    mahalanobis_distances = calculate_mahalanobis(
        embedding_np
    )

    # ----------------------------------------
    # Combine features
    # ----------------------------------------

    features = np.column_stack([
        entropy,
        low_confidence,
        variance,
        disagreement,
        nn_distances,
        mahalanobis_distances
    ])

    return features, mean_probabilities


# ============================================================
# 7. IMAGE UPLOAD
# ============================================================

st.header("1. Upload an Image")

st.markdown(
    """
    Upload an image to evaluate its classification and reliability.

    The classifier was trained on CIFAR-10 images.
    For meaningful results, use images resembling CIFAR-10
    categories and containing a clearly visible object.
    """
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info(
        "Upload an image to begin reliability analysis."
    )

    st.stop()


image = Image.open(
    uploaded_file
).convert("RGB")

image_tensor = image_transform(
    image
).unsqueeze(0)

col1, col2 = st.columns([1, 2])

with col1:

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

with col2:

    st.markdown("### Image information")

    st.write(
        f"Original dimensions: {image.width} × {image.height}"
    )

    st.write(
        "Model input: 32 × 32 RGB"
    )

    st.write(
        "Preprocessing: CIFAR-10 normalization"
    )


# ============================================================
# 8. CNN PREDICTION AND SIGNAL EXTRACTION
# ============================================================

st.divider()

st.header("2. CNN Prediction and Monitoring")

with st.spinner(
    "Running DeeperCNN and extracting monitoring signals..."
):

    features, mean_probabilities = extract_signals(
        image_tensor
    )


predicted_class_index = int(
    mean_probabilities[0].argmax()
)

predicted_class = CLASS_NAMES[
    predicted_class_index
]

prediction_confidence = float(
    mean_probabilities[0].max()
)

features_df = pd.DataFrame(
    features,
    columns=SIGNAL_NAMES
)


# ============================================================
# 9. WATCHDOG PREDICTION
# ============================================================

failure_probability = float(
    watchdog.predict_proba(features)[0, 1]
)

failure_detected = (
    failure_probability >= FAILURE_THRESHOLD
)


# ============================================================
# 10. DISPLAY PREDICTION
# ============================================================

col1, col2, col3 = st.columns(3)

col1.metric(
    "Predicted Class",
    predicted_class
)

col2.metric(
    "CNN Confidence",
    f"{prediction_confidence * 100:.2f}%"
)

col3.metric(
    "Estimated Failure Risk",
    f"{failure_probability * 100:.2f}%"
)


if failure_detected:

    st.error(
        "⚠️ WATCHDOG ALERT: The CNN prediction has elevated "
        "estimated failure risk."
    )

else:

    st.success(
        "✅ WATCHDOG STATUS: The estimated failure risk "
        "is below the calibrated alert threshold."
    )


st.progress(
    min(max(failure_probability, 0.0), 1.0)
)

st.caption(
    f"Calibrated alert threshold: "
    f"{FAILURE_THRESHOLD:.4f} "
    f"({FAILURE_THRESHOLD * 100:.2f}%)"
)

st.caption(
    "Failure risk is the watchdog's estimated probability "
    "that the CNN prediction is incorrect. It is not a guarantee."
)


# ============================================================
# 11. CLASS PROBABILITY DISTRIBUTION
# ============================================================

st.divider()

st.header("3. Class Probability Distribution")

probability_df = pd.DataFrame({

    "Class": CLASS_NAMES,

    "Probability": mean_probabilities[0]

})

probability_df = probability_df.sort_values(
    "Probability",
    ascending=False
)

st.bar_chart(
    probability_df.set_index("Class")
)

st.dataframe(
    probability_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 12. MONITORING SIGNALS
# ============================================================

st.divider()

st.header("4. Six Monitoring Signals")

st.markdown(
    """
    These six signals are supplied to the XGBoost watchdog
    to estimate the probability of a CNN classification failure.
    """
)

signal_descriptions = {

    "entropy":
        "Predictive uncertainty across the ten classes.",

    "low_confidence":
        "One minus the maximum predicted class probability.",

    "mc_dropout_variance":
        "Average variance across eight stochastic predictions.",

    "stochastic_disagreement":
        "Fraction of stochastic predictions differing from the majority.",

    "embedding_distance":
        "Euclidean distance to the nearest reference embedding.",

    "mahalanobis_distance":
        "Distance from the reference embedding distribution."
}


for index, signal_name in enumerate(SIGNAL_NAMES):

    st.markdown(
        f"**{index + 1}. {signal_name.replace('_', ' ').title()}**"
    )

    st.write(
        signal_descriptions[signal_name]
    )

    st.metric(
        "Measured value",
        f"{features[0, index]:.6f}"
    )


with st.expander(
    "View complete monitoring signal table"
):

    st.dataframe(
        features_df,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 13. OOD MONITORING
# ============================================================

st.divider()

st.header("5. Out-of-Distribution Monitoring")

st.markdown(
    """
    Embedding distances and maximum softmax probability
    provide useful signals for identifying unusual inputs.

    Phase 9 has not independently calibrated OOD decision
    thresholds, so these measurements are displayed as
    monitoring indicators rather than definitive OOD labels.
    """
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Nearest-Neighbour Distance",
    f"{features[0, 4]:.4f}"
)

col2.metric(
    "Mahalanobis Distance",
    f"{features[0, 5]:.4f}"
)

col3.metric(
    "Maximum Softmax Probability",
    f"{prediction_confidence:.4f}"
)

st.info(
    "Higher embedding distances or lower maximum softmax "
    "probability can indicate an unusual input. "
    "These signals should be interpreted together."
)


# ============================================================
# 14. SHAP EXPLAINABILITY
# ============================================================

st.divider()

st.header("6. SHAP Explainability")

st.markdown(
    """
    SHAP explains how the six monitoring signals influence
    the Phase 9 XGBoost watchdog's output.

    The waterfall plot explains the model's raw output
    (margin/log-odds), not direct probability contributions.
    """
)

try:

    shap_values = shap_explainer.shap_values(
        features,
        check_additivity=False
    )

    if isinstance(shap_values, list):

        shap_values = shap_values[-1]

    shap_values = np.asarray(
        shap_values
    )

    if shap_values.ndim == 3:

        shap_values = shap_values[:, :, -1]

    shap_values = shap_values.reshape(
        1,
        -1
    )

    base_value = shap_explainer.expected_value

    if isinstance(
        base_value,
        (list, np.ndarray)
    ):

        base_value = np.asarray(
            base_value
        ).reshape(-1)[-1]

    explanation = shap.Explanation(

        values=shap_values[0],

        base_values=float(base_value),

        data=features[0],

        feature_names=SIGNAL_NAMES
    )

    shap.plots.waterfall(
        explanation,
        max_display=6,
        show=False
    )

    fig = plt.gcf()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    contribution_df = pd.DataFrame({

        "Feature": SIGNAL_NAMES,

        "SHAP Contribution": shap_values[0],

        "Feature Value": features[0]

    })

    contribution_df["Absolute Contribution"] = (
        contribution_df["SHAP Contribution"].abs()
    )

    contribution_df = contribution_df.sort_values(
        "Absolute Contribution",
        ascending=False
    )

    st.subheader(
        "Individual Feature Contributions"
    )

    st.dataframe(
        contribution_df,
        use_container_width=True,
        hide_index=True
    )

except Exception as error:

    st.warning(
        f"SHAP explanation could not be generated: {error}"
    )


# ============================================================
# 15. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    ### Silent Failure Detector

    **Phase 9 — DeeperCNN + XGBoost Watchdog**

    CNN classification, uncertainty estimation,
    embedding-based monitoring and explainable failure detection.

    Model checkpoint: Phase 8

    Watchdog and monitoring artifacts: Phase 9

    Official CIFAR-10 test set was not used for watchdog
    training or threshold calibration.
    """
)