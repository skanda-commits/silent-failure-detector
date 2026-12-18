import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch
import matplotlib.pyplot as plt

from PIL import Image
from src.model import SmallCNN
from src.data import tensor_transform
from src.monitoring import extract_signals, SIGNAL_NAMES


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts" / "phase1"
SHAP_DIR = PROJECT_DIR / "artifacts" / "phase6"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MC_PASSES = 12

# Phase 1 calibrated thresholds
NN_THRESHOLD = 4.3333189487457275
MAHALANOBIS_THRESHOLD = 17.702002702574845
MSP_THRESHOLD = 0.7700328826904297
FAILURE_THRESHOLD = 0.22804762423038483


CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Silent Failure Detector | Phase 1",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Silent Failure Detector")
st.subheader("Phase 1 Reliability Monitoring Dashboard")

st.markdown(
    """
    This dashboard combines a CNN image classifier, an XGBoost
    failure watchdog, three OOD detectors, and SHAP explainability.

    **Experimental pipeline:** Phase 1 CNN + Phase 1 watchdog.
    """
)

st.info(
    "This dashboard uses Phase 1 artifacts and Phase 1-calibrated "
    "thresholds. It does not use the original pipeline's models "
    "or thresholds."
)


# ============================================================
# 3. LOAD MODELS AND ARTIFACTS
# ============================================================

@st.cache_resource
def load_artifacts():

    model = SmallCNN(num_classes=10).to(DEVICE)

    checkpoint_path = ARTIFACT_DIR / "base_model_phase1.pt"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    # Support either a raw state_dict or a wrapped checkpoint.
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    watchdog = joblib.load(
        ARTIFACT_DIR / "watchdog_phase1.joblib"
    )

    nn_index = joblib.load(
        ARTIFACT_DIR / "embedding_index_phase1.joblib"
    )

    mahalanobis_stats = joblib.load(
        ARTIFACT_DIR / "mahalanobis_stats_phase1.joblib"
    )

    with open(
        ARTIFACT_DIR / "watchdog_threshold_phase1.json",
        "r"
    ) as file:
        threshold_info = json.load(file)

    return (
        model,
        watchdog,
        nn_index,
        mahalanobis_stats,
        threshold_info
    )


@st.cache_resource
def load_shap_explainer():

    watchdog = joblib.load(
        ARTIFACT_DIR / "watchdog_phase1.joblib"
    )

    return shap.TreeExplainer(
        watchdog,
        feature_perturbation="tree_path_dependent",
        model_output="raw"
    )


try:

    (
        model,
        watchdog,
        nn_index,
        mahalanobis_stats,
        threshold_info
    ) = load_artifacts()

    shap_explainer = load_shap_explainer()

    st.sidebar.success("All Phase 1 artifacts loaded.")

except Exception as error:

    st.error(f"Could not load project artifacts: {error}")
    st.stop()


# ============================================================
# 4. IMAGE UPLOAD
# ============================================================

st.sidebar.header("Image Input")

uploaded_file = st.sidebar.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:

    st.info("Upload an image to begin reliability analysis.")

    st.markdown(
        """
        ### Dashboard capabilities

        - CNN classification
        - Watchdog failure prediction
        - Nearest-neighbour OOD detection
        - Mahalanobis OOD detection
        - Maximum softmax probability uncertainty
        - Combined OOD assessment
        - Six monitoring signals
        - SHAP-based explanations
        """
    )

    st.stop()


# ============================================================
# 5. IMAGE PREPROCESSING
# ============================================================

try:

    image = Image.open(uploaded_file).convert("RGB")

    transform = tensor_transform()

    input_tensor = transform(image).unsqueeze(0)

    st.sidebar.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

except Exception as error:

    st.error(f"Image preprocessing failed: {error}")
    st.stop()


# ============================================================
# 6. MONITORING SIGNAL EXTRACTION
# ============================================================

try:

    features, mean_probs = extract_signals(
        model=model,
        x=input_tensor,
        nn_index=nn_index,
        device=DEVICE,
        mc_passes=MC_PASSES,
        mahalanobis_stats=mahalanobis_stats
    )

    features = np.asarray(features, dtype=np.float64)
    mean_probs = np.asarray(mean_probs)

    if features.shape != (1, 6):
        raise ValueError(
            f"Expected six monitoring features, got {features.shape}"
        )

except Exception as error:

    st.error(f"Monitoring signal extraction failed: {error}")
    st.stop()


# ============================================================
# 7. CNN PREDICTION
# ============================================================

predicted_class = int(np.argmax(mean_probs[0]))

predicted_label = CLASS_NAMES[predicted_class]

confidence = float(np.max(mean_probs[0]))

st.divider()
st.header("1. CNN Prediction Results")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Predicted Class",
    predicted_label.capitalize()
)

col2.metric(
    "Prediction Confidence",
    f"{confidence * 100:.2f}%"
)

col3.metric(
    "Model",
    "Phase 1 SmallCNN"
)

probability_df = pd.DataFrame({
    "Class": CLASS_NAMES,
    "Probability": mean_probs[0]
})

probability_df = probability_df.sort_values(
    "Probability",
    ascending=False
)

st.subheader("Top CNN Predictions")

st.bar_chart(
    probability_df.set_index("Class")
)


# ============================================================
# 8. WATCHDOG FAILURE ASSESSMENT
# ============================================================

st.divider()
st.header("2. Watchdog Failure Assessment")

failure_risk = float(
    watchdog.predict_proba(features)[0, 1]
)

failure_threshold = float(
    threshold_info["threshold"]
)

failure_detected = failure_risk >= failure_threshold

col1, col2 = st.columns(2)

col1.metric(
    "Predicted Failure Risk",
    f"{failure_risk * 100:.2f}%"
)

col2.metric(
    "Decision Threshold",
    f"{failure_threshold * 100:.2f}%"
)

st.progress(
    min(max(failure_risk, 0.0), 1.0)
)

if failure_detected:

    st.error(
        "⚠️ WATCHDOG ALERT: The model predicts an elevated "
        "risk that the CNN prediction is incorrect."
    )

else:

    st.success(
        "✅ WATCHDOG STATUS: The predicted failure risk "
        "is below the calibrated threshold."
    )

st.caption(
    "The watchdog estimates prediction failure risk. "
    "It does not independently verify whether the prediction is correct."
)


# ============================================================
# 9. NEAREST-NEIGHBOUR OOD DETECTION
# ============================================================

st.divider()
st.header("3. Nearest-Neighbour OOD Detection")

nn_distance = float(features[0, 4])

nn_ood = nn_distance > NN_THRESHOLD

col1, col2 = st.columns(2)

col1.metric(
    "Embedding Distance",
    f"{nn_distance:.4f}"
)

col2.metric(
    "OOD Threshold",
    f"{NN_THRESHOLD:.4f}"
)

if nn_ood:

    st.warning(
        "⚠️ Nearest-neighbour detector indicates possible OOD input."
    )

else:

    st.success(
        "Nearest-neighbour distance is within the calibrated range."
    )


# ============================================================
# 10. MAHALANOBIS OOD DETECTION
# ============================================================

st.divider()
st.header("4. Mahalanobis OOD Detection")

mahal_distance = float(features[0, 5])

mahal_ood = mahal_distance > MAHALANOBIS_THRESHOLD

col1, col2 = st.columns(2)

col1.metric(
    "Mahalanobis Distance",
    f"{mahal_distance:.4f}"
)

col2.metric(
    "OOD Threshold",
    f"{MAHALANOBIS_THRESHOLD:.4f}"
)

if mahal_ood:

    st.warning(
        "⚠️ Mahalanobis detector indicates possible OOD input."
    )

else:

    st.success(
        "Mahalanobis distance is within the calibrated range."
    )


# ============================================================
# 11. MSP OOD DETECTION
# ============================================================

st.divider()
st.header("5. Maximum Softmax Probability Detection")

msp_uncertainty = float(
    1.0 - np.max(mean_probs[0])
)

msp_ood = msp_uncertainty > MSP_THRESHOLD

col1, col2 = st.columns(2)

col1.metric(
    "MSP Uncertainty",
    f"{msp_uncertainty:.4f}"
)

col2.metric(
    "OOD Threshold",
    f"{MSP_THRESHOLD:.4f}"
)

if msp_ood:

    st.warning(
        "⚠️ MSP detector indicates possible OOD input."
    )

else:

    st.success(
        "MSP uncertainty is within the calibrated range."
    )


# ============================================================
# 12. COMBINED OOD ASSESSMENT
# ============================================================

st.divider()
st.header("6. Combined OOD Assessment")

ood_flags = [
    nn_ood,
    mahal_ood,
    msp_ood
]

ood_count = sum(ood_flags)

col1, col2 = st.columns(2)

col1.metric(
    "OOD Detectors Triggered",
    f"{ood_count}/3"
)

col2.metric(
    "OOD Assessment",
    "Possible OOD" if ood_count > 0 else "Within Reference Range"
)

if ood_count >= 2:

    st.error(
        "🚨 Multiple OOD detectors are triggered. "
        "The input may differ substantially from the training distribution."
    )

elif ood_count == 1:

    st.warning(
        "⚠️ One OOD detector is triggered. "
        "Further inspection is recommended."
    )

else:

    st.success(
        "✅ No OOD detector is triggered."
    )


# ============================================================
# 13. OVERALL SYSTEM ASSESSMENT
# ============================================================

st.divider()
st.header("7. Overall System Assessment")

if failure_detected and ood_count > 0:

    st.error(
        "🚨 HIGH CONCERN: The watchdog predicts elevated failure risk "
        "and at least one OOD detector is triggered."
    )

elif failure_detected:

    st.warning(
        "⚠️ FAILURE RISK ALERT: The watchdog predicts elevated "
        "failure risk, although OOD detectors are not triggered."
    )

elif ood_count > 0:

    st.warning(
        "⚠️ DISTRIBUTION ALERT: The watchdog risk is below threshold, "
        "but one or more OOD detectors are triggered."
    )

else:

    st.success(
        "✅ NORMAL MONITORING STATUS: The watchdog risk and all "
        "three OOD detectors are below their respective thresholds."
    )


# ============================================================
# 14. MONITORING SIGNALS
# ============================================================

st.divider()
st.header("8. Watchdog Monitoring Signals")

signal_df = pd.DataFrame({
    "Monitoring Signal": SIGNAL_NAMES,
    "Value": features[0]
})

st.dataframe(
    signal_df,
    use_container_width=True,
    hide_index=True
)

st.bar_chart(
    signal_df.set_index("Monitoring Signal")
)


# ============================================================
# 15. SHAP EXPLAINABILITY
# ============================================================

st.divider()
st.header("9. SHAP Explainability")

st.markdown(
    """
    SHAP explains how the six monitoring signals influence the
    watchdog's estimated failure risk.

    The waterfall plot shows contributions to the model's raw
    output (margin/log-odds), not direct probability contributions.
    """
)

try:

    shap_values = shap_explainer.shap_values(
        features,
        check_additivity=False
    )

    if isinstance(shap_values, list):

        shap_values = shap_values[-1]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:

        shap_values = shap_values[:, :, -1]

    shap_values = shap_values.reshape(1, -1)

    base_value = shap_explainer.expected_value

    if isinstance(base_value, (list, np.ndarray)):

        base_value = np.asarray(base_value).reshape(-1)[-1]

    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=float(base_value),
        data=features[0],
        feature_names=SIGNAL_NAMES
    )

    fig, ax = plt.subplots(figsize=(10, 6))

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

    # ----------------------------------------
    # Local SHAP feature contribution table
    # ----------------------------------------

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

    st.subheader("Individual Feature Contributions")

    st.dataframe(
        contribution_df,
        use_container_width=True,
        hide_index=True
    )

except Exception as error:

    st.error(
        f"SHAP explanation could not be generated: {error}"
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.divider()

st.caption(
    "Silent Failure Detector | Phase 1 Experimental Dashboard"
)

st.caption(
    "Research prototype. Predictions and monitoring signals "
    "should not be interpreted as guarantees of model correctness."
)