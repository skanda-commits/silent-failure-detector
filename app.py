import os
import json
import joblib
import numpy as np
import streamlit as st
import torch

from PIL import Image
from torchvision import transforms

from src.model import SmallCNN
from src.data import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES
from src.monitoring import extract_signals, SIGNAL_NAMES


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Silent Failure Detector",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Silent Failure Detector")

st.caption(
    "An intelligent watchdog that monitors image classification "
    "reliability using six monitoring signals and three OOD "
    "detection mechanisms."
)


# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

required_files = [
    "artifacts/base_model.pt",
    "artifacts/watchdog.joblib",
    "artifacts/embedding_index.joblib",
    "artifacts/mahalanobis_stats.joblib",
    "artifacts/thresholds.json"
]

missing_files = [
    path for path in required_files
    if not os.path.exists(path)
]

if missing_files:
    st.error(
        "Required model artifacts are missing:\n\n"
        + "\n".join(missing_files)
    )
    st.info("Please run python train_all.py first.")
    st.stop()


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_assets():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        "artifacts/base_model.pt",
        map_location=device,
        weights_only=False
    )

    model = SmallCNN().to(device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    watchdog = joblib.load("artifacts/watchdog.joblib")

    nn_index = joblib.load(
        "artifacts/embedding_index.joblib"
    )

    mahalanobis_stats = joblib.load(
        "artifacts/mahalanobis_stats.joblib"
    )

    with open("artifacts/thresholds.json", "r") as file:
        thresholds = json.load(file)

    return (
        model,
        watchdog,
        nn_index,
        mahalanobis_stats,
        thresholds,
        device
    )


try:

    (
        model,
        watchdog,
        nn_index,
        mahalanobis_stats,
        thresholds,
        device
    ) = load_assets()

except Exception as e:

    st.error(f"Unable to load model artifacts: {e}")
    st.stop()


# ==========================================
# 4. LOAD THRESHOLDS
# ==========================================

failure_threshold = float(
    thresholds["failure_risk_threshold"]
)

nn_ood_threshold = float(
    thresholds["ood_distance_threshold"]
)

mahalanobis_ood_threshold = float(
    thresholds["mahalanobis_ood_threshold"]
)

msp_ood_threshold = float(
    thresholds["msp_ood_threshold"]
)


# ==========================================
# 5. MODEL CONFIGURATION
# ==========================================

with st.expander("Model Configuration"):

    st.write(f"**Device:** {device}")

    st.write(
        f"**Failure-risk threshold:** {failure_threshold:.4f}"
    )

    st.write(
        f"**Nearest-neighbour OOD threshold:** "
        f"{nn_ood_threshold:.5f}"
    )

    st.write(
        f"**Mahalanobis OOD threshold:** "
        f"{mahalanobis_ood_threshold:.5f}"
    )

    st.write(
        f"**MSP OOD threshold:** {msp_ood_threshold:.5f}"
    )

    st.write(
        f"**Number of monitoring signals:** {len(SIGNAL_NAMES)}"
    )

    st.write("**Monitoring signals:**")

    for signal in SIGNAL_NAMES:
        st.write(f"- {signal}")


# ==========================================
# 6. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload an image (JPG, JPEG or PNG)",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width=300
        )


        # ==========================================
        # 7. IMAGE PREPROCESSING
        # ==========================================

        transform = transforms.Compose([

            transforms.Resize((32, 32)),

            transforms.ToTensor(),

            transforms.Normalize(
                CIFAR_MEAN,
                CIFAR_STD
            )

        ])

        x = transform(image).unsqueeze(0)


        # ==========================================
        # 8. EXTRACT SIX MONITORING SIGNALS
        # ==========================================

        with st.spinner("Analyzing image reliability..."):

            features, mean_probs = extract_signals(
                model,
                x,
                nn_index,
                device,
                mc_passes=12,
                mahalanobis_stats=mahalanobis_stats
            )


        if features.shape[1] != len(SIGNAL_NAMES):

            raise ValueError(
                "Monitoring feature count mismatch. "
                "Expected six features."
            )


        # ==========================================
        # 9. CNN PREDICTION
        # ==========================================

        predicted_class = int(
            mean_probs.argmax(axis=1)[0]
        )

        confidence = float(
            mean_probs.max(axis=1)[0]
        )

        predicted_label = CLASS_NAMES[predicted_class]


        # Calculate deterministic MSP uncertainty

        model.eval()

        with torch.no_grad():

            logits = model(x.to(device))

            probabilities = torch.softmax(logits, dim=1)

            msp_uncertainty = float(
                (1.0 - probabilities.max(dim=1).values).item()
            )

        msp_ood_alert = (
            msp_uncertainty > msp_ood_threshold
        )


        # ==========================================
        # 10. WATCHDOG FAILURE RISK
        # ==========================================

        error_risk = float(
            watchdog.predict_proba(features)[0, 1]
        )

        failure_alert = (
            error_risk >= failure_threshold
        )


        # ==========================================
        # 11. NEAREST-NEIGHBOUR OOD DETECTION
        # ==========================================

        nn_index_position = SIGNAL_NAMES.index(
            "embedding_distance"
        )

        embedding_distance = float(
            features[0, nn_index_position]
        )

        nn_ood_alert = (
            embedding_distance > nn_ood_threshold
        )


        # ==========================================
        # 12. MAHALANOBIS OOD DETECTION
        # ==========================================

        mahalanobis_index = SIGNAL_NAMES.index(
            "mahalanobis_distance"
        )

        mahalanobis_distance = float(
            features[0, mahalanobis_index]
        )

        mahalanobis_ood_alert = (
            mahalanobis_distance > mahalanobis_ood_threshold
        )


        # Combined OOD assessment

        combined_ood_alert = (
            nn_ood_alert
            or mahalanobis_ood_alert
            or msp_ood_alert
        )


        # ==========================================
        # 13. PREDICTION RESULTS
        # ==========================================

        st.divider()

        st.header("1. CNN Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Class",
            predicted_label.upper()
        )

        col2.metric(
            "CNN Confidence (MC average)",
            f"{confidence:.1%}"
        )

        col3.metric(
            "Estimated Failure Risk",
            f"{error_risk:.1%}"
        )


        # ==========================================
        # 14. FAILURE-RISK ASSESSMENT
        # ==========================================

        st.divider()

        st.header("2. Watchdog Failure Assessment")

        st.write(
            f"Failure-risk threshold: **{failure_threshold:.4f}**"
        )

        st.progress(
            min(max(error_risk, 0.0), 1.0)
        )

        if failure_alert:

            st.error(
                "⚠️ FAILURE-RISK ALERT\n\n"
                "The watchdog score exceeds the decision threshold. "
                "The CNN prediction should be treated with caution."
            )

        else:

            st.success(
                "LOWER ESTIMATED FAILURE RISK\n\n"
                "The watchdog score is below the decision threshold. "
                "This does not guarantee that the prediction is correct."
            )


        # ==========================================
        # 15. NEAREST-NEIGHBOUR OOD ASSESSMENT
        # ==========================================

        st.divider()

        st.header("3. Nearest-Neighbour OOD Detection")

        col1, col2 = st.columns(2)

        col1.metric(
            "Embedding Distance",
            f"{embedding_distance:.5f}"
        )

        col2.metric(
            "OOD Threshold",
            f"{nn_ood_threshold:.5f}"
        )

        if nn_ood_alert:

            st.warning(
                "POSSIBLE OOD INPUT\n\n"
                "Nearest-neighbour embedding distance exceeds "
                "the calibrated threshold."
            )

        else:

            st.success(
                "NO NEAREST-NEIGHBOUR OOD ALERT\n\n"
                "Embedding distance is within the calibrated threshold."
            )


        # ==========================================
        # 16. MAHALANOBIS OOD ASSESSMENT
        # ==========================================

        st.divider()

        st.header("4. Mahalanobis OOD Detection")

        col1, col2 = st.columns(2)

        col1.metric(
            "Mahalanobis Distance",
            f"{mahalanobis_distance:.5f}"
        )

        col2.metric(
            "OOD Threshold",
            f"{mahalanobis_ood_threshold:.5f}"
        )

        if mahalanobis_ood_alert:

            st.warning(
                "POSSIBLE OOD INPUT\n\n"
                "Mahalanobis distance exceeds the calibrated threshold."
            )

        else:

            st.success(
                "NO MAHALANOBIS OOD ALERT\n\n"
                "Mahalanobis distance is within the calibrated threshold."
            )


        # ==========================================
        # 17. MSP OOD ASSESSMENT
        # ==========================================

        st.divider()

        st.header(
            "5. Maximum Softmax Probability (MSP) OOD Detection"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "MSP Uncertainty (1 - max softmax)",
            f"{msp_uncertainty:.5f}"
        )

        col2.metric(
            "OOD Threshold",
            f"{msp_ood_threshold:.5f}"
        )

        if msp_ood_alert:

            st.warning(
                "POSSIBLE OOD INPUT\n\n"
                "MSP uncertainty exceeds the calibrated threshold."
            )

        else:

            st.success(
                "NO MSP OOD ALERT\n\n"
                "MSP uncertainty is within the calibrated threshold."
            )

        st.caption(
            "MSP uncertainty is calculated from deterministic "
            "softmax predictions. CNN confidence above is calculated "
            "from stochastic predictions."
        )


        # ==========================================
        # 18. COMBINED OOD ASSESSMENT
        # ==========================================

        st.divider()

        st.header("6. Combined OOD Assessment")

        detector_status = {
            "Nearest-Neighbour": nn_ood_alert,
            "Mahalanobis": mahalanobis_ood_alert,
            "MSP": msp_ood_alert
        }

        active_detectors = [
            name
            for name, alert in detector_status.items()
            if alert
        ]

        if len(active_detectors) == 3:

            st.error(
                "ALL THREE OOD DETECTORS RAISED WARNINGS\n\n"
                "All three methods exceeded their respective thresholds."
            )

        elif active_detectors:

            st.warning(
                "POSSIBLE OOD INPUT\n\n"
                "Detector(s) raising a warning: "
                + ", ".join(active_detectors)
            )

        else:

            st.success(
                "NO OOD DETECTOR RAISED A WARNING\n\n"
                "All three scores are within their calibrated "
                "thresholds. This does not prove that the image "
                "belongs to CIFAR-10."
            )


        # ==========================================
        # 19. OVERALL SYSTEM ASSESSMENT
        # ==========================================

        st.divider()

        st.header("7. Overall System Assessment")

        if failure_alert and combined_ood_alert:

            st.error(
                "HIGH CAUTION\n\n"
                "The watchdog detected elevated prediction failure "
                "risk, and at least one OOD detector raised a warning."
            )

        elif failure_alert:

            st.warning(
                "FAILURE-RISK WARNING\n\n"
                "The watchdog detected elevated failure risk."
            )

        elif combined_ood_alert:

            st.warning(
                "OOD WARNING\n\n"
                "At least one OOD detector identified an unusual input."
            )

        else:

            st.success(
                "NO MONITORING WARNINGS\n\n"
                "None of the configured warning thresholds were "
                "exceeded. The prediction is not guaranteed to be correct."
            )


        # ==========================================
        # 20. SIX MONITORING SIGNALS
        # ==========================================

        st.divider()

        st.header("8. Watchdog Monitoring Signals")

        values = features[0]

        signal_data = {

            "Monitoring Signal": SIGNAL_NAMES,

            "Value": [
                round(float(value), 5)
                for value in values
            ]

        }

        st.dataframe(
            signal_data,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart({

            name: [float(value)]

            for name, value in zip(
                SIGNAL_NAMES,
                values
            )

        })


        # ==========================================
        # 21. TOP THREE CNN PREDICTIONS
        # ==========================================

        st.divider()

        st.header("9. Top CNN Predictions")

        top_indices = np.argsort(
            mean_probs[0]
        )[::-1][:3]

        for idx in top_indices:

            st.write(
                f"**{CLASS_NAMES[idx]}:** "
                f"{mean_probs[0][idx]:.2%}"
            )


        # ==========================================
        # 22. DISCLAIMER
        # ==========================================

        st.divider()

        st.caption(
            "The watchdog score is an estimated error-risk score, "
            "not a calibrated probability. The failure threshold was "
            "selected using watchdog validation data. The three OOD "
            "thresholds were calibrated using clean CIFAR-10 validation "
            "examples. OOD warnings are heuristic and do not guarantee "
            "that an image is unfamiliar. The classifier recognizes "
            "only CIFAR-10 categories."
        )


    except Exception as e:

        st.error(
            f"Unable to process the uploaded image: {e}"
        )


else:

    st.info(
        "Upload an image to see the CNN prediction, failure-risk "
        "assessment and all three OOD assessments."
    )


# ==========================================
# 23. ABOUT THE PROJECT
# ==========================================

with st.expander("About this project"):

    st.markdown(
        """
        ### Silent Failure Detector

        This project uses two machine learning models.

        **1. Base CNN Classifier**

        Predicts the category of an uploaded image.

        **2. XGBoost Watchdog**

        Estimates whether the CNN prediction may be incorrect.

        ### Six Monitoring Signals

        1. Predictive entropy
        2. Low confidence
        3. MC dropout variance
        4. Stochastic disagreement
        5. Nearest-neighbour embedding distance
        6. Mahalanobis distance

        ### Three OOD Detection Mechanisms

        **Nearest-neighbour detection**

        Measures the distance between an image embedding and its
        nearest reference embedding.

        **Mahalanobis detection**

        Measures how far an image embedding is from the reference
        distribution using its estimated covariance structure.

        **Maximum Softmax Probability (MSP)**

        Uses the maximum softmax output to estimate uncertainty.
        The OOD uncertainty score is calculated as
        `1 - maximum softmax probability`.

        ### Two Different Monitoring Tasks

        **Failure-risk monitoring**

        Uses XGBoost to estimate whether the CNN prediction may
        be incorrect.

        **OOD monitoring**

        Uses three methods to identify potentially unfamiliar inputs.
        These methods are related but measure different signals.

        ### Important Limitations

        - The CNN is trained for CIFAR-10 classification.
        - The watchdog score is not a calibrated probability.
        - OOD detection is heuristic, not guaranteed.
        - OOD thresholds are calibrated on clean CIFAR-10
          validation examples.
        - External OOD performance requires separate testing.
        - Watchdog validation metrics are not an independent
          final evaluation.
        - The combined OOD alert is raised when any one of the
          three detectors raises a warning; the detectors are
          not necessarily independent.

        During dashboard inference, the true image label is not provided.
        """
    )