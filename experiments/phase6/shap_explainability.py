"""
SILENT FAILURE DETECTOR
PHASE 6: SHAP EXPLAINABILITY

Explains the XGBoost watchdog using SHAP TreeExplainer.

Outputs:
1. SHAP beeswarm summary plot
2. SHAP global feature importance plot
3. Individual waterfall explanations
4. Feature importance CSV
5. Individual prediction explanations CSV
6. Experiment summary JSON

SHAP values explain the watchdog's raw model output (margin/log-odds),
not the CNN's image pixels or calibrated failure probabilities.
"""

import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from datetime import datetime


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "phase1",
    "watchdog_phase1.joblib"
)

TRAIN_DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "phase1",
    "watchdog_train_data.npz"
)

VALIDATION_DATA_PATH = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "phase1",
    "watchdog_validation_data.npz"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "phase6"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42

FEATURE_NAMES = [
    "entropy",
    "low_confidence",
    "mc_dropout_variance",
    "stochastic_disagreement",
    "embedding_distance",
    "mahalanobis_distance"
]


# ============================================================
# 2. LOAD MODEL AND DATA
# ============================================================

def load_experiment_data():

    print("\nLoading watchdog model...")

    model = joblib.load(MODEL_PATH)

    print("Model loaded:", type(model).__name__)

    print("\nLoading training data...")

    train_data = np.load(TRAIN_DATA_PATH)

    X_train = train_data["X"]
    train_features = train_data["feature_names"].tolist()

    print("Training samples:", len(X_train))

    print("\nLoading validation data...")

    validation_data = np.load(VALIDATION_DATA_PATH)

    X_validation = validation_data["X"]
    y_validation = validation_data["y_failure"]

    validation_features = validation_data["feature_names"].tolist()

    print("Validation samples:", len(X_validation))

    # Verify feature order.

    if train_features != FEATURE_NAMES:
        raise ValueError(
            "Training feature order does not match expected feature order."
        )

    if validation_features != FEATURE_NAMES:
        raise ValueError(
            "Validation feature order does not match expected feature order."
        )

    if X_train.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Unexpected number of training features.")

    if X_validation.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Unexpected number of validation features.")

    if not np.isfinite(X_train).all():
        raise ValueError("Training data contains NaN or infinite values.")

    if not np.isfinite(X_validation).all():
        raise ValueError("Validation data contains NaN or infinite values.")

    print("\nFeature verification successful.")

    return model, X_train, X_validation, y_validation, validation_data


# ============================================================
# 3. GENERATE SHAP EXPLANATIONS
# ============================================================

def generate_shap_values(model, X_validation):

    print("\nInitializing SHAP TreeExplainer...")

    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw"
    )

    print("Calculating SHAP values...")

    explanation = explainer(
        X_validation,
        check_additivity=True
    )

    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    # Normalize possible multi-output SHAP formats.
    # For binary classification, select class 1 if a class
    # dimension is present.

    if values.ndim == 3:

        if values.shape[-1] == 2:
            values = values[:, :, 1]

        elif values.shape[0] == 2:
            values = values[1]

        else:
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

    if values.shape != X_validation.shape:
        raise ValueError(
            f"SHAP shape {values.shape} does not match "
            f"validation shape {X_validation.shape}"
        )

    # Normalize base values.

    if base_values.ndim == 2:

        if base_values.shape[1] == 2:
            base_values = base_values[:, 1]

        elif base_values.shape[0] == 2:
            base_values = base_values[1]

    if base_values.ndim == 0:
        base_values = np.repeat(
            float(base_values),
            len(X_validation)
        )

    base_values = base_values.reshape(-1)

    if len(base_values) == 1:
        base_values = np.repeat(
            base_values[0],
            len(X_validation)
        )

    if len(base_values) != len(X_validation):
        raise ValueError("Unexpected SHAP base-value shape.")

    shap_explanation = shap.Explanation(
        values=values,
        base_values=base_values,
        data=X_validation,
        feature_names=FEATURE_NAMES
    )

    print("SHAP calculations completed.")

    print("SHAP matrix shape:", values.shape)

    return explainer, shap_explanation, values, base_values


# ============================================================
# 4. GLOBAL FEATURE IMPORTANCE
# ============================================================

def generate_global_importance(shap_values):

    print("\nCalculating global feature importance...")

    importance = np.mean(
        np.abs(shap_values),
        axis=0
    )

    importance_df = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "mean_absolute_shap_value": importance
    })

    importance_df = importance_df.sort_values(
        by="mean_absolute_shap_value",
        ascending=False
    )

    csv_path = os.path.join(
        OUTPUT_DIR,
        "shap_feature_importance.csv"
    )

    importance_df.to_csv(csv_path, index=False)

    print("\nGlobal feature importance:")

    print(importance_df.to_string(index=False))

    # Plot.

    plt.figure(figsize=(10, 6))

    plt.barh(
        importance_df["feature"][::-1],
        importance_df["mean_absolute_shap_value"][::-1]
    )

    plt.xlabel("Mean Absolute SHAP Value")

    plt.ylabel("Monitoring Feature")

    plt.title(
        "Global SHAP Feature Importance\n"
        "Silent Failure Detector Watchdog"
    )

    plt.tight_layout()

    plot_path = os.path.join(
        OUTPUT_DIR,
        "shap_global_feature_importance.png"
    )

    plt.savefig(
        plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nSaved:", plot_path)

    return importance_df


# ============================================================
# 5. SHAP SUMMARY PLOT
# ============================================================

def generate_summary_plot(shap_explanation):

    print("\nGenerating SHAP beeswarm summary plot...")

    plt.figure(figsize=(11, 7))

    shap.plots.beeswarm(
        shap_explanation,
        max_display=6,
        show=False
    )

    plt.title(
        "SHAP Summary Plot\n"
        "Watchdog Failure-Risk Explanations"
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        "shap_summary_beeswarm.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# ============================================================
# 6. INDIVIDUAL PREDICTION EXPLANATIONS
# ============================================================

def generate_individual_explanations(
    model,
    shap_explanation,
    shap_values,
    X_validation,
    y_validation,
    validation_data
):

    print("\nGenerating individual explanations...")

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    predictions = model.predict(
        X_validation
    )

    sample_indices = validation_data["sample_indices"]

    # Select:
    # 1. Highest watchdog failure-risk sample.
    # 2. Median-risk sample.
    # 3. Lowest-risk sample.

    selected = [
        int(np.argmax(probabilities)),
        int(np.argsort(probabilities)[len(probabilities) // 2]),
        int(np.argmin(probabilities))
    ]

    selected_names = [
        "highest_risk",
        "median_risk",
        "lowest_risk"
    ]

    individual_rows = []

    for sample_number, sample_type in zip(
        selected,
        selected_names
    ):

        risk = float(probabilities[sample_number])

        predicted_failure = int(predictions[sample_number])

        actual_failure = int(y_validation[sample_number])

        print("\n--------------------------------------")

        print("Explanation:", sample_type)

        print("Validation row:", sample_number)

        print("Original sample index:", int(sample_indices[sample_number]))

        print("Failure risk:", round(risk, 4))

        print("Watchdog prediction:", predicted_failure)

        print("Actual outcome:", actual_failure)

        print("--------------------------------------")

        # Waterfall plot.

        plt.figure(figsize=(10, 7))

        shap.plots.waterfall(
            shap_explanation[sample_number],
            max_display=6,
            show=False
        )

        plt.title(
            f"Individual SHAP Explanation: {sample_type}\n"
            f"Failure Risk: {risk:.3f}"
        )

        plt.tight_layout()

        plot_path = os.path.join(
            OUTPUT_DIR,
            f"shap_waterfall_{sample_type}.png"
        )

        plt.savefig(
            plot_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved:", plot_path)

        row = {
            "validation_row": sample_number,
            "original_sample_index": int(sample_indices[sample_number]),
            "explanation_type": sample_type,
            "failure_risk": risk,
            "watchdog_prediction": predicted_failure,
            "actual_failure": actual_failure
        }

        for i, feature in enumerate(FEATURE_NAMES):

            row[f"value_{feature}"] = float(
                X_validation[sample_number, i]
            )

            row[f"shap_{feature}"] = float(
                shap_values[sample_number, i]
            )

        individual_rows.append(row)

    individual_df = pd.DataFrame(individual_rows)

    individual_path = os.path.join(
        OUTPUT_DIR,
        "shap_individual_explanations.csv"
    )

    individual_df.to_csv(
        individual_path,
        index=False
    )

    print("\nSaved:", individual_path)

    return individual_df, probabilities, predictions


# ============================================================
# 7. EXPORT ALL VALIDATION EXPLANATIONS
# ============================================================

def export_all_explanations(
    shap_values,
    X_validation,
    probabilities,
    predictions,
    y_validation,
    validation_data
):

    print("\nExporting all validation explanations...")

    results = pd.DataFrame(
        X_validation,
        columns=FEATURE_NAMES
    )

    results.insert(
        0,
        "original_sample_index",
        validation_data["sample_indices"]
    )

    results["failure_risk"] = probabilities

    results["watchdog_prediction"] = predictions

    results["actual_failure"] = y_validation

    for i, feature in enumerate(FEATURE_NAMES):

        results[f"shap_{feature}"] = shap_values[:, i]

    output_path = os.path.join(
        OUTPUT_DIR,
        "shap_all_validation_explanations.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("Saved:", output_path)


# ============================================================
# 8. EXPERIMENT SUMMARY
# ============================================================

def save_experiment_summary(
    importance_df,
    probabilities,
    predictions,
    y_validation,
    shap_values
):

    print("\nCreating experiment summary...")

    accuracy = float(
        np.mean(predictions == y_validation)
    )

    summary = {

        "experiment": "Phase 6 SHAP Explainability",

        "timestamp": datetime.now().isoformat(),

        "shap_version": shap.__version__,

        "model": "Phase 1 XGBoost Watchdog",

        "explainer": "TreeExplainer",

        "explained_output": (
            "Raw binary classification margin/log-odds "
            "for failure class (class 1)"
        ),

        "validation_samples": int(len(y_validation)),

        "number_of_features": int(len(FEATURE_NAMES)),

        "feature_names": FEATURE_NAMES,

        "watchdog_validation_accuracy": accuracy,

        "mean_failure_risk": float(
            np.mean(probabilities)
        ),

        "observed_failure_rate": float(
            np.mean(y_validation)
        ),

        "mean_absolute_shap_values": {

            row["feature"]: float(
                row["mean_absolute_shap_value"]
            )

            for _, row in importance_df.iterrows()
        },

        "mean_absolute_shap_values_sum": float(
            np.mean(np.sum(np.abs(shap_values), axis=1))
        )

    }

    output_path = os.path.join(
        OUTPUT_DIR,
        "shap_experiment_summary.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print("Saved:", output_path)

    return summary


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("SILENT FAILURE DETECTOR")

    print("PHASE 6: SHAP EXPLAINABILITY")

    print("=" * 65)

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning
    )

    # Load data.

    (
        model,
        X_train,
        X_validation,
        y_validation,
        validation_data
    ) = load_experiment_data()

    # Generate SHAP values.

    (
        explainer,
        shap_explanation,
        shap_values,
        base_values
    ) = generate_shap_values(
        model,
        X_validation
    )

    # Global explanations.

    importance_df = generate_global_importance(
        shap_values
    )

    # Summary plot.

    generate_summary_plot(
        shap_explanation
    )

    # Individual explanations.

    (
        individual_df,
        probabilities,
        predictions
    ) = generate_individual_explanations(
        model,
        shap_explanation,
        shap_values,
        X_validation,
        y_validation,
        validation_data
    )

    # Export every validation sample.

    export_all_explanations(
        shap_values,
        X_validation,
        probabilities,
        predictions,
        y_validation,
        validation_data
    )

    # Save summary.

    summary = save_experiment_summary(
        importance_df,
        probabilities,
        predictions,
        y_validation,
        shap_values
    )

    print("\n" + "=" * 65)

    print("PHASE 6 SHAP EXPERIMENT COMPLETED SUCCESSFULLY")

    print("=" * 65)

    print("\nWatchdog validation accuracy:",
          round(summary["watchdog_validation_accuracy"], 4))

    print("\nTop three SHAP features:")

    print(
        importance_df.head(3).to_string(index=False)
    )

    print("\nAll outputs saved in:")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()