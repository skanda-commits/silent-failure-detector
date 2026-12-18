import os
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from datetime import datetime


# ============================================================
# SILENT FAILURE DETECTOR
# PHASE 5 - TIME SERIES MONITORING VISUALIZATION
# VERSION 2
# ============================================================


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

ARTIFACT_DIR = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "phase5"
)

HISTORY_FILE = os.path.join(
    ARTIFACT_DIR,
    "prediction_history.json"
)

ALERT_FILE = os.path.join(
    ARTIFACT_DIR,
    "alert_history.json"
)


# ------------------------------------------------------------
# Visualization configuration
# ------------------------------------------------------------

WARNING_COLOR = "orange"
CRITICAL_COLOR = "red"

NORMAL_COLOR = "green"
DEGRADED_COLOR = "red"
RECOVERY_COLOR = "blue"

FIGURE_SIZE = (14, 6)
DPI = 300


# ------------------------------------------------------------
# Load monitoring data
# ------------------------------------------------------------

def load_data():

    if not os.path.exists(HISTORY_FILE):
        raise FileNotFoundError(
            f"Prediction history not found: {HISTORY_FILE}"
        )

    if not os.path.exists(ALERT_FILE):
        raise FileNotFoundError(
            f"Alert history not found: {ALERT_FILE}"
        )

    with open(HISTORY_FILE, "r", encoding="utf-8") as file:
        predictions = json.load(file)

    with open(ALERT_FILE, "r", encoding="utf-8") as file:
        alerts = json.load(file)

    if not predictions:
        raise ValueError("Prediction history is empty.")

    print("Loaded predictions:", len(predictions))
    print("Loaded alert events:", len(alerts))

    return predictions, alerts


# ------------------------------------------------------------
# Plot formatting
# ------------------------------------------------------------

def configure_axis(ax, title, ylabel):

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel(
        "Prediction number",
        fontsize=11
    )

    ax.set_ylabel(
        ylabel,
        fontsize=11
    )

    ax.xaxis.set_major_locator(
        MaxNLocator(integer=True, nbins=10)
    )

    ax.grid(
        True,
        alpha=0.25,
        linestyle="--"
    )

    ax.set_xlim(
        1,
        max(2, prediction_count)
    )


# ------------------------------------------------------------
# Stage backgrounds
# ------------------------------------------------------------

def add_stage_backgrounds(ax):

    # These stages correspond to the 150-prediction
    # synthetic demonstration used in Phase 5.

    if prediction_count != 150:
        return

    ax.axvspan(
        0.5,
        60.5,
        color=NORMAL_COLOR,
        alpha=0.07
    )

    ax.axvspan(
        60.5,
        100.5,
        color=DEGRADED_COLOR,
        alpha=0.08
    )

    ax.axvspan(
        100.5,
        150.5,
        color=RECOVERY_COLOR,
        alpha=0.07
    )

    ax.text(
        30,
        0.97,
        "NORMAL",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="darkgreen"
    )

    ax.text(
        80,
        0.97,
        "DEGRADED",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="darkred"
    )

    ax.text(
        125,
        0.97,
        "RECOVERY",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=9,
        fontweight="bold",
        color="darkblue"
    )


# ------------------------------------------------------------
# Save plot
# ------------------------------------------------------------

def save_plot(filename):

    output_path = os.path.join(
        ARTIFACT_DIR,
        filename
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)


# ------------------------------------------------------------
# 1. Prediction confidence
# ------------------------------------------------------------

def plot_confidence(predictions):

    confidence = np.array([
        record["confidence"]
        for record in predictions
    ])

    prediction_numbers = np.arange(
        1,
        len(predictions) + 1
    )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    add_stage_backgrounds(ax)

    ax.plot(
        prediction_numbers,
        confidence,
        label="Prediction confidence",
        linewidth=1.6
    )

    ax.axhline(
        np.mean(confidence),
        linestyle="--",
        linewidth=1.5,
        label=f"Average confidence ({np.mean(confidence):.3f})"
    )

    ax.axhline(
        0.50,
        linestyle=":",
        color=WARNING_COLOR,
        linewidth=2,
        label="Warning threshold (0.50)"
    )

    configure_axis(
        ax,
        "Prediction Confidence Over Time",
        "Confidence"
    )

    ax.set_ylim(0, 1.05)

    add_stage_backgrounds(ax)

    ax.legend(
        loc="lower left",
        fontsize=9
    )

    save_plot("confidence_over_time.png")


# ------------------------------------------------------------
# 2. Watchdog failure risk
# ------------------------------------------------------------

def plot_failure_risk(predictions):

    risks = np.array([
        record["failure_risk"]
        for record in predictions
    ])

    prediction_numbers = np.arange(
        1,
        len(predictions) + 1
    )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    add_stage_backgrounds(ax)

    ax.plot(
        prediction_numbers,
        risks,
        label="Watchdog failure risk",
        linewidth=1.6
    )

    ax.axhline(
        0.40,
        linestyle="--",
        color=WARNING_COLOR,
        linewidth=2,
        label="Warning threshold (0.40)"
    )

    ax.axhline(
        0.70,
        linestyle=":",
        color=CRITICAL_COLOR,
        linewidth=2,
        label="Critical threshold (0.70)"
    )

    configure_axis(
        ax,
        "Watchdog Failure Risk Over Time",
        "Estimated failure risk"
    )

    ax.set_ylim(0, 1.05)

    ax.legend(
        loc="upper right",
        fontsize=9
    )

    save_plot("failure_risk_over_time.png")


# ------------------------------------------------------------
# 3. Rolling observed failure rate
# ------------------------------------------------------------

def plot_failure_rate(predictions, window=20):

    correctness = [
        record.get("correct")
        for record in predictions
    ]

    prediction_numbers = np.arange(
        1,
        len(predictions) + 1
    )

    rolling_rates = []
    labelled_counts = []

    for index in range(len(predictions)):

        start = max(
            0,
            index - window + 1
        )

        window_values = [
            value
            for value in correctness[start:index + 1]
            if value is not None
        ]

        labelled_counts.append(
            len(window_values)
        )

        if window_values:

            failure_rate = 1 - np.mean(window_values)

            rolling_rates.append(
                failure_rate
            )

        else:

            rolling_rates.append(
                np.nan
            )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    add_stage_backgrounds(ax)

    ax.plot(
        prediction_numbers,
        rolling_rates,
        label=f"Rolling failure rate (last {window} predictions)",
        linewidth=1.8
    )

    ax.axhline(
        0.20,
        linestyle="--",
        color=WARNING_COLOR,
        linewidth=2,
        label="Warning threshold (0.20)"
    )

    ax.axhline(
        0.40,
        linestyle=":",
        color=CRITICAL_COLOR,
        linewidth=2,
        label="Critical threshold (0.40)"
    )

    configure_axis(
        ax,
        "Rolling Observed Failure Rate",
        "Observed failure rate"
    )

    ax.set_ylim(0, 1.05)

    ax.legend(
        loc="upper right",
        fontsize=9
    )

    save_plot("rolling_failure_rate.png")


# ------------------------------------------------------------
# 4. Alert lifecycle timeline
# ------------------------------------------------------------

def plot_alert_timeline(predictions, alerts):

    if not alerts:

        print(
            "No alert events available for timeline."
        )

        return

    prediction_times = [
        datetime.fromisoformat(record["timestamp"])
        for record in predictions
    ]

    # Map each alert timestamp to its nearest prediction.
    # This allows the alert timeline to use prediction numbers.

    def get_prediction_number(alert_timestamp):

        alert_time = datetime.fromisoformat(
            alert_timestamp
        )

        closest_index = min(
            range(len(prediction_times)),
            key=lambda index: abs(
                (prediction_times[index] - alert_time).total_seconds()
            )
        )

        return closest_index + 1

    event_types = [
        "ACTIVATED",
        "SEVERITY_CHANGED",
        "RESOLVED"
    ]

    alert_types = sorted(
        set(alert["type"] for alert in alerts)
    )

    positions = {
        alert_type: index
        for index, alert_type in enumerate(alert_types)
    }

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    add_stage_backgrounds(ax)

    markers = {
        "ACTIVATED": "o",
        "SEVERITY_CHANGED": "D",
        "RESOLVED": "x"
    }

    for event_type in event_types:

        selected = [
            alert
            for alert in alerts
            if alert["event"] == event_type
        ]

        if not selected:
            continue

        event_numbers = [
            get_prediction_number(alert["timestamp"])
            for alert in selected
        ]

        event_positions = [
            positions[alert["type"]]
            for alert in selected
        ]

        ax.scatter(
            event_numbers,
            event_positions,
            marker=markers[event_type],
            s=100,
            label=event_type
        )

    ax.set_yticks(
        range(len(alert_types))
    )

    ax.set_yticklabels(
        alert_types
    )

    configure_axis(
        ax,
        "Alert Lifecycle Timeline",
        "Alert category"
    )

    ax.legend(
        loc="upper right",
        fontsize=9
    )

    save_plot(
        "alert_lifecycle_timeline.png"
    )


# ------------------------------------------------------------
# 5. Predictive entropy
# ------------------------------------------------------------

def plot_entropy(predictions):

    entropy = np.array([
        record["entropy"]
        for record in predictions
    ])

    prediction_numbers = np.arange(
        1,
        len(predictions) + 1
    )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE
    )

    add_stage_backgrounds(ax)

    ax.plot(
        prediction_numbers,
        entropy,
        label="Predictive entropy",
        linewidth=1.6
    )

    average_entropy = np.mean(entropy)

    ax.axhline(
        average_entropy,
        linestyle="--",
        linewidth=1.5,
        label=f"Average entropy ({average_entropy:.3f})"
    )

    configure_axis(
        ax,
        "Predictive Entropy Over Time",
        "Predictive entropy"
    )

    ax.set_ylim(
        bottom=0
    )

    ax.legend(
        loc="upper right",
        fontsize=9
    )

    save_plot(
        "entropy_over_time.png"
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

prediction_count = 0


def main():

    global prediction_count

    print("=" * 65)
    print("TIME-SERIES MONITORING VISUALIZATION - VERSION 2")
    print("=" * 65)

    os.makedirs(
        ARTIFACT_DIR,
        exist_ok=True
    )

    predictions, alerts = load_data()

    prediction_count = len(predictions)

    print(
        "\nGenerating improved visualizations..."
    )

    plot_confidence(
        predictions
    )

    plot_failure_risk(
        predictions
    )

    plot_failure_rate(
        predictions
    )

    plot_alert_timeline(
        predictions,
        alerts
    )

    plot_entropy(
        predictions
    )

    print("\nAll visualizations generated successfully.")

    print("\nTotal predictions:", prediction_count)

    print("\nOutput directory:")
    print(ARTIFACT_DIR)


if __name__ == "__main__":
    main()