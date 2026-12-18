import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "phase2"
    / "cifar10_c_full_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "phase2"
PLOT_DIR = OUTPUT_DIR / "plots"

EXPECTED_GROUPS = 95


def load_results():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark results not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "corruption",
        "severity",
        "cnn_deterministic_accuracy",
        "cnn_mc_accuracy",
        "watchdog_precision",
        "watchdog_recall",
        "watchdog_f1",
        "watchdog_f2",
        "watchdog_roc_auc",
        "watchdog_average_precision",
        "false_positive_rate",
        "runtime_seconds",
        "samples",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in benchmark CSV: {missing}"
        )

    if len(df) != EXPECTED_GROUPS:
        raise ValueError(
            f"Expected {EXPECTED_GROUPS} benchmark groups, "
            f"but found {len(df)}."
        )

    if df.duplicated(["corruption", "severity"]).any():
        raise ValueError(
            "Duplicate corruption/severity combinations found."
        )

    if not df["samples"].eq(10000).all():
        raise ValueError(
            "Some benchmark groups do not contain 10,000 samples."
        )

    return df


def create_summary(df):
    metrics = [
        "cnn_deterministic_accuracy",
        "cnn_mc_accuracy",
        "watchdog_precision",
        "watchdog_recall",
        "watchdog_f1",
        "watchdog_f2",
        "watchdog_roc_auc",
        "watchdog_average_precision",
        "false_positive_rate",
    ]

    summary = {
        "dataset": "CIFAR-10-C",
        "corruption_types": int(df["corruption"].nunique()),
        "severity_levels": int(df["severity"].nunique()),
        "benchmark_groups": int(len(df)),
        "total_images_evaluated": int(df["samples"].sum()),
        "fixed_watchdog_threshold": float(
            df["failure_threshold"].iloc[0]
        ),
        "mean_metrics_across_95_groups": {},
        "minimum_cnn_accuracy": float(
            df["cnn_deterministic_accuracy"].min()
        ),
        "maximum_cnn_accuracy": float(
            df["cnn_deterministic_accuracy"].max()
        ),
        "total_runtime_seconds": float(
            df["runtime_seconds"].sum()
        ),
    }

    for metric in metrics:
        summary["mean_metrics_across_95_groups"][metric] = float(
            df[metric].mean()
        )

    return summary


def plot_severity_trends(df):
    grouped = df.groupby("severity").agg({
        "cnn_deterministic_accuracy": "mean",
        "cnn_mc_accuracy": "mean",
        "watchdog_precision": "mean",
        "watchdog_recall": "mean",
        "watchdog_f1": "mean",
        "watchdog_roc_auc": "mean",
    }).reset_index()

    # CNN accuracy trend
    plt.figure(figsize=(9, 5))

    plt.plot(
        grouped["severity"],
        grouped["cnn_deterministic_accuracy"],
        marker="o",
        label="Deterministic CNN accuracy",
    )

    plt.plot(
        grouped["severity"],
        grouped["cnn_mc_accuracy"],
        marker="s",
        label="MC mean prediction accuracy",
    )

    plt.xlabel("Corruption severity")
    plt.ylabel("Accuracy")
    plt.title("CNN Accuracy Across Corruption Severity")
    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "cnn_accuracy_vs_severity.png",
        dpi=300,
    )
    plt.close()

    # Watchdog recall trend
    plt.figure(figsize=(9, 5))

    plt.plot(
        grouped["severity"],
        grouped["watchdog_recall"],
        marker="o",
        label="Watchdog recall",
    )

    plt.plot(
        grouped["severity"],
        grouped["watchdog_precision"],
        marker="s",
        label="Watchdog precision",
    )

    plt.xlabel("Corruption severity")
    plt.ylabel("Score")
    plt.title("Watchdog Detection Performance Across Severity")
    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "watchdog_precision_recall_vs_severity.png",
        dpi=300,
    )
    plt.close()

    # Watchdog ROC-AUC trend
    plt.figure(figsize=(9, 5))

    plt.plot(
        grouped["severity"],
        grouped["watchdog_roc_auc"],
        marker="o",
    )

    plt.axhline(
        0.5,
        linestyle="--",
        label="Random ranking baseline",
    )

    plt.xlabel("Corruption severity")
    plt.ylabel("ROC-AUC")
    plt.title("Watchdog ROC-AUC Across Corruption Severity")
    plt.xticks([1, 2, 3, 4, 5])
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "watchdog_roc_auc_vs_severity.png",
        dpi=300,
    )
    plt.close()

    grouped.to_csv(
        OUTPUT_DIR / "cifar10_c_severity_summary.csv",
        index=False,
    )

    return grouped


def plot_corruption_rankings(df):
    grouped = df.groupby("corruption").agg({
        "cnn_deterministic_accuracy": "mean",
        "watchdog_recall": "mean",
        "watchdog_roc_auc": "mean",
        "watchdog_precision": "mean",
    }).sort_values(
        "cnn_deterministic_accuracy",
        ascending=True,
    )

    # Hardest corruptions
    plt.figure(figsize=(12, 8))

    plt.barh(
        grouped.index,
        grouped["cnn_deterministic_accuracy"],
    )

    plt.xlabel("Mean CNN accuracy")
    plt.ylabel("Corruption type")
    plt.title("CNN Robustness Ranking Across Corruption Types")
    plt.xlim(0, 1)
    plt.grid(axis="x")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "corruption_accuracy_ranking.png",
        dpi=300,
    )
    plt.close()

    # Watchdog recall by corruption
    recall_sorted = grouped.sort_values(
        "watchdog_recall",
        ascending=True,
    )

    plt.figure(figsize=(12, 8))

    plt.barh(
        recall_sorted.index,
        recall_sorted["watchdog_recall"],
    )

    plt.xlabel("Mean watchdog recall")
    plt.ylabel("Corruption type")
    plt.title("Watchdog Recall Across Corruption Types")
    plt.xlim(0, 1)
    plt.grid(axis="x")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "corruption_watchdog_recall.png",
        dpi=300,
    )
    plt.close()

    grouped.to_csv(
        OUTPUT_DIR / "cifar10_c_corruption_summary.csv"
    )

    return grouped


def plot_performance_heatmap(df):
    pivot = df.pivot(
        index="corruption",
        columns="severity",
        values="cnn_deterministic_accuracy",
    )

    plt.figure(figsize=(11, 10))

    image = plt.imshow(
        pivot.values,
        aspect="auto",
        vmin=0,
        vmax=1,
    )

    plt.colorbar(
        image,
        label="CNN accuracy",
    )

    plt.xticks(
        range(len(pivot.columns)),
        pivot.columns,
    )

    plt.yticks(
        range(len(pivot.index)),
        pivot.index,
    )

    plt.xlabel("Severity")
    plt.ylabel("Corruption")
    plt.title("CNN Accuracy Heatmap: CIFAR-10-C")
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "cnn_accuracy_heatmap.png",
        dpi=300,
    )
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CIFAR-10-C BENCHMARK ANALYSIS")
    print("=" * 65)

    df = load_results()

    print(f"\nBenchmark groups: {len(df)}")
    print(f"Corruption types: {df['corruption'].nunique()}")
    print(f"Severity levels: {df['severity'].nunique()}")
    print(f"Total images: {df['samples'].sum():,}")

    summary = create_summary(df)

    severity_summary = plot_severity_trends(df)
    corruption_summary = plot_corruption_rankings(df)

    plot_performance_heatmap(df)

    summary_path = OUTPUT_DIR / "cifar10_c_analysis_summary.json"

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    for metric, value in summary[
        "mean_metrics_across_95_groups"
    ].items():
        print(f"{metric:38s}: {value:.4f}")

    print("\n" + "=" * 65)
    print("CNN ACCURACY BY SEVERITY")
    print("=" * 65)

    print(
        severity_summary[
            ["severity", "cnn_deterministic_accuracy"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("FIVE HARDEST CORRUPTIONS")
    print("=" * 65)

    print(
        corruption_summary[
            ["cnn_deterministic_accuracy", "watchdog_recall"]
        ].head(5).to_string()
    )

    print("\n" + "=" * 65)
    print("FIVE EASIEST CORRUPTIONS")
    print("=" * 65)

    print(
        corruption_summary[
            ["cnn_deterministic_accuracy", "watchdog_recall"]
        ].tail(5).iloc[::-1].to_string()
    )

    print("\nAnalysis completed successfully.")
    print(f"Summary: {summary_path}")
    print(f"Plots:   {PLOT_DIR}")


if __name__ == "__main__":
    main()