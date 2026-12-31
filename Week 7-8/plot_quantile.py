from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = ROOT / "quantile_predictions.csv"
METRICS_PATH = ROOT / "quantile_metrics.csv"
SEEDS = (42, 123, 2025, 7, 2026)


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS_PATH)
    metrics = pd.read_csv(METRICS_PATH)
    dates = pd.to_datetime(predictions["Date"], errors="raise")
    midpoint_actual = pd.to_numeric(
        predictions["Midpoint actual"], errors="raise"
    ).to_numpy(dtype=float)
    close_actual = pd.to_numeric(
        predictions["Close actual"], errors="raise"
    ).to_numpy(dtype=float)

    midpoints = []
    lowers = []
    uppers = []
    absolute_errors = []
    smape_errors = []
    labels = []
    for seed in SEEDS:
        prefix = f"Quantile GRU seed {seed}"
        midpoint = pd.to_numeric(
            predictions[f"{prefix} midpoint"], errors="raise"
        ).to_numpy(dtype=float)
        lower = pd.to_numeric(
            predictions[f"{prefix} lower"], errors="raise"
        ).to_numpy(dtype=float)
        upper = pd.to_numeric(
            predictions[f"{prefix} upper"], errors="raise"
        ).to_numpy(dtype=float)
        midpoints.append(midpoint)
        lowers.append(lower)
        uppers.append(upper)
        absolute_errors.append(np.abs(midpoint_actual - midpoint))
        denominator = np.abs(midpoint_actual) + np.abs(midpoint)
        smape_errors.append(
            np.divide(
                200 * np.abs(midpoint_actual - midpoint),
                denominator,
                out=np.zeros_like(midpoint),
                where=denominator != 0,
            )
        )
        labels.append(f"seed {seed}")

    mean_midpoint = np.mean(midpoints, axis=0)
    mean_lower = np.mean(lowers, axis=0)
    mean_upper = np.mean(uppers, axis=0)

    fig, axis = plt.subplots(figsize=(14, 6))
    axis.plot(dates, close_actual, label="Close actual", color="black")
    axis.plot(dates, mean_midpoint, label="Quantile GRU mean midpoint", color="blue")
    axis.fill_between(
        dates,
        mean_lower,
        mean_upper,
        alpha=0.2,
        color="blue",
        label="Quantile GRU mean interval",
    )
    axis.set_title("Quantile GRU: USD/VND test forecast")
    axis.set_xlabel("Date")
    axis.set_ylabel("Exchange rate (VND)")
    axis.legend()
    axis.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(ROOT / "quantile_test_plot.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    axes[0].boxplot(absolute_errors, tick_labels=labels, showmeans=True)
    axes[0].set_title("Quantile GRU absolute error across seeds")
    axes[0].set_ylabel("Absolute error (VND)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].boxplot(smape_errors, tick_labels=labels, showmeans=True)
    axes[1].set_title("Quantile GRU sMAPE across seeds")
    axes[1].set_ylabel("sMAPE (%)")
    axes[1].grid(axis="y", alpha=0.3)
    for axis in axes:
        axis.set_xlabel("Seed")
    fig.tight_layout()
    fig.savefig(ROOT / "quantile_error_distribution.png", dpi=150)
    plt.close(fig)

    metric_specs = (
        ("PICP95", "PICP95", "PICP"),
        ("MPIW95 (VND)", "MPIW95 (VND)", "MPIW"),
        ("Midpoint MAE (VND)", "Midpoint MAE (VND)", "Midpoint MAE"),
        ("Range MAE (VND)", "Range MAE (VND)", "Range MAE"),
        ("Close MAE (VND)", "Close MAE (VND)", "Close MAE"),
    )
    fig, axes = plt.subplots(1, len(metric_specs), figsize=(22, 5))
    for axis, (column, title, ylabel) in zip(axes, metric_specs):
        values = pd.to_numeric(metrics[column], errors="raise").to_numpy(dtype=float)
        axis.boxplot([values], tick_labels=["Quantile GRU"], showmeans=True)
        axis.scatter(np.ones(len(values)), values, color="tab:blue", alpha=0.8)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "quantile_metrics_distribution.png", dpi=150)
    plt.close(fig)

    print(f"Saved Quantile GRU plots in {ROOT}")


if __name__ == "__main__":
    main()
