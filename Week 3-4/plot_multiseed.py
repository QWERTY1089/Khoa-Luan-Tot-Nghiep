from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = ROOT / "multiseed_test_predictions.csv"
OUTPUT_PATH = ROOT / "multiseed_boxplot_errors.png"
SEEDS = (42, 123, 2025, 7, 2026)
MODELS = (
    "MC Dropout GRU",
    "Single-Run GRU",
    "Single-Run LSTM",
    "ELSTM (M=100)",
)


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS_PATH)
    if predictions.empty:
        raise ValueError(f"No test predictions found in {PREDICTIONS_PATH}")

    actual = pd.to_numeric(
        predictions["Midpoint actual"], errors="raise"
    ).to_numpy(dtype=float)
    absolute_errors = []
    smape_errors = []
    labels = []

    for model in MODELS:
        for seed in SEEDS:
            column = f"{model} seed {seed} midpoint"
            if column not in predictions:
                raise ValueError(f"Missing prediction column: {column}")
            predicted = pd.to_numeric(
                predictions[column], errors="raise"
            ).to_numpy(dtype=float)
            if len(predicted) != len(actual):
                raise ValueError(f"Prediction length mismatch for {column}")
            if not np.isfinite(predicted).all():
                raise ValueError(f"Non-finite predictions in {column}")

            error = np.abs(actual - predicted)
            denominator = np.abs(actual) + np.abs(predicted)
            smape = np.divide(
                200 * error,
                denominator,
                out=np.zeros_like(error),
                where=denominator != 0,
            )
            absolute_errors.append(error)
            smape_errors.append(smape)
            labels.append(f"{model}\nseed {seed}")

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    axes[0].boxplot(absolute_errors, tick_labels=labels, showmeans=True)
    axes[0].set_title("Absolute error across test dates and seeds")
    axes[0].set_ylabel("Absolute error (VND)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot(smape_errors, tick_labels=labels, showmeans=True)
    axes[1].set_title("sMAPE across test dates and seeds")
    axes[1].set_ylabel("sMAPE (%)")
    axes[1].grid(axis="y", alpha=0.3)

    for axis in axes:
        axis.tick_params(axis="x", labelrotation=35)
        axis.set_xlabel("Model and seed")

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=160)
    plt.close(fig)
    print(f"Saved multiseed error boxplot: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
