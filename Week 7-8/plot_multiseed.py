from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = ROOT / "multiseed_test_predictions.csv"
QUANTILE_PREDICTIONS_PATH = ROOT / "quantile_predictions.csv"
OUTPUT_PATH = ROOT / "multiseed_boxplot_errors.png"
BASELINE_OUTPUT_PATH = ROOT / "multiseed_boxplot_errors_baseline.png"
SEEDS = (42, 123, 2025, 7, 2026)
MODELS = (
    "MC Dropout GRU",
    "Single-Run GRU",
    "Single-Run LSTM",
    "ELSTM (M=100)",
    "Quantile GRU",
)
DISPLAY_NAMES = {
    "MC Dropout GRU": "MC-GRU",
    "Single-Run GRU": "GRU",
    "Single-Run LSTM": "LSTM",
    "ELSTM (M=100)": "ELSTM",
    "Quantile GRU": "Q-GRU",
}


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS_PATH)
    if predictions.empty:
        raise ValueError(f"No test predictions found in {PREDICTIONS_PATH}")
    quantile_predictions = pd.read_csv(QUANTILE_PREDICTIONS_PATH)

    actual = pd.to_numeric(
        predictions["Midpoint actual"], errors="raise"
    ).to_numpy(dtype=float)
    absolute_errors = []
    smape_errors = []
    labels = []

    for model in MODELS[:-1]:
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
            labels.append(f"{DISPLAY_NAMES[model]}\ns{seed}")

    baseline_absolute_errors = list(absolute_errors)
    baseline_smape_errors = list(smape_errors)
    baseline_labels = list(labels)
    save_boxplot(
        baseline_absolute_errors,
        baseline_smape_errors,
        baseline_labels,
        BASELINE_OUTPUT_PATH,
    )

    for seed in SEEDS:
        column = f"Quantile GRU seed {seed} midpoint"
        if column not in quantile_predictions:
            raise ValueError(f"Missing prediction column: {column}")
        predicted = pd.to_numeric(
            quantile_predictions[column], errors="raise"
        ).to_numpy(dtype=float)
        if len(predicted) != len(actual):
            raise ValueError(f"Prediction length mismatch for {column}")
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
        labels.append(f"{DISPLAY_NAMES['Quantile GRU']}\ns{seed}")

    save_boxplot(absolute_errors, smape_errors, labels, OUTPUT_PATH)


def save_boxplot(
    absolute_errors: list[np.ndarray],
    smape_errors: list[np.ndarray],
    labels: list[str],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(22, 8))
    axes[0].boxplot(absolute_errors, tick_labels=labels, showmeans=True)
    axes[0].set_title("Absolute error across test dates and seeds")
    axes[0].set_ylabel("Absolute error (VND)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].boxplot(smape_errors, tick_labels=labels, showmeans=True)
    axes[1].set_title("sMAPE across test dates and seeds")
    axes[1].set_ylabel("sMAPE (%)")
    axes[1].grid(axis="y", alpha=0.3)

    for axis in axes:
        axis.tick_params(axis="x", labelrotation=45, labelsize=8)
        axis.set_xlabel("Model and seed")

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved multiseed error boxplot: {output_path}")


if __name__ == "__main__":
    main()
