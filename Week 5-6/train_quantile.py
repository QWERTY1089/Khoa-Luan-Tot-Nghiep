from __future__ import annotations

import argparse
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(r"D:\KLTN\Week 1")
SEQ_LEN = 20
BATCH_SIZE = 32
HIDDEN_SIZE = 96
DROPOUT = 0.2
LEARNING_RATE = 1e-3
MAX_EPOCHS = 200
PATIENCE = 20
LOW_QUANTILE = 0.025
HIGH_QUANTILE = 0.975
INTERVAL_LOSS_WEIGHT = 0.01
COVERAGE_LOSS_WEIGHT = 0.00
POINT_LOSS_WEIGHT = 10.00
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_scaled_series(filename: str, column: str) -> tuple[pd.Series, np.ndarray]:
    frame = pd.read_csv(DATA_DIR / filename)
    if "Date" not in frame or column not in frame:
        raise ValueError(f"{filename} must contain Date and {column} columns")
    dates = pd.to_datetime(frame["Date"], errors="raise")
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{filename} contains NaN or infinite values")
    return dates, values


def make_interval_windows(
    midpoint: np.ndarray,
    interval_range: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    seq_len: int,
    context: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    current = np.column_stack((midpoint, interval_range)).astype(np.float32)
    targets = np.column_stack((low, high)).astype(np.float32)
    prior = (
        np.empty((0, 2), dtype=np.float32)
        if context is None
        else np.asarray(context, dtype=np.float32)
    )
    values = np.concatenate((prior, current), axis=0)
    inputs, interval_targets = [], []
    for index in range(len(prior), len(values)):
        if index >= seq_len:
            inputs.append(values[index - seq_len : index])
            interval_targets.append(targets[index - len(prior)])
    if not inputs:
        raise ValueError("Not enough data to create sequences")
    return (
        torch.from_numpy(np.asarray(inputs, dtype=np.float32)),
        torch.from_numpy(np.asarray(interval_targets, dtype=np.float32)),
    )


class QuantileGRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn1 = nn.GRU(2, HIDDEN_SIZE, batch_first=True)
        self.dropout1 = nn.Dropout(DROPOUT)
        self.rnn2 = nn.GRU(HIDDEN_SIZE, HIDDEN_SIZE, batch_first=True)
        self.dropout2 = nn.Dropout(DROPOUT)
        self.output = nn.Linear(HIDDEN_SIZE, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.rnn1(inputs)
        sequence = self.dropout1(sequence)
        sequence, _ = self.rnn2(sequence)
        raw_midpoint, raw_range = self.output(
            self.dropout2(sequence[:, -1, :])
        ).unbind(dim=-1)
        return torch.stack(
            (raw_midpoint, nn.functional.softplus(raw_range)),
            dim=-1,
        )


def pinball_loss(errors: torch.Tensor, quantile: float) -> torch.Tensor:
    return torch.maximum(
        quantile * errors,
        (quantile - 1.0) * errors,
    ).mean()


def interval_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    midpoint_pred, range_pred = predictions.unbind(dim=-1)
    low_pred = midpoint_pred - range_pred / 2
    high_pred = midpoint_pred + range_pred / 2
    midpoint_target, range_target = targets.unbind(dim=-1)
    low_target = midpoint_target - range_target / 2
    high_target = midpoint_target + range_target / 2
    pinball = pinball_loss(low_target - low_pred, LOW_QUANTILE)
    pinball += pinball_loss(high_target - high_pred, HIGH_QUANTILE)
    midpoint_pred = (low_pred + high_pred) / 2
    point_loss = nn.functional.mse_loss(midpoint_pred, midpoint_target)
    point_loss += nn.functional.mse_loss(range_pred, range_target)
    width = high_pred - low_pred
    coverage_violation = torch.relu(low_pred - low_target) + torch.relu(
        high_target - high_pred
    )
    return (
        pinball
        + INTERVAL_LOSS_WEIGHT * width.mean()
        + COVERAGE_LOSS_WEIGHT * coverage_violation.mean()
        + POINT_LOSS_WEIGHT * point_loss
    )


def train_model(
    seed: int,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    val_loader: DataLoader,
) -> tuple[QuantileGRU, dict[str, float]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    model = QuantileGRU().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-5,
    )
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0
    started = time.perf_counter()

    for epoch in range(MAX_EPOCHS):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            loss = interval_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss, sample_count = 0.0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                total_loss += interval_loss(model(inputs), targets).item() * len(inputs)
                sample_count += len(inputs)
        validation_loss = total_loss / sample_count
        scheduler.step(validation_loss)

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch + 1
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("Quantile GRU training did not produce a checkpoint")
    model.load_state_dict(best_state)
    return model, {
        "best_val_interval_loss": best_loss,
        "best_epoch": float(best_epoch),
        "train_seconds": time.perf_counter() - started,
    }


def predict_deterministic(
    model: QuantileGRU,
    inputs: torch.Tensor,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(inputs), batch_size=256, shuffle=False)
    batches = []
    with torch.no_grad():
        for (batch,) in loader:
            batches.append(model(batch.to(DEVICE)).cpu().numpy())
    return np.concatenate(batches, axis=0)


def inverse_interval(
    predictions: np.ndarray,
    midpoint_scaler: MinMaxScaler,
    range_scaler: MinMaxScaler,
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.asarray(predictions)
    shape = predictions.shape[:-1]
    midpoint = midpoint_scaler.inverse_transform(
        predictions[..., 0].reshape(-1, 1)
    ).reshape(shape)
    interval_range = range_scaler.inverse_transform(
        predictions[..., 1].reshape(-1, 1)
    ).reshape(shape)
    interval_range = np.maximum(interval_range, 0.0)
    return midpoint - interval_range / 2, midpoint + interval_range / 2


def calibration_offset(
    lower: np.ndarray,
    upper: np.ndarray,
    actual_low: np.ndarray,
    actual_high: np.ndarray,
) -> tuple[float, float, float]:
    offsets = np.arange(-100.0, 501.0, 1.0)
    candidates = []
    for offset in offsets:
        calibrated_low = lower - offset
        calibrated_high = upper + offset
        picp = np.mean(
            (actual_low >= calibrated_low) & (actual_high <= calibrated_high)
        )
        mpiw = np.mean(calibrated_high - calibrated_low)
        candidates.append((offset, picp, mpiw))
    eligible = [item for item in candidates if item[1] >= 0.95]
    if eligible:
        return min(eligible, key=lambda item: item[2])
    return min(candidates, key=lambda item: abs(item[1] - 0.95))


def load_actual(filename: str, range_filename: str) -> pd.DataFrame:
    midpoint = pd.read_csv(DATA_DIR / filename)[["Date", "Mid"]]
    interval_range = pd.read_csv(DATA_DIR / range_filename)[["Date", "Range"]]
    for frame in (midpoint, interval_range):
        frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    actual = midpoint.merge(
        interval_range,
        on="Date",
        validate="one_to_one",
    )
    actual["Low"] = actual["Mid"] - actual["Range"] / 2
    actual["High"] = actual["Mid"] + actual["Range"] / 2
    return actual


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 2025, 7, 2026],
    )
    args = parser.parse_args()
    if DEVICE.type == "cpu":
        torch.set_num_threads(1)

    train_mid_dates, train_mid = load_scaled_series(
        "Midpoint_train_scaled.csv", "Mid"
    )
    val_mid_dates, val_mid = load_scaled_series("Midpoint_val_scaled.csv", "Mid")
    test_mid_dates, test_mid = load_scaled_series("Midpoint_test_scaled.csv", "Mid")
    train_range_dates, train_range = load_scaled_series(
        "Range_train_scaled.csv", "Range"
    )
    val_range_dates, val_range = load_scaled_series("Range_val_scaled.csv", "Range")
    test_range_dates, test_range = load_scaled_series("Range_test_scaled.csv", "Range")

    train_actual = load_actual("Midpoint_train.csv", "Range_train.csv")
    val_actual = load_actual("Midpoint_val.csv", "Range_val.csv")
    test_actual = load_actual("Midpoint_test.csv", "Rang_test.csv")
    close_actual = pd.read_csv(DATA_DIR / "VND=X.csv")[["Date", "Close"]]
    close_actual["Date"] = pd.to_datetime(close_actual["Date"], errors="raise")
    close_actual["Close"] = pd.to_numeric(close_actual["Close"], errors="raise")
    test_actual = test_actual.merge(
        close_actual,
        on="Date",
        validate="one_to_one",
    )
    if not np.isfinite(test_actual["Close"].to_numpy(dtype=float)).all():
        raise ValueError("Close actual contains NaN or infinite values")
    for split, dates, actual in (
        ("train", train_mid_dates, train_actual),
        ("validation", val_mid_dates, val_actual),
        ("test", test_mid_dates, test_actual),
    ):
        if not dates.reset_index(drop=True).equals(
            actual["Date"].reset_index(drop=True)
        ):
            raise ValueError(f"{split} dates do not align")

    midpoint_scaler = MinMaxScaler().fit(train_actual[["Mid"]])
    range_scaler = MinMaxScaler().fit(train_actual[["Range"]])
    train_midpoint = midpoint_scaler.transform(
        train_actual[["Mid"]]
    ).reshape(-1).astype(np.float32)
    train_range = range_scaler.transform(
        train_actual[["Range"]]
    ).reshape(-1).astype(np.float32)
    val_midpoint = midpoint_scaler.transform(
        val_actual[["Mid"]]
    ).reshape(-1).astype(np.float32)
    val_range = range_scaler.transform(
        val_actual[["Range"]]
    ).reshape(-1).astype(np.float32)
    test_midpoint = midpoint_scaler.transform(
        test_actual[["Mid"]]
    ).reshape(-1).astype(np.float32)
    test_range = range_scaler.transform(
        test_actual[["Range"]]
    ).reshape(-1).astype(np.float32)

    x_train, y_train = make_interval_windows(
        train_mid,
        train_range,
        train_midpoint,
        train_range,
        SEQ_LEN,
    )
    train_context = np.column_stack((train_mid, train_range))[-SEQ_LEN:]
    x_val, y_val = make_interval_windows(
        val_mid,
        val_range,
        val_midpoint,
        val_range,
        SEQ_LEN,
        context=train_context,
    )
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=256, shuffle=False)
    test_context = np.vstack(
        (
            np.column_stack((train_mid, train_range)),
            np.column_stack((val_mid, val_range)),
        )
    )[-SEQ_LEN:]
    x_test, _ = make_interval_windows(
        test_mid,
        test_range,
        test_midpoint,
        test_range,
        SEQ_LEN,
        context=test_context,
    )

    rows = []
    predictions: dict[str, object] = {
        "Date": test_actual["Date"],
        "Low actual": test_actual["Low"],
        "High actual": test_actual["High"],
        "Midpoint actual": test_actual["Mid"],
        "Range actual": test_actual["Range"],
        "Close actual": test_actual["Close"],
    }
    states = {}
    for seed in args.seeds:
        started = time.perf_counter()
        model, training_info = train_model(seed, x_train, y_train, val_loader)
        val_predictions = predict_deterministic(model, x_val)
        val_lower, val_upper = inverse_interval(
            val_predictions,
            midpoint_scaler,
            range_scaler,
        )
        offset, val_picp, val_mpiw = calibration_offset(
            val_lower,
            val_upper,
            val_actual["Low"].to_numpy(),
            val_actual["High"].to_numpy(),
        )

        test_predictions = predict_deterministic(model, x_test)
        lower, upper = inverse_interval(
            test_predictions,
            midpoint_scaler,
            range_scaler,
        )
        lower = lower - offset
        upper = upper + offset
        midpoint = (lower + upper) / 2
        interval_range = upper - lower
        picp = np.mean(
            (test_actual["Low"].to_numpy() >= lower)
            & (test_actual["High"].to_numpy() <= upper)
        )
        mpiw = np.mean(interval_range)
        close_mae = np.mean(
            np.abs(test_actual["Close"].to_numpy() - midpoint)
        )
        rows.append(
            {
                "Seed": seed,
                "Model": "Quantile GRU",
                "PICP95": picp,
                "MPIW95 (VND)": mpiw,
                "Midpoint MAE (VND)": np.mean(
                    np.abs(test_actual["Mid"].to_numpy() - midpoint)
                ),
                "Range MAE (VND)": np.mean(
                    np.abs(test_actual["Range"].to_numpy() - interval_range)
                ),
                "Close MAE (VND)": close_mae,
                "Validation PICP95": val_picp,
                "Validation MPIW95 (VND)": val_mpiw,
                "Calibration offset (VND)": offset,
                "Train seconds": time.perf_counter() - started,
                **training_info,
            }
        )
        prefix = f"Quantile GRU seed {seed}"
        predictions[f"{prefix} lower"] = lower
        predictions[f"{prefix} upper"] = upper
        predictions[f"{prefix} midpoint"] = midpoint
        predictions[f"{prefix} range"] = interval_range
        states[str(seed)] = {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        }
        del model
        print(
            f"Seed {seed}: PICP95={picp:.2%}, MPIW95={mpiw:.2f} VND, "
            f"offset={offset:.2f} VND",
            flush=True,
        )

    metrics = pd.DataFrame(rows)
    summary = {"Model": "Quantile GRU", "Runs": len(metrics)}
    for column in metrics.columns:
        if column not in ("Seed", "Model"):
            summary[f"{column} mean"] = metrics[column].mean()
            summary[f"{column} std"] = metrics[column].std(ddof=1)
    summary_frame = pd.DataFrame([summary])
    metrics.to_csv(ROOT / "quantile_metrics.csv", index=False)
    summary_frame.to_csv(ROOT / "quantile_summary.csv", index=False)
    pd.DataFrame(predictions).to_csv(ROOT / "quantile_predictions.csv", index=False)
    torch.save(
        {
            "config": {
                "seq_len": SEQ_LEN,
                "hidden_size": HIDDEN_SIZE,
                "dropout": DROPOUT,
                "learning_rate": LEARNING_RATE,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "low_quantile": LOW_QUANTILE,
                "high_quantile": HIGH_QUANTILE,
                "interval_loss_weight": INTERVAL_LOSS_WEIGHT,
                "coverage_loss_weight": COVERAGE_LOSS_WEIGHT,
                "point_loss_weight": POINT_LOSS_WEIGHT,
            },
            "models": states,
        },
        ROOT / "quantile_models.pt",
    )
    print("\nQuantile metrics:")
    print(metrics.round(4).to_string(index=False))
    print("\nQuantile summary:")
    print(summary_frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
