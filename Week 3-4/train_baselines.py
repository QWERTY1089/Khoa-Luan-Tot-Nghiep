from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATA_DIR = Path(r"D:\KLTN\Week 1")
OUTPUT_DIR = Path(__file__).resolve().parent
SEQ_LEN = 20
BATCH_SIZE = 32
HIDDEN_SIZE = 64
DROPOUT = 0.2
LEARNING_RATE = 1e-3
MAX_EPOCHS = 100
PATIENCE = 10
ELSTM_MEMBERS = 100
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


def make_windows(
    midpoint: np.ndarray,
    interval_range: np.ndarray,
    seq_len: int,
    context: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    current = np.column_stack((midpoint, interval_range)).astype(np.float32)
    prior = (
        np.empty((0, 2), dtype=np.float32)
        if context is None
        else np.asarray(context, dtype=np.float32)
    )
    values = np.concatenate((prior, current), axis=0)
    inputs, targets = [], []
    for index in range(len(prior), len(values)):
        if index >= seq_len:
            inputs.append(values[index - seq_len : index])
            targets.append(values[index])
    if not inputs:
        raise ValueError("Not enough data to create sequences")
    return (
        torch.from_numpy(np.asarray(inputs, dtype=np.float32)),
        torch.from_numpy(np.asarray(targets, dtype=np.float32)),
    )


class SequenceRegressor(nn.Module):
    def __init__(self, cell_type: str) -> None:
        super().__init__()
        cell = nn.GRU if cell_type == "GRU" else nn.LSTM
        self.rnn1 = cell(input_size=2, hidden_size=HIDDEN_SIZE, batch_first=True)
        self.dropout1 = nn.Dropout(DROPOUT)
        self.rnn2 = cell(
            input_size=HIDDEN_SIZE, hidden_size=HIDDEN_SIZE, batch_first=True
        )
        self.dropout2 = nn.Dropout(DROPOUT)
        self.output = nn.Linear(HIDDEN_SIZE, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.rnn1(inputs)
        sequence = self.dropout1(sequence)
        sequence, _ = self.rnn2(sequence)
        return self.output(self.dropout2(sequence[:, -1, :]))


def train_model(
    cell_type: str,
    seed: int,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    val_loader: DataLoader,
) -> tuple[SequenceRegressor, dict[str, float]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    shuffle_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=shuffle_generator,
    )
    model = SequenceRegressor(cell_type).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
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
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss, target_count = 0.0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                predictions = model(inputs)
                total_loss += nn.functional.mse_loss(
                    predictions, targets, reduction="sum"
                ).item()
                target_count += targets.numel()
        validation_loss = total_loss / target_count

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
        raise RuntimeError(f"{cell_type} training did not produce a checkpoint")
    model.load_state_dict(best_state)
    return model, {
        "best_val_mse_scaled": best_loss,
        "best_epoch": float(best_epoch),
        "train_seconds": time.perf_counter() - started,
    }


def predict_scaled(model: SequenceRegressor, inputs: torch.Tensor) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(inputs), batch_size=256, shuffle=False)
    batches = []
    with torch.no_grad():
        for (batch,) in loader:
            batches.append(model(batch.to(DEVICE)).cpu().numpy())
    return np.concatenate(batches, axis=0)


def inverse_predictions(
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
    return midpoint, np.maximum(interval_range, 0.0)


def mae_rmse(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float]:
    error = np.asarray(actual) - np.asarray(predicted)
    return float(np.mean(np.abs(error))), float(np.sqrt(np.mean(error**2)))


def cpu_state_dict(model: SequenceRegressor) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def main() -> None:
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

    for label, midpoint_dates, range_dates in (
        ("train", train_mid_dates, train_range_dates),
        ("validation", val_mid_dates, val_range_dates),
        ("test", test_mid_dates, test_range_dates),
    ):
        if not midpoint_dates.reset_index(drop=True).equals(
            range_dates.reset_index(drop=True)
        ):
            raise ValueError(f"Midpoint and range dates do not align in {label}")

    x_train, y_train = make_windows(train_mid, train_range, SEQ_LEN)
    train_context = np.column_stack((train_mid, train_range))[-SEQ_LEN:]
    x_val, y_val = make_windows(
        val_mid, val_range, SEQ_LEN, context=train_context
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val), batch_size=256, shuffle=False
    )
    test_context = np.vstack(
        (
            np.column_stack((train_mid, train_range)),
            np.column_stack((val_mid, val_range)),
        )
    )[-SEQ_LEN:]
    x_test, _ = make_windows(
        test_mid, test_range, SEQ_LEN, context=test_context
    )

    single_predictions: dict[str, np.ndarray] = {}
    training_info: dict[str, dict[str, float]] = {}
    saved_single_models: dict[str, dict[str, torch.Tensor]] = {}
    for name, cell_type, seed in (
        ("Single-Run GRU", "GRU", 123),
        ("Single-Run LSTM", "LSTM", 123),
    ):
        print(f"Training {name}...")
        model, training_info[name] = train_model(
            cell_type, seed, x_train, y_train, val_loader
        )
        single_predictions[name] = predict_scaled(model, x_test)
        saved_single_models[name] = cpu_state_dict(model)
        del model

    print(f"Training ELSTM with {ELSTM_MEMBERS} independent LSTM models...")
    ensemble_started = time.perf_counter()
    ensemble_predictions = []
    saved_ensemble_models = []
    ensemble_info = []
    for member in range(ELSTM_MEMBERS):
        model, info = train_model(
            "LSTM", 1000 + member, x_train, y_train, val_loader
        )
        ensemble_predictions.append(predict_scaled(model, x_test))
        saved_ensemble_models.append(cpu_state_dict(model))
        ensemble_info.append(info)
        del model
        if (member + 1) % 10 == 0:
            print(f"  ELSTM progress: {member + 1}/{ELSTM_MEMBERS}")

    ensemble_elapsed = time.perf_counter() - ensemble_started
    ensemble_predictions_scaled = np.stack(ensemble_predictions, axis=0)
    training_info["ELSTM (M=100)"] = {
        "best_val_mse_scaled": float(
            np.mean([item["best_val_mse_scaled"] for item in ensemble_info])
        ),
        "best_epoch": float(np.mean([item["best_epoch"] for item in ensemble_info])),
        "train_seconds": ensemble_elapsed,
    }

    midpoint_scaler = MinMaxScaler().fit(
        pd.read_csv(DATA_DIR / "Midpoint_train.csv")[["Mid"]]
    )
    range_scaler = MinMaxScaler().fit(
        pd.read_csv(DATA_DIR / "Range_train.csv")[["Range"]]
    )
    raw_mid_test = pd.read_csv(DATA_DIR / "Midpoint_test.csv")
    raw_range_test = pd.read_csv(DATA_DIR / "Rang_test.csv")
    close_frame = pd.read_csv(DATA_DIR / "VND=X.csv")[["Date", "Close"]]
    for frame in (raw_mid_test, raw_range_test, close_frame):
        frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    actual = (
        raw_mid_test[["Date", "Mid"]]
        .merge(
            raw_range_test[["Date", "Range"]],
            on="Date",
            validate="one_to_one",
        )
        .merge(close_frame, on="Date", validate="one_to_one")
    )
    if not actual["Date"].reset_index(drop=True).equals(
        test_mid_dates.reset_index(drop=True)
    ):
        raise ValueError("Raw test dates do not match scaled test dates")
    if len(actual) != len(x_test):
        raise ValueError("Test predictions and actual values have different lengths")

    actual_mid = actual["Mid"].to_numpy(dtype=float)
    actual_range = actual["Range"].to_numpy(dtype=float)
    actual_close = actual["Close"].to_numpy(dtype=float)
    dates = actual["Date"]
    metrics = []
    result_columns: dict[str, object] = {"Date": dates, "Close actual": actual_close}

    for name, predictions_scaled in single_predictions.items():
        midpoint, interval_range = inverse_predictions(
            predictions_scaled, midpoint_scaler, range_scaler
        )
        lower = midpoint - interval_range / 2
        upper = midpoint + interval_range / 2
        close_mae, close_rmse = mae_rmse(actual_close, midpoint)
        mid_mae, mid_rmse = mae_rmse(actual_mid, midpoint)
        range_mae, range_rmse = mae_rmse(actual_range, interval_range)
        metrics.append(
            {
                "Model": name,
                "Close MAE (VND)": close_mae,
                "Close RMSE (VND)": close_rmse,
                "Mid MAE (VND)": mid_mae,
                "Mid RMSE (VND)": mid_rmse,
                "Range MAE (VND)": range_mae,
                "Range RMSE (VND)": range_rmse,
                "Range PICP": np.mean((actual_close >= lower) & (actual_close <= upper)),
                "Range MPIW (VND)": np.mean(upper - lower),
                "Train seconds": training_info[name]["train_seconds"],
            }
        )
        result_columns[f"{name} midpoint"] = midpoint
        result_columns[f"{name} lower"] = lower
        result_columns[f"{name} upper"] = upper

    ensemble_mid, ensemble_range = inverse_predictions(
        ensemble_predictions_scaled, midpoint_scaler, range_scaler
    )
    mean_mid = ensemble_mid.mean(axis=0)
    mean_range = ensemble_range.mean(axis=0)
    range_lower = mean_mid - mean_range / 2
    range_upper = mean_mid + mean_range / 2
    close_mae, close_rmse = mae_rmse(actual_close, mean_mid)
    mid_mae, mid_rmse = mae_rmse(actual_mid, mean_mid)
    range_mae, range_rmse = mae_rmse(actual_range, mean_range)
    metrics.append(
        {
            "Model": "ELSTM (M=100)",
            "Close MAE (VND)": close_mae,
            "Close RMSE (VND)": close_rmse,
            "Mid MAE (VND)": mid_mae,
            "Mid RMSE (VND)": mid_rmse,
            "Range MAE (VND)": range_mae,
            "Range RMSE (VND)": range_rmse,
            "Range PICP": np.mean(
                (actual_close >= range_lower) & (actual_close <= range_upper)
            ),
            "Range MPIW (VND)": np.mean(range_upper - range_lower),
            "Train seconds": training_info["ELSTM (M=100)"]["train_seconds"],
        }
    )

    lower_members = ensemble_mid - ensemble_range / 2
    upper_members = ensemble_mid + ensemble_range / 2
    lower95 = lower_members.mean(axis=0) - 1.96 * lower_members.std(
        axis=0, ddof=1
    )
    upper95 = upper_members.mean(axis=0) + 1.96 * upper_members.std(
        axis=0, ddof=1
    )
    ensemble_picp95 = np.mean((actual_close >= lower95) & (actual_close <= upper95))
    ensemble_mpiw95 = np.mean(upper95 - lower95)
    result_columns["ELSTM 95% lower"] = lower95
    result_columns["ELSTM 95% upper"] = upper95

    metrics_frame = pd.DataFrame(metrics)
    training_frame = pd.DataFrame(training_info).T.rename_axis("Model").reset_index()
    predictions_frame = pd.DataFrame(result_columns)
    metrics_path = OUTPUT_DIR / "baseline_metrics.csv"
    predictions_path = OUTPUT_DIR / "baseline_test_predictions.csv"
    checkpoint_path = OUTPUT_DIR / "baseline_models.pt"
    metrics_frame.to_csv(metrics_path, index=False)
    predictions_frame.to_csv(predictions_path, index=False)
    torch.save(
        {
            "config": {
                "seq_len": SEQ_LEN,
                "hidden_size": HIDDEN_SIZE,
                "dropout": DROPOUT,
                "elstm_members": ELSTM_MEMBERS,
            },
            "single_models": saved_single_models,
            "elstm_models": saved_ensemble_models,
        },
        checkpoint_path,
    )

    plt.figure(figsize=(14, 6))
    plt.plot(dates, actual_close, label="Close actual", color="black")
    plt.plot(dates, mean_mid, label="ELSTM midpoint forecast", color="blue")
    plt.fill_between(
        dates,
        lower95,
        upper95,
        alpha=0.2,
        color="blue",
        label="ELSTM ensemble 95% interval",
    )
    plt.title("Baseline models: USD/VND test forecast")
    plt.xlabel("Date")
    plt.ylabel("Exchange rate (VND)")
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "baseline_test_plot.png", dpi=150)
    plt.show()

    print(f"Device: {DEVICE}")
    print(f"ELSTM ensemble 95% PICP: {ensemble_picp95:.2%}")
    print(f"ELSTM ensemble 95% MPIW: {ensemble_mpiw95:.2f} VND")
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Checkpoints: {checkpoint_path}")
    print(f"Plot: {OUTPUT_DIR / 'baseline_test_plot.png'}")
    print("\nTest metrics:")
    print(metrics_frame.round(3).to_string(index=False))
    print("\nTraining summary:")
    print(training_frame.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
