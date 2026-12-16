from __future__ import annotations

import runpy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
BASELINE_SCRIPT = ROOT / "train_baselines.py"
DATA_DIR = Path(r"D:\KLTN\Week 1")
SEEDS = (42, 123, 2025, 7, 2026)
MC_PASSES = 100
ELSTM_MEMBERS = 100
INTERVAL_METHOD = "percentile95"


def percentile_interval(
    midpoint_draws: np.ndarray, range_draws: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    low_draws = midpoint_draws - range_draws / 2
    high_draws = midpoint_draws + range_draws / 2
    return (
        np.percentile(low_draws, 2.5, axis=0),
        np.percentile(high_draws, 97.5, axis=0),
    )


def main() -> None:
    definitions = runpy.run_path(str(BASELINE_SCRIPT), run_name="baseline_definitions")
    load_scaled_series = definitions["load_scaled_series"]
    make_windows = definitions["make_windows"]
    train_model = definitions["train_model"]
    predict_scaled = definitions["predict_scaled"]
    inverse_predictions = definitions["inverse_predictions"]
    cpu_state_dict = definitions["cpu_state_dict"]
    SequenceRegressor = definitions["SequenceRegressor"]
    DataLoader = definitions["DataLoader"]
    TensorDataset = definitions["TensorDataset"]
    DEVICE = definitions["DEVICE"]
    SEQ_LEN = definitions["SEQ_LEN"]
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

    for split, midpoint_dates, range_dates in (
        ("train", train_mid_dates, train_range_dates),
        ("validation", val_mid_dates, val_range_dates),
        ("test", test_mid_dates, test_range_dates),
    ):
        if not midpoint_dates.reset_index(drop=True).equals(
            range_dates.reset_index(drop=True)
        ):
            raise ValueError(f"Midpoint and Range dates do not align in {split}")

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
        raise ValueError("Raw and scaled test dates do not align")
    if len(actual) != len(x_test):
        raise ValueError("Test labels and test windows do not align")

    actual_mid = actual["Mid"].to_numpy(dtype=float)
    actual_range = actual["Range"].to_numpy(dtype=float)
    actual_close = actual["Close"].to_numpy(dtype=float)
    actual_low = actual_mid - actual_range / 2
    actual_high = actual_mid + actual_range / 2
    model_names = (
        "MC Dropout GRU",
        "Single-Run GRU",
        "Single-Run LSTM",
        "ELSTM (M=100)",
    )
    rows = []
    predictions: dict[str, object] = {
        "Date": actual["Date"],
        "Midpoint actual": actual_mid,
        "Range actual": actual_range,
        "Close actual": actual_close,
    }
    saved_checkpoints: dict[str, object] = {
        "seeds": SEEDS,
        "mc_passes": MC_PASSES,
        "elstm_members": ELSTM_MEMBERS,
        "interval_method": INTERVAL_METHOD,
        "models": {},
    }
    per_seed_path = ROOT / "multiseed_metrics.csv"
    aggregate_path = ROOT / "multiseed_summary.csv"
    prediction_path = ROOT / "multiseed_test_predictions.csv"
    checkpoint_path = ROOT / "multiseed_models.pt"

    if checkpoint_path.exists():
        previous = torch.load(checkpoint_path, map_location="cpu")
        if previous.get("mc_passes") != MC_PASSES:
            raise ValueError("Existing checkpoint uses a different MC_PASSES value")
        if previous.get("elstm_members") != ELSTM_MEMBERS:
            raise ValueError(
                "Existing checkpoint uses a different ELSTM_MEMBERS value"
            )
        recompute_intervals = (
            previous.get("interval_method") != INTERVAL_METHOD
        )

        previous_seeds = {
            int(seed): models
            for seed, models in previous.get("models", {}).items()
        }
        if not set(previous_seeds).issubset(SEEDS):
            raise ValueError(
                "Existing checkpoint contains seeds not listed in SEEDS"
            )
        if not per_seed_path.exists() or not prediction_path.exists():
            raise RuntimeError(
                "Existing checkpoint requires its metrics and predictions CSVs"
            )

        previous_metrics = pd.read_csv(per_seed_path)
        previous_predictions = pd.read_csv(
            prediction_path, parse_dates=["Date"]
        )
        expected_runs = {
            (seed, model_name)
            for seed in previous_seeds
            for model_name in model_names
        }
        actual_runs = {
            (int(row.Seed), row.Model)
            for row in previous_metrics.itertuples(index=False)
        }
        if actual_runs != expected_runs:
            raise ValueError(
                "Existing metrics do not match the seeds in the checkpoint"
            )
        if not previous_predictions["Date"].reset_index(drop=True).equals(
            actual["Date"].reset_index(drop=True)
        ):
            raise ValueError(
                "Existing prediction dates do not match the current test set"
            )

        for seed in previous_seeds:
            for model_name in model_names:
                prefix = f"{model_name} seed {seed}"
                required_columns = [
                    f"{prefix} midpoint",
                    f"{prefix} range",
                    f"{prefix} range lower",
                    f"{prefix} range upper",
                ]
                if model_name in ("MC Dropout GRU", "ELSTM (M=100)"):
                    required_columns.extend(
                        (
                            f"{prefix} uncertainty lower95",
                            f"{prefix} uncertainty upper95",
                        )
                    )
                missing_columns = [
                    column
                    for column in required_columns
                    if column not in previous_predictions
                ]
                if missing_columns:
                    raise ValueError(
                        "Existing predictions are missing columns: "
                        + ", ".join(missing_columns)
                    )

        rows.extend(previous_metrics.to_dict(orient="records"))
        predictions = previous_predictions.to_dict(orient="list")
        saved_checkpoints = previous
        saved_checkpoints["models"] = previous_seeds
        saved_checkpoints["seeds"] = SEEDS
        saved_checkpoints["interval_method"] = INTERVAL_METHOD
        print(
            "Resuming from completed seeds: "
            + ", ".join(str(seed) for seed in sorted(previous_seeds)),
            flush=True,
        )
    elif per_seed_path.exists() or prediction_path.exists():
        raise RuntimeError(
            "Existing metrics or predictions were found without a checkpoint; "
            "refusing to overwrite them"
        )

    def evaluate(
        seed: int,
        model_name: str,
        midpoint_pred: np.ndarray,
        range_pred: np.ndarray,
        lower95: np.ndarray | None = None,
        upper95: np.ndarray | None = None,
        train_seconds: float = float("nan"),
    ) -> None:
        midpoint_pred = np.asarray(midpoint_pred).reshape(-1)
        range_pred = np.maximum(np.asarray(range_pred).reshape(-1), 0.0)
        if len(midpoint_pred) != len(actual_mid) or len(range_pred) != len(actual_range):
            raise ValueError(f"Prediction length mismatch for {model_name}, seed {seed}")

        interval_low = midpoint_pred - range_pred / 2
        interval_high = midpoint_pred + range_pred / 2
        close_mae, close_rmse = definitions["mae_rmse"](
            actual_close, midpoint_pred
        )
        mid_mae, mid_rmse = definitions["mae_rmse"](actual_mid, midpoint_pred)
        range_mae, range_rmse = definitions["mae_rmse"](
            actual_range, range_pred
        )
        rows.append(
            {
                "Seed": seed,
                "Model": model_name,
                "Close MAE (VND)": close_mae,
                "Close RMSE (VND)": close_rmse,
                "Mid MAE (VND)": mid_mae,
                "Mid RMSE (VND)": mid_rmse,
                "Range MAE (VND)": range_mae,
                "Range RMSE (VND)": range_rmse,
                "Range PICP": np.mean(
                    (actual_low >= interval_low)
                    & (actual_high <= interval_high)
                ),
                "Range MPIW (VND)": np.mean(interval_high - interval_low),
                "Uncertainty PICP95": (
                    np.mean(
                        (actual_low >= lower95) & (actual_high <= upper95)
                    )
                    if lower95 is not None and upper95 is not None
                    else np.nan
                ),
                "Uncertainty MPIW95 (VND)": (
                    np.mean(upper95 - lower95)
                    if lower95 is not None and upper95 is not None
                    else np.nan
                ),
                "Train seconds": train_seconds,
            }
        )
        prefix = f"{model_name} seed {seed}"
        predictions[f"{prefix} midpoint"] = midpoint_pred
        predictions[f"{prefix} range"] = range_pred
        predictions[f"{prefix} range lower"] = interval_low
        predictions[f"{prefix} range upper"] = interval_high
        if lower95 is not None and upper95 is not None:
            predictions[f"{prefix} uncertainty lower95"] = lower95
            predictions[f"{prefix} uncertainty upper95"] = upper95

    if checkpoint_path.exists() and recompute_intervals:
        print(
            "Recomputing 95% intervals with empirical percentiles "
            "from saved checkpoints...",
            flush=True,
        )
        mc_loader = DataLoader(TensorDataset(x_test), batch_size=256, shuffle=False)

        for seed in sorted(saved_checkpoints["models"]):
            seed_models = saved_checkpoints["models"][seed]

            mc_model = SequenceRegressor("GRU").to(DEVICE)
            mc_model.load_state_dict(seed_models["MC Dropout GRU"])
            torch.manual_seed(seed + 500_000)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + 500_000)
            mc_model.train()
            mc_scaled_draws = []
            with torch.no_grad():
                for _ in range(MC_PASSES):
                    batches = [
                        mc_model(batch.to(DEVICE)).cpu().numpy()
                        for (batch,) in mc_loader
                    ]
                    mc_scaled_draws.append(np.concatenate(batches, axis=0))
            mc_mid_draws, mc_range_draws = inverse_predictions(
                np.stack(mc_scaled_draws, axis=0),
                midpoint_scaler,
                range_scaler,
            )
            mc_lower95, mc_upper95 = percentile_interval(
                mc_mid_draws, np.maximum(mc_range_draws, 0.0)
            )
            del mc_model

            ensemble_midpoints = []
            ensemble_ranges = []
            for state in seed_models["ELSTM (M=100)"]:
                member = SequenceRegressor("LSTM").to(DEVICE)
                member.load_state_dict(state)
                member_scaled = predict_scaled(member, x_test)
                member_mid, member_range = inverse_predictions(
                    member_scaled, midpoint_scaler, range_scaler
                )
                ensemble_midpoints.append(member_mid)
                ensemble_ranges.append(np.maximum(member_range, 0.0))
                del member
            ensemble_lower95, ensemble_upper95 = percentile_interval(
                np.stack(ensemble_midpoints, axis=0),
                np.stack(ensemble_ranges, axis=0),
            )

            for model_name in model_names:
                prefix = f"{model_name} seed {seed}"
                interval_low = (
                    np.asarray(predictions[f"{prefix} midpoint"])
                    - np.asarray(predictions[f"{prefix} range"]) / 2
                )
                interval_high = (
                    np.asarray(predictions[f"{prefix} midpoint"])
                    + np.asarray(predictions[f"{prefix} range"]) / 2
                )
                metric_row = next(
                    row
                    for row in rows
                    if row["Seed"] == seed and row["Model"] == model_name
                )
                metric_row["Range PICP"] = np.mean(
                    (actual_low >= interval_low) & (actual_high <= interval_high)
                )

                if model_name == "MC Dropout GRU":
                    lower95, upper95 = mc_lower95, mc_upper95
                elif model_name == "ELSTM (M=100)":
                    lower95, upper95 = ensemble_lower95, ensemble_upper95
                else:
                    continue

                metric_row["Uncertainty PICP95"] = np.mean(
                    (actual_low >= lower95) & (actual_high <= upper95)
                )
                metric_row["Uncertainty MPIW95 (VND)"] = np.mean(
                    upper95 - lower95
                )
                predictions[f"{prefix} uncertainty lower95"] = lower95
                predictions[f"{prefix} uncertainty upper95"] = upper95

        print("Saved-checkpoint interval recomputation complete.", flush=True)

    for run_index, seed in enumerate(SEEDS, start=1):
        if seed in saved_checkpoints["models"]:
            print(f"\n[{run_index}/{len(SEEDS)}] Seed {seed} already completed; skipping")
            continue
        print(
            f"\n[{run_index}/{len(SEEDS)}] Training models with seed {seed}",
            flush=True,
        )
        seed_checkpoints = {}

        # Train one GRU for this seed; use stochastic dropout at test time.
        started = time.perf_counter()
        mc_model, _ = train_model("GRU", seed, x_train, y_train, val_loader)
        mc_train_seconds = time.perf_counter() - started
        torch.manual_seed(seed + 500_000)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + 500_000)
        mc_model.train()
        mc_loader = DataLoader(
            TensorDataset(x_test), batch_size=256, shuffle=False
        )
        mc_scaled_draws = []
        with torch.no_grad():
            for _ in range(MC_PASSES):
                batches = []
                for (batch,) in mc_loader:
                    batches.append(mc_model(batch.to(DEVICE)).cpu().numpy())
                mc_scaled_draws.append(np.concatenate(batches, axis=0))

        mc_scaled_draws = np.stack(mc_scaled_draws, axis=0)
        mc_mid_draws, mc_range_draws = inverse_predictions(
            mc_scaled_draws, midpoint_scaler, range_scaler
        )
        mc_range_draws = np.maximum(mc_range_draws, 0.0)
        mc_midpoint = mc_mid_draws.mean(axis=0)
        mc_range = mc_range_draws.mean(axis=0)
        mc_lower95, mc_upper95 = percentile_interval(
            mc_mid_draws, mc_range_draws
        )
        evaluate(
            seed,
            "MC Dropout GRU",
            mc_midpoint,
            mc_range,
            mc_lower95,
            mc_upper95,
            mc_train_seconds,
        )
        seed_checkpoints["MC Dropout GRU"] = cpu_state_dict(mc_model)
        del mc_model
        print(
            f"  MC Dropout GRU complete ({mc_train_seconds:.1f}s train)",
            flush=True,
        )

        for model_name, cell_type, model_seed in (
            ("Single-Run GRU", "GRU", seed + 10_000),
            ("Single-Run LSTM", "LSTM", seed + 20_000),
        ):
            started = time.perf_counter()
            model, info = train_model(
                cell_type, model_seed, x_train, y_train, val_loader
            )
            train_seconds = time.perf_counter() - started
            prediction_scaled = predict_scaled(model, x_test)
            midpoint, interval_range = inverse_predictions(
                prediction_scaled, midpoint_scaler, range_scaler
            )
            evaluate(
                seed,
                model_name,
                midpoint,
                interval_range,
                train_seconds=train_seconds,
            )
            seed_checkpoints[model_name] = cpu_state_dict(model)
            del model
            print(
                f"  {model_name} complete ({train_seconds:.1f}s train)",
                flush=True,
            )

        ensemble_started = time.perf_counter()
        ensemble_midpoints = []
        ensemble_ranges = []
        ensemble_states = []
        for member in range(ELSTM_MEMBERS):
            member_seed = seed * 10_000 + 1_000 + member
            model, _ = train_model(
                "LSTM", member_seed, x_train, y_train, val_loader
            )
            member_scaled = predict_scaled(model, x_test)
            member_mid, member_range = inverse_predictions(
                member_scaled, midpoint_scaler, range_scaler
            )
            ensemble_midpoints.append(member_mid)
            ensemble_ranges.append(np.maximum(member_range, 0.0))
            ensemble_states.append(cpu_state_dict(model))
            del model
            if (member + 1) % 10 == 0:
                print(
                    f"  ELSTM seed {seed}: {member + 1}/{ELSTM_MEMBERS}",
                    flush=True,
                )

        ensemble_seconds = time.perf_counter() - ensemble_started
        ensemble_midpoints_array = np.stack(ensemble_midpoints, axis=0)
        ensemble_ranges_array = np.stack(ensemble_ranges, axis=0)
        ensemble_midpoint = ensemble_midpoints_array.mean(axis=0)
        ensemble_range = ensemble_ranges_array.mean(axis=0)
        ensemble_lower95, ensemble_upper95 = percentile_interval(
            ensemble_midpoints_array, ensemble_ranges_array
        )
        evaluate(
            seed,
            "ELSTM (M=100)",
            ensemble_midpoint,
            ensemble_range,
            ensemble_lower95,
            ensemble_upper95,
            ensemble_seconds,
        )
        seed_checkpoints["ELSTM (M=100)"] = ensemble_states
        saved_checkpoints["models"][seed] = seed_checkpoints
        # Persist completed seeds so an interrupted long ELSTM run can resume
        # from the saved results instead of losing all prior completed runs.
        completed_metrics = pd.DataFrame(
            [row for row in rows if row["Seed"] in saved_checkpoints["models"]]
        )
        completed_metrics.to_csv(per_seed_path, index=False)
        pd.DataFrame(predictions).to_csv(prediction_path, index=False)
        torch.save(saved_checkpoints, checkpoint_path)
        print(
            f"  ELSTM seed {seed} complete ({ensemble_seconds / 60:.1f} min)",
            flush=True,
        )

    per_seed = pd.DataFrame(rows)
    aggregate_rows = []
    metric_columns = [
        column for column in per_seed.columns
        if column not in ("Seed", "Model")
    ]
    for model_name in model_names:
        model_rows = per_seed[per_seed["Model"] == model_name]
        summary = {"Model": model_name, "Runs": len(model_rows)}
        for metric in metric_columns:
            summary[f"{metric} mean"] = model_rows[metric].mean()
            summary[f"{metric} std"] = model_rows[metric].std(ddof=1)
        aggregate_rows.append(summary)
    aggregate = pd.DataFrame(aggregate_rows)

    per_seed.to_csv(per_seed_path, index=False)
    aggregate.to_csv(aggregate_path, index=False)
    pd.DataFrame(predictions).to_csv(prediction_path, index=False)
    torch.save(saved_checkpoints, checkpoint_path)

    print("\nPer-seed metrics:")
    print(per_seed.round(4).to_string(index=False))
    print("\nMean and standard deviation across seeds:")
    print(aggregate.round(4).to_string(index=False))
    print(f"\nSaved per-seed metrics: {per_seed_path}")
    print(f"Saved aggregate summary: {aggregate_path}")
    print(f"Saved test predictions: {prediction_path}")
    print(f"Saved model checkpoints: {checkpoint_path}")


if __name__ == "__main__":
    main()
