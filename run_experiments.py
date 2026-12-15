#!/usr/bin/env python3
"""Train, evaluate and plot the baseline and the three recurrent models.

Outputs are written to ``results/``: CSV tables, a metadata JSON file and
figures. The test split is used only for the final metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from chess_data import DEFAULT_MAX_GAMES, MOVE_OFFSET, load_dataset, make_windows
from comparison_plots import generate_all_plots
from models import DEFAULT_DROPOUT, DEFAULT_EMBEDDING_DIM, DEFAULT_UNITS
from train_models import (
    BUILDERS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_PATIENCE,
    train_one,
)

MODEL_ORDER = ("rnn", "lstm", "gru")
MODEL_LABELS = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU"}
BASELINE_LABEL = "Bigram baseline"
# The chosen alpha is validated on the validation split.  The grid is broad
# because the best amount of smoothing changes with the size of the training
# set.  It spans the range from almost-no-smoothing to nearly-unigram-like
# predictions.
BIGRAM_ALPHA_GRID = tuple(
    round(float(alpha), 3) for alpha in np.geomspace(1.0, 1000.0, 25)
)

METRIC_FIELDS = [
    "model",
    "window",
    "parameters",
    "training_time_s",
    "epochs",
    "best_epoch",
    "val_loss",
    "test_loss",
    "top1_accuracy_pct",
    "top5_accuracy_pct",
]


def compute_metrics(probabilities: np.ndarray, targets: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    picked = probabilities[np.arange(targets.size), targets]
    loss = float(-np.log(np.clip(picked, 1e-12, 1.0)).mean())

    move_probs = probabilities[:, MOVE_OFFSET:]
    target_idx = targets - MOVE_OFFSET
    top1 = float((move_probs.argmax(axis=1) == target_idx).mean())
    k = min(5, move_probs.shape[1])
    top_idx = np.argpartition(move_probs, move_probs.shape[1] - k, axis=1)[:, -k:]
    top5 = float((top_idx == target_idx[:, None]).any(axis=1).mean())
    return {
        "test_loss": loss,
        "top1_accuracy_pct": 100.0 * top1,
        "top5_accuracy_pct": 100.0 * top5,
    }


def fit_bigram_baseline(train, num_classes: int):
    """Fit the add-alpha bigram counts on the training windows.

    The smoothing strength is selected separately on the validation split by
    :func:`select_bigram_alpha`, so the test split is not used for tuning.
    """
    previous = train.X[:, -1].astype(np.int64)
    targets = train.y.astype(np.int64)
    counts = np.zeros((num_classes, num_classes), dtype=np.float32)
    np.add.at(counts, (previous, targets), 1.0)
    totals = counts.sum(axis=1)
    unigram = np.bincount(targets, minlength=num_classes).astype(np.float32)
    unigram /= unigram.sum()
    # A vocabulary move can occur as history but never as a target in a small
    # training set.  Keep the unigram prior strictly positive so smoothing
    # never assigns a zero probability to a valid target class.
    unigram = np.clip(unigram, 1e-12, None)
    unigram /= unigram.sum()
    return counts, totals, unigram


def bigram_cross_entropy(
    split, counts, totals, unigram, alpha: float
) -> float:
    """Cross-entropy of the smoothed bigram without materialising all classes."""
    previous = split.X[:, -1].astype(np.int64)
    targets = split.y.astype(np.int64)
    numerators = counts[previous, targets] + alpha * unigram[targets]
    denominators = totals[previous] + alpha
    return float(np.mean(np.log(denominators) - np.log(numerators)))


def select_bigram_alpha(
    val, counts, totals, unigram, alphas=BIGRAM_ALPHA_GRID
) -> tuple[float, float]:
    """Pick the smoothing strength with the lowest validation cross-entropy."""
    if val.y.size == 0:
        raise ValueError("Validation windows are empty; cannot tune the baseline.")
    best_alpha = None
    best_loss = float("inf")
    for alpha in alphas:
        loss = bigram_cross_entropy(val, counts, totals, unigram, float(alpha))
        if loss < best_loss:
            best_alpha = float(alpha)
            best_loss = loss
    if best_alpha is None:
        raise ValueError("At least one baseline alpha must be supplied.")
    return best_alpha, best_loss


def predict_bigram(moves: np.ndarray, counts, totals, unigram, alpha: float) -> np.ndarray:
    previous = moves[:, -1].astype(np.int64)
    return ((counts[previous] + alpha * unigram) / (totals[previous] + alpha)[:, None]).astype(
        np.float32
    )


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_primary_summary(rows: list[dict], window: int) -> None:
    print(f"\nTest results at window {window}:", flush=True)
    print(
        f"{'model':<16}{'params':>10}{'train_s':>9}{'test_loss':>10}"
        f"{'top1':>8}{'top5':>8}"
    )
    for row in rows:
        params = "-" if row["parameters"] is None else f"{row['parameters']:,}"
        time = "-" if row["training_time_s"] is None else f"{row['training_time_s']:.1f}"
        print(
            f"{row['model']:<16}{params:>10}{time:>9}"
            f"{row['test_loss']:>10.4f}{row['top1_accuracy_pct']:>8.2f}"
            f"{row['top5_accuracy_pct']:>8.2f}",
            flush=True,
        )


def train_window_models(
    data,
    window: int,
    train,
    val,
    test,
    args,
    *,
    primary: bool,
) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    history_rows: list[dict] = []
    for architecture in MODEL_ORDER:
        if primary:
            model_path = args.models_dir / f"{architecture}.keras"
        else:
            model_path = args.models_dir / "sweep" / f"{architecture}_w{window}.keras"
        model_path.parent.mkdir(parents=True, exist_ok=True)

        model, history, training_seconds = train_one(
            architecture,
            train,
            val,
            num_classes=data.num_classes,
            window=window,
            epochs=args.epochs,
            batch_size=args.batch_size,
            units=args.units,
            embedding_dim=args.embedding_dim,
            dropout=args.dropout,
            patience=args.patience,
            seed=args.seed,
            model_path=model_path,
        )
        probabilities = model.predict(test.X, batch_size=512, verbose=0)
        metrics = compute_metrics(probabilities, test.y)
        del probabilities

        validation_loss = history.history["val_loss"]
        rows.append(
            {
                "model": MODEL_LABELS[architecture],
                "window": window,
                "parameters": int(model.count_params()),
                "training_time_s": round(training_seconds, 2),
                "epochs": len(validation_loss),
                "best_epoch": int(np.argmin(validation_loss)) + 1,
                "val_loss": round(float(min(validation_loss)), 4),
                "test_loss": round(metrics["test_loss"], 4),
                "top1_accuracy_pct": round(metrics["top1_accuracy_pct"], 3),
                "top5_accuracy_pct": round(metrics["top5_accuracy_pct"], 3),
            }
        )
        for epoch, (loss, val_loss) in enumerate(
            zip(history.history["loss"], history.history["val_loss"]), start=1
        ):
            history_rows.append(
                {
                    "model": MODEL_LABELS[architecture],
                    "window": window,
                    "epoch": epoch,
                    "loss": round(float(loss), 4),
                    "val_loss": round(float(val_loss), 4),
                }
            )
        print(
            f"    {training_seconds:.1f}s | loss {metrics['test_loss']:.3f} | "
            f"top-1 {metrics['top1_accuracy_pct']:.2f}%",
            flush=True,
        )
    return rows, history_rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the chess-model comparison and save results.")
    parser.add_argument("--data", type=Path, default=Path("data/chess_sequences.npz"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--windows", nargs="+", type=int, default=[2, 4, 8, 16])
    parser.add_argument("--primary-window", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--units", type=int, default=DEFAULT_UNITS)
    parser.add_argument("--embedding-dim", type=int, default=DEFAULT_EMBEDDING_DIM)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.primary_window not in args.windows:
        raise SystemExit("--primary-window must be one of --windows.")
    args.windows = sorted(set(args.windows))
    if args.primary_window != max(args.windows):
        raise SystemExit(
            "--primary-window must equal the largest window so every sequence "
            "length is evaluated on the same target positions."
        )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.results_dir / "figures"

    data = load_dataset(args.data)
    print(
        f"Dataset: {data.num_games:,} games | {data.num_classes:,} classes | "
        f"{len(data.vocab):,} vocabulary moves.",
        flush=True,
    )
    if data.num_games < DEFAULT_MAX_GAMES:
        print(
            f"Warning: this dataset has {data.num_games:,} games, below the "
            f"default {DEFAULT_MAX_GAMES:,}. Rebuild it with chess_data.py for "
            "the larger run.",
            flush=True,
        )
    split_counts: dict[int, dict[str, int]] = {}

    print(f"Primary window {args.primary_window}:", flush=True)
    train = make_windows(
        data, "train", window=args.primary_window, min_history=args.primary_window
    )
    val = make_windows(
        data, "val", window=args.primary_window, min_history=args.primary_window
    )
    test = make_windows(
        data, "test", window=args.primary_window, min_history=args.primary_window
    )
    primary_test_targets = test.y.copy()
    split_counts[args.primary_window] = {
        "train": int(train.y.size),
        "val": int(val.y.size),
        "test": int(test.y.size),
    }
    print(
        f"  {train.y.size:,} train / {val.y.size:,} val / {test.y.size:,} test examples",
        flush=True,
    )

    baseline_counts, baseline_totals, baseline_unigram = fit_bigram_baseline(
        train, data.num_classes
    )
    baseline_alpha, baseline_val_loss = select_bigram_alpha(
        val, baseline_counts, baseline_totals, baseline_unigram
    )
    print(
        f"  baseline alpha {baseline_alpha:g} (validation CE {baseline_val_loss:.4f})",
        flush=True,
    )
    baseline_probs = predict_bigram(
        test.X, baseline_counts, baseline_totals, baseline_unigram, baseline_alpha
    )
    baseline_metrics = compute_metrics(baseline_probs, test.y)
    del baseline_probs

    primary_model_rows, history_rows = train_window_models(
        data,
        args.primary_window,
        train,
        val,
        test,
        args,
        primary=True,
    )
    sequence_rows = list(primary_model_rows)

    for window in args.windows:
        if window == args.primary_window:
            continue
        print(f"Window {window} (same target positions):", flush=True)
        train = make_windows(
            data,
            "train",
            window=window,
            min_history=window,
            min_ply=args.primary_window,
        )
        val = make_windows(
            data,
            "val",
            window=window,
            min_history=window,
            min_ply=args.primary_window,
        )
        test = make_windows(
            data,
            "test",
            window=window,
            min_history=window,
            min_ply=args.primary_window,
        )
        if not np.array_equal(test.y, primary_test_targets):
            raise RuntimeError("Window targets are not aligned with the primary window.")
        split_counts[window] = {
            "train": int(train.y.size),
            "val": int(val.y.size),
            "test": int(test.y.size),
        }
        print(
            f"  {train.y.size:,} train / {val.y.size:,} val / {test.y.size:,} test examples",
            flush=True,
        )
        rows, window_history = train_window_models(
            data, window, train, val, test, args, primary=False
        )
        sequence_rows.extend(rows)
        history_rows.extend(window_history)

    order = {label: index for index, label in enumerate(MODEL_LABELS.values())}
    sequence_rows.sort(key=lambda row: (row["window"], order[row["model"]]))
    history_rows.sort(
        key=lambda row: (row["window"], order[row["model"]], row["epoch"])
    )

    baseline_row = {
        "model": BASELINE_LABEL,
        "window": args.primary_window,
        "parameters": None,
        "training_time_s": None,
        "epochs": None,
        "best_epoch": None,
        "val_loss": None,
        "test_loss": round(baseline_metrics["test_loss"], 4),
        "top1_accuracy_pct": round(baseline_metrics["top1_accuracy_pct"], 3),
        "top5_accuracy_pct": round(baseline_metrics["top5_accuracy_pct"], 3),
    }
    primary_rows = [baseline_row] + primary_model_rows
    window_rows: list[dict] = []
    for window in args.windows:
        window_rows.append({**baseline_row, "window": window})
        window_rows.extend(row for row in sequence_rows if row["window"] == window)

    write_csv(args.results_dir / "model_comparison.csv", primary_rows, METRIC_FIELDS)
    write_csv(args.results_dir / "sequence_length.csv", sequence_rows, METRIC_FIELDS)
    write_csv(args.results_dir / "window_comparison.csv", window_rows, METRIC_FIELDS)
    write_csv(
        args.results_dir / "training_history.csv",
        history_rows,
        ["model", "window", "epoch", "loss", "val_loss"],
    )

    timestamps = data.timestamps
    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "games": data.num_games,
            "classes": data.num_classes,
            "vocab_moves": len(data.vocab),
            "config": data.config,
            "timestamp_range_utc": [
                datetime.fromtimestamp(int(timestamps.min()), timezone.utc).isoformat(),
                datetime.fromtimestamp(int(timestamps.max()), timezone.utc).isoformat(),
            ],
        },
        "training": {
            "architectures": [MODEL_LABELS[name] for name in MODEL_ORDER],
            "windows": args.windows,
            "primary_window": args.primary_window,
            "max_epochs": args.epochs,
            "batch_size": args.batch_size,
            "units": args.units,
            "embedding_dim": args.embedding_dim,
            "dropout": args.dropout,
            "patience": args.patience,
            "seed": args.seed,
            "optimizer": "Adam(learning_rate=0.001)",
            "loss": "sparse_categorical_crossentropy",
            "history_policy": "full-history windows only (min_history=window)",
            "sequence_length_design": (
                "all windows use full histories and the same target positions "
                "(ply >= primary_window); only the input window length changes"
            ),
            "examples": {
                str(window): counts for window, counts in sorted(split_counts.items())
            },
        },
        "baseline": {
            "name": BASELINE_LABEL,
            "description": (
                "add-alpha smoothed bigram counts conditioned on the previous move; "
                "alpha selected on validation cross-entropy"
            ),
            "alpha": baseline_alpha,
            "alpha_selection": {
                "split": "val",
                "metric": "cross-entropy",
                "grid": list(BIGRAM_ALPHA_GRID),
                "validation_loss": round(baseline_val_loss, 4),
            },
            "evaluated_at_window": args.primary_window,
        },
        "evaluation": {
            "split": "test",
            "loss": "cross-entropy",
            "top_k": "over real move classes (ids >= 2)",
        },
    }
    with (args.results_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    generate_all_plots(
        primary_rows=primary_rows,
        sequence_rows=sequence_rows,
        window_rows=window_rows,
        history_rows=history_rows,
        windows=args.windows,
        primary_window=args.primary_window,
        max_epochs=args.epochs,
        figures_dir=figures_dir,
    )
    print_primary_summary(primary_rows, args.primary_window)
    print(f"Results written to {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
