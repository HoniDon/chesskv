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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from chess_data import MOVE_OFFSET, load_dataset, make_windows
from train_models import BUILDERS, train_one

MODEL_ORDER = ("rnn", "lstm", "gru")
MODEL_LABELS = {"rnn": "RNN", "lstm": "LSTM", "gru": "GRU"}
MODEL_COLORS = {"rnn": "#4C72B0", "lstm": "#DD8452", "gru": "#55A868"}
BASELINE_LABEL = "Bigram baseline"
BASELINE_COLOR = "#8A94A6"
TOP1_COLOR = "#2F5D8A"
TOP5_COLOR = "#A8C6E8"
TEXT_COLOR = "#374151"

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


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#D5DAE1",
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT_COLOR,
            "text.color": "#111827",
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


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


def fit_bigram_baseline(train, num_classes: int, alpha: float = 1.0):
    previous = train.X[:, -1].astype(np.int64)
    targets = train.y.astype(np.int64)
    counts = np.zeros((num_classes, num_classes), dtype=np.float32)
    np.add.at(counts, (previous, targets), 1.0)
    totals = counts.sum(axis=1)
    unigram = np.bincount(targets, minlength=num_classes).astype(np.float32)
    unigram /= unigram.sum()
    return counts, totals, unigram, alpha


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


def _decorate_axis(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", pad=10)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D5DAE1")
    ax.spines["bottom"].set_color("#D5DAE1")
    ax.grid(axis="y", color="#E7EBF0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)


def _annotate_bars(ax, bars, formatter) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            formatter(height),
            (bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT_COLOR,
        )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)


def plot_model_comparison(rows: list[dict], primary_window: int, path: Path) -> None:
    labels = [
        BASELINE_LABEL.replace(" ", "\n") if row["model"] == BASELINE_LABEL else row["model"]
        for row in rows
    ]
    positions = np.arange(len(rows))
    colors = [
        BASELINE_COLOR
        if row["model"] == BASELINE_LABEL
        else MODEL_COLORS[row["model"].lower()]
        for row in rows
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle(
        f"Model comparison — {primary_window}-move history window",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )

    ax = axes[0, 0]
    width = 0.36
    top1 = ax.bar(
        positions - width / 2,
        [row["top1_accuracy_pct"] for row in rows],
        width,
        color=TOP1_COLOR,
        label="Top-1",
    )
    top5 = ax.bar(
        positions + width / 2,
        [row["top5_accuracy_pct"] for row in rows],
        width,
        color=TOP5_COLOR,
        label="Top-5",
    )
    _annotate_bars(ax, top1, lambda value: f"{value:.1f}%")
    _annotate_bars(ax, top5, lambda value: f"{value:.1f}%")
    ax.set_xticks(positions, labels)
    _decorate_axis(ax, "Test accuracy", "Accuracy [%]")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    bars = ax.bar(
        positions,
        [row["test_loss"] for row in rows],
        0.62,
        color=colors,
    )
    _annotate_bars(ax, bars, lambda value: f"{value:.2f}")
    ax.set_xticks(positions, labels)
    _decorate_axis(ax, "Test cross-entropy loss", "Loss")

    ax = axes[1, 0]
    model_rows = [row for row in rows if row["parameters"] is not None]
    model_positions = np.arange(len(model_rows))
    bars = ax.bar(
        model_positions,
        [row["parameters"] for row in model_rows],
        0.62,
        color=[MODEL_COLORS[row["model"].lower()] for row in model_rows],
    )
    _annotate_bars(ax, bars, lambda value: f"{int(value):,}")
    ax.set_xticks(model_positions, [row["model"] for row in model_rows])
    _decorate_axis(ax, "Parameter count", "Parameters")

    ax = axes[1, 1]
    model_positions = np.arange(len(model_rows))
    bars = ax.bar(
        model_positions,
        [row["training_time_s"] for row in model_rows],
        0.62,
        color=[MODEL_COLORS[row["model"].lower()] for row in model_rows],
    )
    _annotate_bars(ax, bars, lambda value: f"{value:.1f}s")
    ax.set_xticks(model_positions, [row["model"] for row in model_rows])
    _decorate_axis(ax, "Training time", "Seconds")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_sequence_length(rows: list[dict], path: Path) -> None:
    windows = sorted({row["window"] for row in rows})
    x_positions = np.array(windows, dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, layout="constrained")
    fig.suptitle(
        "Effect of input sequence length",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )

    panels = [
        ("top1_accuracy_pct", "Test top-1 accuracy", "Accuracy [%]"),
        ("top5_accuracy_pct", "Test top-5 accuracy", "Accuracy [%]"),
        ("test_loss", "Test cross-entropy loss", "Loss"),
        ("training_time_s", "Training time", "Seconds"),
    ]
    for ax, (field, title, ylabel) in zip(axes.flat, panels):
        for architecture in MODEL_ORDER:
            selected = [row for row in rows if row["model"] == MODEL_LABELS[architecture]]
            selected.sort(key=lambda row: row["window"])
            ax.plot(
                [row["window"] for row in selected],
                [row[field] for row in selected],
                marker="o",
                markersize=5,
                linewidth=2.2,
                color=MODEL_COLORS[architecture],
                label=MODEL_LABELS[architecture],
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(windows, [str(window) for window in windows])
        ax.minorticks_off()
        _decorate_axis(ax, title, ylabel)

    axes[1, 0].set_xlabel("Input sequence length (moves)")
    axes[1, 1].set_xlabel("Input sequence length (moves)")
    axes[0, 0].legend(loc="upper left", ncol=3)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_training_curves(history_rows: list[dict], primary_window: int, path: Path) -> None:
    primary_history = [row for row in history_rows if row["window"] == primary_window]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, layout="constrained")
    fig.suptitle(
        f"Training progress — {primary_window}-move history window",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )

    for ax, field, title in [
        (axes[0], "loss", "Training loss"),
        (axes[1], "val_loss", "Validation loss"),
    ]:
        for architecture in MODEL_ORDER:
            selected = [
                row for row in primary_history if row["model"] == MODEL_LABELS[architecture]
            ]
            selected.sort(key=lambda row: row["epoch"])
            ax.plot(
                [row["epoch"] for row in selected],
                [row[field] for row in selected],
                marker="o",
                markersize=4,
                linewidth=2.0,
                color=MODEL_COLORS[architecture],
                label=MODEL_LABELS[architecture],
            )
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _decorate_axis(ax, title, "Loss")
    axes[0].legend(loc="upper right")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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

        print(f"  training {MODEL_LABELS[architecture]}...", flush=True)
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
            patience=args.patience,
            seed=args.seed,
            model_path=model_path,
            verbose=0,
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
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--units", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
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

    baseline_data = fit_bigram_baseline(train, data.num_classes)
    baseline_probs = predict_bigram(test.X, *baseline_data)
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

    write_csv(args.results_dir / "model_comparison.csv", primary_rows, METRIC_FIELDS)
    write_csv(args.results_dir / "sequence_length.csv", sequence_rows, METRIC_FIELDS)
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
            "description": "add-alpha smoothed bigram counts conditioned on the previous move",
            "alpha": baseline_data[-1],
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

    configure_style()
    plot_model_comparison(
        primary_rows,
        args.primary_window,
        figures_dir / "model_comparison.png",
    )
    plot_sequence_length(sequence_rows, figures_dir / "sequence_length.png")
    plot_training_curves(
        history_rows,
        args.primary_window,
        figures_dir / "training_curves.png",
    )
    print(f"Results written to {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
