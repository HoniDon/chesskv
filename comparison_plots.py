"""All plots for the chess next-move experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

MODEL_ORDER = ("RNN", "LSTM", "GRU")
MODEL_COLORS = {"RNN": "#4C72B0", "LSTM": "#DD8452", "GRU": "#55A868"}
BASELINE_LABEL = "Bigram baseline"
BASELINE_COLOR = "#8A94A6"
TOP1_COLOR = "#2F5D8A"
TOP5_COLOR = "#A8C6E8"
GRID_COLOR = "#E7EBF0"
SPINE_COLOR = "#D5DAE1"
TEXT_COLOR = "#111827"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def _rows_by_key(rows: list[dict]) -> dict[tuple[str, int], dict]:
    return {(row["model"], row["window"]): row for row in rows}


def _style_axis(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", pad=10)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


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
            fontsize=8,
        )


def _add_headroom(ax, factor: float = 1.22) -> None:
    ax.set_ylim(0, ax.get_ylim()[1] * factor)


def plot_model_comparison(rows: list[dict], primary_window: int, path: Path) -> None:
    """Compare the baseline and recurrent models at the primary window."""
    labels = [
        BASELINE_LABEL.replace(" ", "\n") if row["model"] == BASELINE_LABEL else row["model"]
        for row in rows
    ]
    positions = np.arange(len(rows))
    colors = [
        BASELINE_COLOR
        if row["model"] == BASELINE_LABEL
        else MODEL_COLORS[row["model"]]
        for row in rows
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle(
        f"Model comparison - {primary_window}-move history window",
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
    _add_headroom(ax)
    ax.set_xticks(positions, labels)
    _style_axis(ax, "Test accuracy", "Accuracy [%]")
    ax.legend(loc="upper left")

    ax = axes[0, 1]
    bars = ax.bar(positions, [row["test_loss"] for row in rows], 0.62, color=colors)
    _annotate_bars(ax, bars, lambda value: f"{value:.2f}")
    _add_headroom(ax)
    ax.set_xticks(positions, labels)
    _style_axis(ax, "Test cross-entropy loss", "Loss")

    ax = axes[1, 0]
    model_rows = [row for row in rows if row["parameters"] is not None]
    model_positions = np.arange(len(model_rows))
    bars = ax.bar(
        model_positions,
        [row["parameters"] for row in model_rows],
        0.62,
        color=[MODEL_COLORS[row["model"]] for row in model_rows],
    )
    _annotate_bars(ax, bars, lambda value: f"{int(value):,}")
    _add_headroom(ax)
    ax.set_xticks(model_positions, [row["model"] for row in model_rows])
    _style_axis(ax, "Parameter count", "Parameters")

    ax = axes[1, 1]
    bars = ax.bar(
        model_positions,
        [row["training_time_s"] for row in model_rows],
        0.62,
        color=[MODEL_COLORS[row["model"]] for row in model_rows],
    )
    _annotate_bars(ax, bars, lambda value: f"{value:.1f}s")
    _add_headroom(ax)
    ax.set_xticks(model_positions, [row["model"] for row in model_rows])
    _style_axis(ax, "Training time", "Seconds")
    _save(fig, path)


def plot_sequence_length(rows: list[dict], path: Path) -> None:
    """Compare every metric across input window lengths."""
    windows = sorted({row["window"] for row in rows})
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
        for model in MODEL_ORDER:
            selected = sorted(
                (row for row in rows if row["model"] == model),
                key=lambda row: row["window"],
            )
            ax.plot(
                [row["window"] for row in selected],
                [row[field] for row in selected],
                marker="o",
                markersize=5,
                linewidth=2.2,
                color=MODEL_COLORS[model],
                label=model,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(windows, [str(window) for window in windows])
        ax.minorticks_off()
        _style_axis(ax, title, ylabel)

    axes[1, 0].set_xlabel("Input sequence length (moves)")
    axes[1, 1].set_xlabel("Input sequence length (moves)")
    axes[0, 0].legend(loc="upper left", ncol=3)
    _save(fig, path)


def plot_window_comparison(rows: list[dict], windows: list[int], path: Path) -> None:
    """Compare all models and the baseline within each input window."""
    model_order = [BASELINE_LABEL, "RNN", "LSTM", "GRU"]
    model_labels = ["Bigram", "RNN", "LSTM", "GRU"]
    positions = np.arange(len(model_order))
    colors = [BASELINE_COLOR, MODEL_COLORS["RNN"], MODEL_COLORS["LSTM"], MODEL_COLORS["GRU"]]
    panels = [
        (
            "top1_accuracy_pct",
            "Test top-1 accuracy",
            "Accuracy [%]",
            lambda value: f"{value:.1f}%",
        ),
        (
            "top5_accuracy_pct",
            "Test top-5 accuracy",
            "Accuracy [%]",
            lambda value: f"{value:.1f}%",
        ),
        ("test_loss", "Test cross-entropy loss", "Loss", lambda value: f"{value:.2f}"),
        ("training_time_s", "Training time", "Seconds", lambda value: f"{value:.0f}s"),
    ]

    fig, axes = plt.subplots(
        len(windows),
        len(panels),
        figsize=(16, 10.5),
        sharey="col",
        layout="constrained",
    )
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
    fig.suptitle(
        "Per-window comparison - same target positions",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )

    column_maximums = [0.0 for _ in panels]
    for row_index, window in enumerate(windows):
        selected_rows = {row["model"]: row for row in rows if row["window"] == window}
        for column_index, (field, title, ylabel, formatter) in enumerate(panels):
            ax = axes[row_index, column_index]
            values = []
            for model in model_order:
                value = selected_rows[model][field]
                values.append(np.nan if value in (None, "") else value)
            bars = ax.bar(positions, values, 0.64, color=colors)
            for bar, value in zip(bars, values):
                if np.isnan(value):
                    ax.annotate(
                        "n/a",
                        (bar.get_x() + bar.get_width() / 2, 0),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        color=TEXT_COLOR,
                    )
                else:
                    ax.annotate(
                        formatter(value),
                        (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        color=TEXT_COLOR,
                    )
                    column_maximums[column_index] = max(
                        column_maximums[column_index], float(value)
                    )
            ax.set_xticks(positions, model_labels if row_index == len(windows) - 1 else [])
            if row_index == 0:
                ax.set_title(title, loc="left", pad=10)
            if column_index == 0:
                ax.set_ylabel(f"window = {window}\n{ylabel}")
            else:
                ax.set_ylabel("")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(SPINE_COLOR)
            ax.spines["bottom"].set_color(SPINE_COLOR)
            ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=0)
            ax.tick_params(axis="x", labelsize=8)

    for column_index in range(len(panels)):
        axes[-1, column_index].set_ylim(0, column_maximums[column_index] * 1.22)

    fig.text(
        0.02,
        0.012,
        "The bigram baseline only uses the previous move, so its predictions are "
        "identical across windows. Training time excludes data loading and evaluation.",
        ha="left",
        va="bottom",
        fontsize=9,
        color=TEXT_COLOR,
    )
    _save(fig, path)


def plot_training_curves(history_rows: list[dict], window: int, path: Path) -> None:
    """Plot training and validation loss for one input window."""
    history = [row for row in history_rows if row["window"] == window]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, layout="constrained")
    fig.suptitle(
        f"Training progress - {window}-move history window",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )

    for ax, field, title in (
        (axes[0], "loss", "Training loss"),
        (axes[1], "val_loss", "Validation loss"),
    ):
        for model in MODEL_ORDER:
            selected = sorted(
                (row for row in history if row["model"] == model),
                key=lambda row: row["epoch"],
            )
            ax.plot(
                [row["epoch"] for row in selected],
                [row[field] for row in selected],
                marker="o",
                markersize=4,
                linewidth=2.0,
                color=MODEL_COLORS[model],
                label=model,
            )
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style_axis(ax, title, "Loss")
    axes[0].legend(loc="upper right")
    _save(fig, path)


def plot_metric_heatmaps(rows: list[dict], windows: list[int], path: Path) -> None:
    """Test and validation metrics as model-by-window heatmaps."""
    lookup = _rows_by_key(rows)
    panels = [
        ("top1_accuracy_pct", "Test top-1 accuracy", "Accuracy [%]", "{:.1f}"),
        ("top5_accuracy_pct", "Test top-5 accuracy", "Accuracy [%]", "{:.1f}"),
        ("test_loss", "Test cross-entropy loss", "Loss", "{:.2f}"),
        ("val_loss", "Validation cross-entropy loss", "Loss", "{:.2f}"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle(
        "Metric heatmaps by input window",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    for ax, (field, title, colorbar_label, fmt) in zip(axes.flat, panels):
        values = np.array(
            [[lookup[(model, window)][field] for window in windows] for model in MODEL_ORDER],
            dtype=float,
        )
        cmap = "YlGnBu" if "accuracy" in field else "YlOrRd"
        image = ax.imshow(values, aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(windows)), [str(window) for window in windows])
        ax.set_yticks(range(len(MODEL_ORDER)), MODEL_ORDER)
        ax.set_title(title, loc="left", pad=10)
        for row_index in range(values.shape[0]):
            for column_index in range(values.shape[1]):
                value = values[row_index, column_index]
                color = "white" if image.norm(value) > 0.55 else TEXT_COLOR
                ax.text(
                    column_index,
                    row_index,
                    fmt.format(value),
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                    fontweight="bold",
                )
        ax.set_xlabel("Input window")
        colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label(colorbar_label)
    _save(fig, path)


def plot_generalization(rows: list[dict], windows: list[int], path: Path) -> None:
    """Compare validation and test loss and their gap."""
    lookup = _rows_by_key(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(
        "Generalization: validation vs test",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )

    ax = axes[0]
    positions = np.arange(len(windows))
    width = 0.24
    for index, model in enumerate(MODEL_ORDER):
        gaps = [
            lookup[(model, window)]["test_loss"] - lookup[(model, window)]["val_loss"]
            for window in windows
        ]
        ax.bar(
            positions + (index - 1) * width,
            gaps,
            width,
            color=MODEL_COLORS[model],
            label=model,
        )
    ax.axhline(0, color=SPINE_COLOR, linewidth=1)
    ax.set_xticks(positions, [str(window) for window in windows])
    _style_axis(ax, "Test loss - validation loss", "Loss difference")
    ax.set_xlabel("Input window")
    ax.legend(loc="best")

    ax = axes[1]
    all_values = []
    for model in MODEL_ORDER:
        val_losses = [lookup[(model, window)]["val_loss"] for window in windows]
        test_losses = [lookup[(model, window)]["test_loss"] for window in windows]
        all_values.extend(val_losses + test_losses)
        ax.scatter(val_losses, test_losses, color=MODEL_COLORS[model], label=model, s=50)
        for window, val_loss, test_loss in zip(windows, val_losses, test_losses):
            ax.annotate(
                str(window),
                (val_loss, test_loss),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                color=MODEL_COLORS[model],
            )
    low, high = min(all_values), max(all_values)
    ax.plot([low, high], [low, high], linestyle="--", color=SPINE_COLOR, linewidth=1)
    ax.set_xlabel("Validation loss")
    _style_axis(ax, "Validation vs test loss", "Test loss")
    ax.legend(loc="best")
    _save(fig, path)


def plot_training_length(
    rows: list[dict], windows: list[int], max_epochs: int, path: Path
) -> None:
    """Show how many epochs each run completed and when its best epoch was."""
    lookup = _rows_by_key(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(
        "Training length and convergence",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    positions = np.arange(len(windows))
    width = 0.24

    for ax, field, title in (
        (axes[0], "best_epoch", "Best epoch"),
        (axes[1], "epochs", "Epochs run"),
    ):
        for index, model in enumerate(MODEL_ORDER):
            values = [lookup[(model, window)][field] for window in windows]
            ax.bar(
                positions + (index - 1) * width,
                values,
                width,
                color=MODEL_COLORS[model],
                label=model,
            )
        if field == "epochs":
            ax.axhline(max_epochs, color=SPINE_COLOR, linestyle="--", linewidth=1.2)
            ax.annotate(
                "configured max",
                (positions[-1] + 0.3, max_epochs),
                xytext=(0, 4),
                textcoords="offset points",
                ha="right",
                fontsize=8,
                color=TEXT_COLOR,
            )
        ax.set_xticks(positions, [str(window) for window in windows])
        _style_axis(ax, title, "Epoch")
        ax.set_xlabel("Input window")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    _save(fig, path)


def plot_cost_vs_performance(rows: list[dict], path: Path) -> None:
    """Scatter test metrics against training time."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(
        "Cost vs performance",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    panels = [
        ("top1_accuracy_pct", "Training time vs test accuracy", "Test top-1 accuracy [%]"),
        ("test_loss", "Training time vs test loss", "Test loss"),
    ]
    for ax, (field, title, ylabel) in zip(axes, panels):
        for model in MODEL_ORDER:
            selected = sorted(
                (row for row in rows if row["model"] == model),
                key=lambda row: row["window"],
            )
            times = [row["training_time_s"] for row in selected]
            values = [row[field] for row in selected]
            ax.scatter(times, values, color=MODEL_COLORS[model], label=model, s=50)
            for row, time_value, value in zip(selected, times, values):
                ax.annotate(
                    str(row["window"]),
                    (time_value, value),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color=MODEL_COLORS[model],
                )
        ax.set_xlabel("Training time [s]")
        _style_axis(ax, title, ylabel)
    axes[0].legend(loc="best")
    _save(fig, path)


def plot_window_gains(rows: list[dict], windows: list[int], path: Path) -> None:
    """Show the improvement from each window over the shortest window."""
    if len(windows) < 2:
        return
    lookup = _rows_by_key(rows)
    base_window = min(windows)
    comparisons = [window for window in windows if window != base_window]
    positions = np.arange(len(comparisons))
    width = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(
        f"Gain relative to window {base_window}",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    for index, model in enumerate(MODEL_ORDER):
        base_row = lookup[(model, base_window)]
        top1_gains = [
            lookup[(model, window)]["top1_accuracy_pct"] - base_row["top1_accuracy_pct"]
            for window in comparisons
        ]
        loss_reductions = [
            base_row["test_loss"] - lookup[(model, window)]["test_loss"]
            for window in comparisons
        ]
        for ax, values in zip(axes, (top1_gains, loss_reductions)):
            bars = ax.bar(
                positions + (index - 1) * width,
                values,
                width,
                color=MODEL_COLORS[model],
                label=model,
            )
            _annotate_bars(ax, bars, lambda value: f"{value:.2f}")
    for ax, title, ylabel in zip(
        axes,
        ("Top-1 gain [percentage points]", "Test loss reduction"),
        ("Gain [pp]", "Loss reduction"),
    ):
        ax.axhline(0, color=SPINE_COLOR, linewidth=1)
        ax.set_xticks(positions, [str(window) for window in comparisons])
        _style_axis(ax, title, ylabel)
        ax.set_xlabel("Input window")
        _, top = ax.get_ylim()
        ax.set_ylim(0, top * 1.15)
    axes[0].legend(loc="best")
    _save(fig, path)


def plot_baseline_gains(primary_rows: list[dict], window: int, path: Path) -> None:
    """Show model gains over the bigram baseline at the primary window."""
    by_model = {row["model"]: row for row in primary_rows}
    baseline = by_model[BASELINE_LABEL]
    models = [model for model in MODEL_ORDER if model in by_model]
    positions = np.arange(len(models))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(
        f"Improvement over bigram baseline - window {window}",
        x=0.02,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    ax = axes[0]
    top1_gains = [
        by_model[model]["top1_accuracy_pct"] - baseline["top1_accuracy_pct"] for model in models
    ]
    top5_gains = [
        by_model[model]["top5_accuracy_pct"] - baseline["top5_accuracy_pct"] for model in models
    ]
    top1_bars = ax.bar(
        positions - width / 2, top1_gains, width, color=TOP1_COLOR, label="Top-1"
    )
    top5_bars = ax.bar(
        positions + width / 2, top5_gains, width, color=TOP5_COLOR, label="Top-5"
    )
    _annotate_bars(ax, top1_bars, lambda value: f"{value:.2f}")
    _annotate_bars(ax, top5_bars, lambda value: f"{value:.2f}")
    ax.axhline(0, color=SPINE_COLOR, linewidth=1)
    ax.set_xticks(positions, models)
    _style_axis(ax, "Accuracy gain", "Gain [percentage points]")
    ax.set_ylim(0, max(top1_gains + top5_gains) * 1.12)
    ax.legend(loc="best")

    ax = axes[1]
    loss_reductions = [
        baseline["test_loss"] - by_model[model]["test_loss"] for model in models
    ]
    bars = ax.bar(
        positions,
        loss_reductions,
        width,
        color=[MODEL_COLORS[model] for model in models],
    )
    for bar, value in zip(bars, loss_reductions):
        ax.annotate(
            f"{value:.2f}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.axhline(0, color=SPINE_COLOR, linewidth=1)
    ax.set_xticks(positions, models)
    _style_axis(ax, "Cross-entropy reduction", "Loss reduction")
    ax.set_ylim(0, max(loss_reductions) * 1.12)
    _save(fig, path)


def generate_all_plots(
    *,
    primary_rows: list[dict],
    sequence_rows: list[dict],
    window_rows: list[dict],
    history_rows: list[dict],
    windows: list[int],
    primary_window: int,
    max_epochs: int,
    figures_dir: Path,
) -> None:
    """Create every comparison figure for one experiment run."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    plot_model_comparison(primary_rows, primary_window, figures_dir / "model_comparison.png")
    plot_sequence_length(sequence_rows, figures_dir / "sequence_length.png")
    plot_window_comparison(window_rows, windows, figures_dir / "window_comparison.png")
    for window in windows:
        plot_training_curves(
            history_rows,
            window,
            figures_dir / f"training_curves_w{window}.png",
        )

    plot_metric_heatmaps(sequence_rows, windows, figures_dir / "metric_heatmaps.png")
    plot_generalization(sequence_rows, windows, figures_dir / "generalization.png")
    plot_training_length(
        sequence_rows,
        windows,
        max_epochs,
        figures_dir / "training_length.png",
    )
    plot_cost_vs_performance(sequence_rows, figures_dir / "cost_vs_performance.png")
    plot_window_gains(sequence_rows, windows, figures_dir / "window_gains.png")
    plot_baseline_gains(primary_rows, primary_window, figures_dir / "baseline_gains.png")
