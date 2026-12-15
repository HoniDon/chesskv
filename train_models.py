#!/usr/bin/env python3
"""Train the RNN, LSTM and GRU models and save the best weights.

The final test split is not touched here. This script only fits the models on
the training games and uses validation games for early stopping. Evaluation
and comparisons are a separate step.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from tensorflow import keras

from chess_data import DEFAULT_MAX_GAMES, Windows, load_dataset, make_windows
from models import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_DROPOUT,
    DEFAULT_UNITS,
    build_gru,
    build_lstm,
    build_rnn,
)

DEFAULT_EPOCHS = 40
DEFAULT_BATCH_SIZE = 128
DEFAULT_PATIENCE = 5

BUILDERS = {
    "rnn": build_rnn,
    "lstm": build_lstm,
    "gru": build_gru,
}


class EpochProgress(keras.callbacks.Callback):
    """Print the result of each completed epoch and a final summary."""

    def __init__(self, architecture: str, window: int) -> None:
        super().__init__()
        self.architecture = architecture.upper()
        self.window = window
        self.total_epochs = 0
        self.epochs_completed = 0
        self.epoch_started_at = 0.0
        self.best_val_loss = float("inf")
        self.best_epoch = 0

    @property
    def prefix(self) -> str:
        return f"[{self.architecture} w{self.window}]"

    def on_train_begin(self, logs=None) -> None:
        self.total_epochs = int(self.params.get("epochs", 0))

    def on_epoch_begin(self, epoch: int, logs=None) -> None:
        self.epoch_started_at = perf_counter()

    def on_epoch_end(self, epoch: int, logs=None) -> None:
        logs = logs or {}
        self.epochs_completed = epoch + 1
        epoch_seconds = perf_counter() - self.epoch_started_at
        loss = logs.get("loss")
        val_loss = logs.get("val_loss")

        if val_loss is not None and float(val_loss) < self.best_val_loss:
            self.best_val_loss = float(val_loss)
            self.best_epoch = epoch + 1

        parts = [f"epoch {epoch + 1}/{self.total_epochs}", f"{epoch_seconds:.1f}s"]
        if loss is not None:
            parts.append(f"loss {float(loss):.4f}")
        if val_loss is not None:
            parts.append(f"val_loss {float(val_loss):.4f}")
        print(f"{self.prefix} " + " | ".join(parts), flush=True)

    def on_train_end(self, logs=None) -> None:
        reason = (
            "early stopping"
            if self.epochs_completed < self.total_epochs
            else "maximum epochs reached"
        )
        print(
            f"{self.prefix} finished {self.epochs_completed}/{self.total_epochs} "
            f"epochs ({reason}); best val_loss {self.best_val_loss:.4f} "
            f"at epoch {self.best_epoch}",
            flush=True,
        )


def train_one(
    architecture: str,
    train: Windows,
    val: Windows,
    *,
    num_classes: int,
    window: int,
    epochs: int,
    batch_size: int,
    units: int,
    embedding_dim: int,
    dropout: float,
    patience: int,
    seed: int,
    model_path: Path,
) -> tuple[keras.Model, keras.callbacks.History, float]:
    """Build, compile and fit one architecture; return model, history and seconds."""
    # Start from an empty graph so previous models do not stay in memory.
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

    builder = BUILDERS[architecture]
    model = builder(
        num_classes=num_classes,
        window=window,
        embedding_dim=embedding_dim,
        units=units,
        dropout=dropout,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
    )
    prefix = f"[{architecture.upper()} w{window}]"
    print(
        f"\n{prefix} {train.y.size:,} train / {val.y.size:,} val examples | "
        f"{model.count_params():,} params | max {epochs} epochs | batch {batch_size} "
        f"| dropout {dropout:g}",
        flush=True,
    )

    start = perf_counter()
    history = model.fit(
        train.X,
        train.y,
        validation_data=(val.X, val.y),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=0,
        callbacks=[
            EpochProgress(architecture, window),
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=patience,
                restore_best_weights=True,
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_loss",
                save_best_only=True,
            ),
        ],
    )
    training_seconds = perf_counter() - start
    return model, history, training_seconds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the RNN, LSTM and GRU chess models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/chess_sequences.npz"),
        help="Dataset created by chess_data.py.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory for the saved .keras models.",
    )
    parser.add_argument("--window", type=int, default=16, help="Moves in one input window.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Maximum training epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--units",
        type=int,
        default=DEFAULT_UNITS,
        help="Hidden size of the recurrent layer.",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=DEFAULT_EMBEDDING_DIM,
        help="Size of a move embedding.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=DEFAULT_DROPOUT,
        help="Dropout after the recurrent layer.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help="Epochs without validation improvement before early stopping.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    data = load_dataset(args.data)
    print(
        f"Dataset: {data.num_games:,} games | {data.num_classes:,} classes | "
        f"{len(data.vocab):,} vocabulary moves."
    )
    if data.num_games < DEFAULT_MAX_GAMES:
        print(
            f"Warning: this dataset has {data.num_games:,} games, below the "
            f"default {DEFAULT_MAX_GAMES:,}. Rebuild it with chess_data.py for "
            "the larger run."
        )
    # min_history=window keeps only examples with a complete move history.
    train = make_windows(data, "train", window=args.window, min_history=args.window)
    val = make_windows(data, "val", window=args.window, min_history=args.window)
    if train.y.size == 0 or val.y.size == 0:
        raise SystemExit("Training or validation windows are empty; build a larger dataset.")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Train examples: {train.y.size:,}; validation examples: {val.y.size:,}; "
        f"classes: {data.num_classes:,}; window: {args.window}."
    )

    for architecture in BUILDERS:
        model_path = args.models_dir / f"{architecture}.keras"
        _, _, training_seconds = train_one(
            architecture,
            train,
            val,
            num_classes=data.num_classes,
            window=args.window,
            epochs=args.epochs,
            batch_size=args.batch_size,
            units=args.units,
            embedding_dim=args.embedding_dim,
            dropout=args.dropout,
            patience=args.patience,
            seed=args.seed,
            model_path=model_path,
        )
        print(
            f"Best {architecture.upper()} model saved to {model_path} "
            f"({training_seconds:.1f}s)."
        )


if __name__ == "__main__":
    main()
