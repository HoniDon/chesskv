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

from chess_data import Windows, load_dataset, make_windows
from models import build_gru, build_lstm, build_rnn

BUILDERS = {
    "rnn": build_rnn,
    "lstm": build_lstm,
    "gru": build_gru,
}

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
    patience: int,
    seed: int,
    model_path: Path,
    verbose: int = 2,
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
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
    )

    start = perf_counter()
    history = model.fit(
        train.X,
        train.y,
        validation_data=(val.X, val.y),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=verbose,
        callbacks=[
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
    parser.add_argument("--epochs", type=int, default=10, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--units", type=int, default=64, help="Hidden size of the recurrent layer.")
    parser.add_argument("--embedding-dim", type=int, default=32, help="Size of a move embedding.")
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Epochs without validation improvement before early stopping.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    data = load_dataset(args.data)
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
        print(f"\nTraining {architecture.upper()} ...")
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
