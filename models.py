"""Three recurrent architectures for predicting the next chess move.

All models share the same interface: they take a window of previous move ids
and return a probability for every class in the dataset vocabulary. Only the
recurrent layer differs, so the comparison is fair.
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

RECURRENT_LAYERS = {
    "rnn": layers.SimpleRNN,
    "lstm": layers.LSTM,
    "gru": layers.GRU,
}

DEFAULT_EMBEDDING_DIM = 64
DEFAULT_UNITS = 128
DEFAULT_DROPOUT = 0.2


def build_model(
    architecture: str,
    num_classes: int,
    window: int,
    *,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    units: int = DEFAULT_UNITS,
    dropout: float = DEFAULT_DROPOUT,
) -> keras.Model:
    """Build an uncompiled RNN, LSTM or GRU model with a shared shape.

    ``architecture`` is one of ``"rnn"``, ``"lstm"`` or ``"gru"``.
    ``num_classes`` is ``MoveDataset.num_classes`` from ``chess_data.py``.
    ``window`` is the number of past moves in one input row.
    ``dropout`` is applied after the recurrent layer in every architecture
    and is disabled at inference time.
    """
    if architecture not in RECURRENT_LAYERS:
        raise ValueError(f"Unknown architecture {architecture!r}; use rnn, lstm or gru.")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout must be in [0, 1).")

    recurrent_layer = RECURRENT_LAYERS[architecture]
    model = keras.Sequential(
        [
            # Each input row is a sequence of `window` move ids.
            keras.Input(shape=(window,), dtype="int32", name="moves"),
            # Integer id -> learned vector of size `embedding_dim`.
            layers.Embedding(
                input_dim=num_classes,
                output_dim=embedding_dim,
                name="move_embedding",
            ),
            # The only layer that changes between the three models. It outputs
            # the last hidden state, i.e. one vector per training example.
            recurrent_layer(units, return_sequences=False, name="recurrent_layer"),
            # Identical regularization for every architecture; disabled at
            # inference time.
            layers.Dropout(dropout, name="dropout"),
            # One score per class; softmax gives a probability distribution.
            layers.Dense(num_classes, activation="softmax", name="next_move"),
        ],
        name=f"{architecture}_next_move_model",
    )
    return model


# Small public wrappers so the three models have explicit, readable names.
def build_rnn(
    num_classes: int,
    window: int,
    *,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    units: int = DEFAULT_UNITS,
    dropout: float = DEFAULT_DROPOUT,
) -> keras.Model:
    return build_model(
        "rnn",
        num_classes,
        window,
        embedding_dim=embedding_dim,
        units=units,
        dropout=dropout,
    )


def build_lstm(
    num_classes: int,
    window: int,
    *,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    units: int = DEFAULT_UNITS,
    dropout: float = DEFAULT_DROPOUT,
) -> keras.Model:
    return build_model(
        "lstm",
        num_classes,
        window,
        embedding_dim=embedding_dim,
        units=units,
        dropout=dropout,
    )


def build_gru(
    num_classes: int,
    window: int,
    *,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    units: int = DEFAULT_UNITS,
    dropout: float = DEFAULT_DROPOUT,
) -> keras.Model:
    return build_model(
        "gru",
        num_classes,
        window,
        embedding_dim=embedding_dim,
        units=units,
        dropout=dropout,
    )
