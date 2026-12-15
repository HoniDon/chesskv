"""Three recurrent architectures for predicting the next chess move.

All models share the same interface: they take a window of previous move ids
and return a probability for every class in the dataset vocabulary. Only the
recurrent layer differs, so the comparison is fair.
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

# ===== LEARNING NOTE (delete after reading) =====
# ---------------------------------------------------------------------------
# HOW THE SHARED MODEL WORKS (learning note - delete this block when done)
# ---------------------------------------------------------------------------
# One training example is a window of exactly `window` real move ids. For
# example, with window=7:
#
#     [2, 17, 5, 91, 8, 44, 12]   -> target class 33
#
# Real move ids start at 2 (the data file reserves 0 for padding and 1 for an
# unseen move, but the training script only keeps full windows, so model inputs
# contain no padding). The target is the move played *after* the last move in
# the window. "Chance that a human plays move X" is simply the softmax
# probability of X's class after the model has read the window.
#
# 1) Embedding
#    A move id is only an integer. An Embedding layer learns a dense vector
#    (here 32 numbers) for each id, just like word embeddings in lab 10. Moves
#    used in similar contexts (for example openings that transpose into each
#    other) get similar vectors. Training uses only windows with full history,
#    so there is no padding inside a model input and no masking is needed.
#
# 2) Recurrent layer
#    It reads the window from left to right and updates a hidden state after
#    every move. We keep only the final state, which should summarise the
#    sequence so far. SimpleRNN is the basic cell and forgets quickly. LSTM
#    adds a cell state and three gates (forget, input, output) that help keep
#    information over longer windows. GRU has update and reset gates, no
#    separate cell state, and fewer parameters. A longer window gives the
#    model more history, but also more steps to learn from and more chance of
#    overfitting; that is the parameter we will vary in the experiment.
#
# 3) Dense softmax
#    The final hidden state is mapped to one score per class. Softmax turns
#    the scores into probabilities that sum to 1. Classes 0 and 1 are padding
#    and "unseen move"; real vocabulary moves are classes 2 and above. The
#    model never receives the target move, so it must predict it from history.
# ---------------------------------------------------------------------------
# ===== END LEARNING NOTE =====

RECURRENT_LAYERS = {
    "rnn": layers.SimpleRNN,
    "lstm": layers.LSTM,
    "gru": layers.GRU,
}


def build_model(
    architecture: str,
    num_classes: int,
    window: int,
    *,
    embedding_dim: int = 32,
    units: int = 64,
) -> keras.Model:
    """Build an uncompiled RNN, LSTM or GRU model with a shared shape.

    ``architecture`` is one of ``"rnn"``, ``"lstm"`` or ``"gru"``.
    ``num_classes`` is ``MoveDataset.num_classes`` from ``chess_data.py``.
    ``window`` is the number of past moves in one input row.
    """
    if architecture not in RECURRENT_LAYERS:
        raise ValueError(f"Unknown architecture {architecture!r}; use rnn, lstm or gru.")

    recurrent_layer = RECURRENT_LAYERS[architecture]
    model = keras.Sequential(
        [
            # Each input row is a sequence of `window` move ids.
            keras.Input(shape=(window,), dtype="int32", name="moves"),
            # Integer id -> learned 32-dimensional vector.
            layers.Embedding(
                input_dim=num_classes,
                output_dim=embedding_dim,
                name="move_embedding",
            ),
            # The only layer that changes between the three models. It outputs
            # the last hidden state, i.e. one vector per training example.
            recurrent_layer(units, return_sequences=False, name="recurrent_layer"),
            # One score per class; softmax gives a probability distribution.
            layers.Dense(num_classes, activation="softmax", name="next_move"),
        ],
        name=f"{architecture}_next_move_model",
    )
    return model


# Small public wrappers so the three models have explicit, readable names.
def build_rnn(
    num_classes: int, window: int, *, embedding_dim: int = 32, units: int = 64
) -> keras.Model:
    return build_model(
        "rnn", num_classes, window, embedding_dim=embedding_dim, units=units
    )


def build_lstm(
    num_classes: int, window: int, *, embedding_dim: int = 32, units: int = 64
) -> keras.Model:
    return build_model(
        "lstm", num_classes, window, embedding_dim=embedding_dim, units=units
    )


def build_gru(
    num_classes: int, window: int, *, embedding_dim: int = 32, units: int = 64
) -> keras.Model:
    return build_model(
        "gru", num_classes, window, embedding_dim=embedding_dim, units=units
    )
