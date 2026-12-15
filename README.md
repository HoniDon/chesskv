# chesskv

Course project for **Recurrent networks for sequential data**, using Keras / TensorFlow.

The project treats a chess game as a sequence of moves and predicts the next move a human player is likely to play. The model outputs a probability for each move in the training vocabulary, so it can answer questions such as "how likely is a human to play `e2e4` here?". We compare a simple frequency baseline with an RNN, LSTM and GRU, and study the effect of the input sequence length.

## Data

`fetch_data.sh` downloads monthly Lichess standard-rated PGN archives into `data/`. A game is kept only if:

- its PGN `Event` contains the case-sensitive `Rated` marker and the `Rapid` or `Blitz` marker,
- neither player is titled `BOT`,
- every move has a `[%clk ...]` clock annotation.

`chess_data.py` filters the archives, stores the first `--max-plies` moves of each game in UCI notation and writes `data/chess_sequences.npz`. Games are split chronologically by UTC start time into 80/10/10 train/validation/test sets, as whole games, and the move vocabulary is built from training games only. When several archives are passed, `--max-games` is spread across them so the sample covers the downloaded date range.

## Usage

```bash
python -m pip install -r requirements.txt
./fetch_data.sh                          # downloads into data/ (takes a long time)
python chess_data.py --max-games 20000   # filter data, write data/chess_sequences.npz
python train_models.py                   # train and save RNN, LSTM and GRU
```

Read windows for the models:

```python
from chess_data import load_dataset, make_windows

data = load_dataset("data/chess_sequences.npz")
X, y, side, lengths = make_windows(data, "train", window=16, min_history=16)
X_val, y_val, side_val, lengths_val = make_windows(data, "val", window=16, min_history=16)
```

`X` has shape `(examples, window)` with move ids. Shorter histories are left-padded with zeros unless `min_history` is set. `y` is the next move class. `side` is 0 for White and 1 for Black. `lengths` counts the real moves in each row. Token ids are 0 = padding, 1 = unseen move, and `2 + i` = `data.vocab[i]`; the softmax output size is `data.num_classes`.

## Models

`models.py` builds the three recurrent models with the same input, output and size settings:

`Embedding(32) -> SimpleRNN / LSTM / GRU(64) -> Dense(softmax)`

- **RNN** (`SimpleRNN`) is the basic recurrent cell.
- **LSTM** adds a cell state and three gates for longer memory.
- **GRU** has update/reset gates and fewer parameters than LSTM.

Only the recurrent layer changes, so differences in results can be attributed to the architecture. `train_models.py` trains all three on the training games, uses validation games for early stopping, and saves the best model of each architecture to `models/rnn.keras`, `models/lstm.keras` and `models/gru.keras`. The test split is not loaded during training; `run_experiments.py` evaluates it afterwards.

Training uses only positions with a complete history window (`min_history=window`), so each input has exactly `window` real moves and no padding.

## Experiment and results

Run the comparison (bigram baseline plus RNN, LSTM and GRU for window lengths 2, 4, 8 and 16):

```bash
python run_experiments.py
```

The baseline is an add-alpha smoothed bigram frequency model that uses the previous move only. All sequence-length runs are evaluated on the same target positions (at least 16 moves of history), so only the input window length changes.

The `results/` folder contains:

- `model_comparison.csv` - metrics for the primary 16-move window,
- `sequence_length.csv` - metrics for every architecture and window length,
- `training_history.csv` - training and validation loss per epoch,
- `metadata.json` - dataset and experiment settings,
- `figures/model_comparison.png` - accuracy, loss, parameter count and training time,
- `figures/sequence_length.png` - effect of the input window length,
- `figures/training_curves.png` - training and validation loss curves.

**Leakage checks:** splits are chronological and made at game level; inputs contain only moves before the target; vocabulary and other statistics are estimated on training games only. Validation and test games are always later than training games.

## Lab references

- `lab_09_pol_eurpln_lstm_completed.ipynb` - chronological splits, baseline models, windowing and early stopping.
- `lab_09_pol_eurpln_gru_completed.ipynb` - training and comparing several recurrent models.
- `lab_10_pol_context_embeddings_completed.ipynb` - learned embeddings and softmax probabilities over token classes.
