# chesskv

Course project for **Recurrent networks for sequential data**. Predicts the next chess move and compares a bigram baseline with RNN, LSTM, and GRU across input windows of 2, 4, 8, and 16 moves.

## Run

```bash
python -m pip install -r requirements.txt
./fetch_data.sh
python chess_data.py
python run_experiments.py
```

`train_models.py` is the model-only entry point for window 16.

## Setup

- `chess_data.py` uses the first four monthly archives in `data/`, keeps 20,000 games, stores the first 40 plies, and makes an 80/10/10 chronological split by whole game. Use `--months 0` for all archives or `--max-games` to change the sample.
- Models are `Embedding(64) -> SimpleRNN / LSTM / GRU(128) -> Dense(softmax)`. Training uses up to 30 epochs, early stopping with patience 5, and batch size 128.
- The baseline is an add-alpha bigram whose smoothing is selected on validation.
- Inputs contain only past moves; vocabulary and statistics come from training only; the test split is evaluated after training.

Results, metadata, and plots are written to `results/`. Training prints one line for each completed epoch.

Full dataset, model, training, and result details for the saved run: [TRAINING_DETAILS.md](TRAINING_DETAILS.md).
