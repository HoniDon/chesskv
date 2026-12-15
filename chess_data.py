#!/usr/bin/env python3
"""Turn Lichess PGN archives into move-sequence datasets for next-move models.

Each kept game contributes its first ``max_plies`` moves in UCI notation.
The moves are stored as integer tokens: 0 is padding, 1 is an unseen move and
moves seen in training start at 2.  Games are split chronologically by UTC
start time, whole games at a time, so train comes before validation and test.

Typical use::

    python chess_data.py
    python - <<'EOF'
    from chess_data import load_dataset, make_windows
    ds = load_dataset("data/chess_sequences.npz")
    X, y, side, lengths = make_windows(ds, "train", window=16)
    EOF
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import chess.pgn
import numpy as np
import pyzstd

PAD_ID = 0
UNK_ID = 1
MOVE_OFFSET = 2
SPLIT_NAMES = ("train", "val", "test")
SPLIT_CODES = {"train": 0, "val": 1, "validation": 1, "test": 2}
TIME_CONTROLS = ("Rapid", "Blitz")
DEFAULT_MAX_GAMES = 100_000
DEFAULT_MONTHS = 4


class Windows(NamedTuple):
    """Model inputs and targets produced by :func:`make_windows`.

    ``X`` has shape ``(examples, window)`` and holds move ids, left-padded with
    zeros.  ``y`` is the next move id (classes 2 and above).  ``side`` is the
    side to move before the target move: 0 for White, 1 for Black.  ``lengths``
    is the number of real (non-padding) moves in each input row.
    """

    X: np.ndarray
    y: np.ndarray
    side: np.ndarray
    lengths: np.ndarray


@dataclass
class MoveDataset:
    """Tokenised game prefixes plus metadata saved in an ``.npz`` file."""

    moves: np.ndarray
    offsets: np.ndarray
    timestamps: np.ndarray
    splits: np.ndarray
    vocab: list[str]
    config: dict

    @property
    def num_games(self) -> int:
        return len(self.timestamps)

    @property
    def num_classes(self) -> int:
        """Size of the softmax output: PAD, UNK and every vocabulary move."""
        return len(self.vocab) + MOVE_OFFSET

    def game_moves(self, game_index: int) -> np.ndarray:
        """Encoded move prefix of one game."""
        return self.moves[self.offsets[game_index]:self.offsets[game_index + 1]]


def open_pgn(path: Path):
    """Open a plain or zstd-compressed PGN file as UTF-8 text."""
    if str(path).endswith(".zst"):
        return pyzstd.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _timestamp(headers) -> int | None:
    """Game start as UTC seconds since the Unix epoch, if the PGN has one."""
    date = headers.get("UTCDate") or headers.get("Date")
    time = headers.get("UTCTime") or "00:00:00"
    if not date:
        return None
    try:
        moment = dt.datetime.strptime(f"{date} {time}", "%Y.%m.%d %H:%M:%S")
    except ValueError:
        return None
    return int(moment.replace(tzinfo=dt.timezone.utc).timestamp())


def _clocked_prefix(game: chess.pgn.Game, max_plies: int) -> list[str] | None:
    """First ``max_plies`` UCI moves, or None if any move lacks a clock."""
    moves: list[str] = []
    for node in game.mainline():
        if "%clk" not in node.comment:
            return None
        if len(moves) < max_plies:
            moves.append(node.move.uci())
    return moves if len(moves) >= 2 else None


def _split_code(split: str | int) -> int:
    if isinstance(split, str):
        try:
            return SPLIT_CODES[split.lower()]
        except KeyError:
            raise ValueError(f"Unknown split {split!r}; use train, val or test.") from None
    if split in (0, 1, 2):
        return int(split)
    raise ValueError(f"Unknown split {split!r}; use train, val or test.")


def save_dataset(dataset: MoveDataset, path: Path) -> None:
    """Save a dataset to an ``.npz`` file (plain arrays, no pickling)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        moves=dataset.moves,
        offsets=dataset.offsets,
        timestamps=dataset.timestamps,
        splits=dataset.splits,
        vocab=np.asarray(dataset.vocab, dtype=str),
        config_json=np.asarray(json.dumps(dataset.config, indent=2)),
    )


def load_dataset(path: Path) -> MoveDataset:
    """Load a dataset written by :func:`build_dataset` or :func:`save_dataset`."""
    with np.load(path, allow_pickle=False) as saved:
        return MoveDataset(
            moves=saved["moves"],
            offsets=saved["offsets"],
            timestamps=saved["timestamps"],
            splits=saved["splits"],
            vocab=saved["vocab"].tolist(),
            config=json.loads(str(saved["config_json"].item())),
        )


def build_dataset(
    files: list[Path],
    out_path: Path,
    *,
    max_games: int | None = None,
    max_scan: int | None = None,
    max_plies: int = 40,
    vocab_size: int = 4096,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    time_controls: tuple[str, ...] = TIME_CONTROLS,
    verbose: bool = True,
) -> MoveDataset:
    """Filter PGN files, split games chronologically and save the dataset.

    A game is kept when its ``Event`` contains the case-sensitive string
    ``Rated`` and one of ``time_controls``.  Games with a player titled
    ``BOT`` or with a missing ``%clk`` annotation on any move are skipped.
    With several input files, ``max_games`` is distributed across them so the
    sample covers the whole date range instead of only the first archive.
    """
    files = [Path(f) for f in files]
    if not files:
        raise ValueError("No PGN files given.")
    if max_plies < 2:
        raise ValueError("max_plies must be at least 2.")
    if vocab_size < 1:
        raise ValueError("vocab_size must be positive.")
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("val_fraction and test_fraction must be between 0 and 1.")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be less than 1.")
    if max_games is not None and max_games < 3:
        raise ValueError("max_games must be at least 3 to make three splits.")

    move_to_id: dict[str, int] = {}
    move_strings: list[str] = []
    flat_moves = array("I")
    starts = array("Q", [0])
    stamps = array("q")
    scanned = 0
    stopped = False

    for file_index, path in enumerate(files):
        if stopped:
            break
        files_left = len(files) - file_index
        per_file_cap = None
        if max_games is not None:
            remaining = max_games - len(stamps)
            per_file_cap = max(1, (remaining + files_left - 1) // files_left)
        kept_in_file = 0
        with open_pgn(path) as stream:
            while True:
                if max_scan is not None and scanned >= max_scan:
                    stopped = True
                    break
                if per_file_cap is not None and kept_in_file >= per_file_cap:
                    break
                game = chess.pgn.read_game(stream)
                if game is None:
                    break
                scanned += 1
                headers = game.headers

                event = headers.get("Event", "")
                if "Rated" not in event or not any(tc in event for tc in time_controls):
                    continue
                white_title = (headers.get("WhiteTitle") or "").strip().upper()
                black_title = (headers.get("BlackTitle") or "").strip().upper()
                if white_title == "BOT" or black_title == "BOT":
                    continue
                timestamp = _timestamp(headers)
                if timestamp is None:
                    continue
                moves = _clocked_prefix(game, max_plies)
                if moves is None:
                    continue

                for uci in moves:
                    move_id = move_to_id.get(uci)
                    if move_id is None:
                        move_id = len(move_strings)
                        move_to_id[uci] = move_id
                        move_strings.append(uci)
                    flat_moves.append(move_id)
                starts.append(len(flat_moves))
                stamps.append(timestamp)
                kept_in_file += 1
                if verbose and len(stamps) % 10_000 == 0:
                    print(f"Kept {len(stamps):,} games after scanning {scanned:,}.", flush=True)
                if max_games is not None and len(stamps) >= max_games:
                    stopped = True
                    break

    if len(stamps) < 3:
        raise ValueError(
            f"Only {len(stamps)} games were kept; at least 3 are needed for "
            "train/validation/test. Increase --max-games or --max-scan."
        )

    moves = np.asarray(flat_moves, dtype=np.int32)
    offsets = np.asarray(starts, dtype=np.int64)
    timestamps = np.asarray(stamps, dtype=np.int64)
    lengths = np.diff(offsets)
    n = len(timestamps)

    # Chronological order, then contiguous time-based splits by whole games.
    order = np.argsort(timestamps, kind="stable")
    sorted_timestamps = timestamps[order]
    sorted_lengths = lengths[order]
    n_val = max(1, int(round(n * val_fraction)))
    n_test = max(1, int(round(n * test_fraction)))
    if n_val + n_test >= n:
        raise ValueError("Not enough games for the requested split fractions.")
    n_train = n - n_val - n_test
    splits = np.repeat(np.array([0, 1, 2], dtype=np.int8), [n_train, n_val, n_test])

    # Reorder the flattened moves so games are stored chronologically.
    sorted_offsets = np.empty(n + 1, dtype=np.int64)
    sorted_offsets[0] = 0
    np.cumsum(sorted_lengths, out=sorted_offsets[1:])
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n, dtype=np.int64)
    within_game = np.arange(moves.size, dtype=np.int64) - np.repeat(offsets[:-1], lengths)
    destination = np.repeat(sorted_offsets[:n][rank], lengths) + within_game
    sorted_moves = np.empty_like(moves)
    sorted_moves[destination] = moves

    # Vocabulary and unknown handling come from training games only.
    sorted_game_ids = np.repeat(np.arange(n, dtype=np.int64), sorted_lengths)
    train_moves = sorted_moves[splits[sorted_game_ids] == 0]
    counts = np.bincount(train_moves, minlength=len(move_strings))
    top = np.argsort(-counts, kind="stable")[:vocab_size]
    top = top[counts[top] > 0]
    vocab = [move_strings[int(i)] for i in top]

    remap = np.full(len(move_strings), UNK_ID, dtype=np.int32)
    remap[top] = np.arange(MOVE_OFFSET, MOVE_OFFSET + len(top), dtype=np.int32)
    encoded_moves = remap[sorted_moves]

    unknown_rate = {}
    for code, name in enumerate(SPLIT_NAMES):
        split_targets = encoded_moves[splits[sorted_game_ids] == code]
        unknown_rate[name] = (
            float(np.mean(split_targets == UNK_ID)) if split_targets.size else None
        )

    config = {
        "source_files": [str(path) for path in files],
        "time_controls": list(time_controls),
        "scanned_games": scanned,
        "kept_games": n,
        "max_games": max_games,
        "max_scan": max_scan,
        "max_plies": max_plies,
        "vocab_size": len(vocab),
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "split_games": {"train": n_train, "val": n_val, "test": n_test},
        "unknown_move_rate": unknown_rate,
        "pad_id": PAD_ID,
        "unk_id": UNK_ID,
        "move_offset": MOVE_OFFSET,
        "timestamp_unit": "unix_seconds_utc",
    }
    dataset = MoveDataset(
        moves=encoded_moves,
        offsets=sorted_offsets,
        timestamps=sorted_timestamps,
        splits=splits,
        vocab=vocab,
        config=config,
    )
    save_dataset(dataset, out_path)

    if verbose:
        print(
            f"Saved {n:,} games to {out_path} "
            f"(train/val/test = {n_train:,}/{n_val:,}/{n_test:,} games)."
        )
        print(f"Vocabulary: {len(vocab):,} moves.")
        rates = ", ".join(
            f"{name} {rate:.2%}" for name, rate in unknown_rate.items() if rate is not None
        )
        if rates:
            print(f"Unseen target moves: {rates}.")
    return dataset


def make_windows(
    dataset: MoveDataset,
    split: str | int = "train",
    window: int = 16,
    min_history: int = 0,
    min_ply: int = 0,
) -> Windows:
    """Build left-padded history windows and next-move targets for one split.

    For a target at ply ``t`` the input is the up-to-``window`` moves before
    ply ``t``.  Targets outside the training vocabulary (and padding) are
    skipped, so every returned ``y`` is a valid class id >= 2.  ``min_ply``
    skips targets before that ply and is useful when different window lengths
    must be compared on exactly the same target positions.
    """
    if window < 1:
        raise ValueError("window must be positive.")
    if not 0 <= min_history <= window:
        raise ValueError("min_history must be between 0 and window.")
    if min_ply < 0:
        raise ValueError("min_ply must not be negative.")
    split_code = _split_code(split)
    games = np.flatnonzero(dataset.splits == split_code)

    rows: list[np.ndarray] = []
    targets: list[int] = []
    sides: list[int] = []
    lengths: list[int] = []
    for game_index in games:
        start = int(dataset.offsets[game_index])
        end = int(dataset.offsets[game_index + 1])
        game_moves = dataset.moves[start:end]
        for ply, target in enumerate(game_moves):
            if ply < min_ply:
                continue
            target_id = int(target)
            if target_id < MOVE_OFFSET:
                continue
            history = game_moves[max(0, ply - window):ply]
            if history.size < min_history:
                continue
            row = np.full(window, PAD_ID, dtype=np.int32)
            if history.size:
                row[window - history.size:] = history
            rows.append(row)
            targets.append(target_id)
            sides.append(ply & 1)  # even plies: White to move, odd: Black
            lengths.append(int(history.size))

    if not rows:
        return Windows(
            X=np.empty((0, window), dtype=np.int32),
            y=np.empty(0, dtype=np.int32),
            side=np.empty(0, dtype=np.int8),
            lengths=np.empty(0, dtype=np.int32),
        )
    return Windows(
        X=np.stack(rows),
        y=np.asarray(targets, dtype=np.int32),
        side=np.asarray(sides, dtype=np.int8),
        lengths=np.asarray(lengths, dtype=np.int32),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Filter Lichess PGN archives and save a next-move dataset."
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help=(
            "PGN / .pgn.zst files. If omitted, use the first --months archives "
            "found in ./data."
        ),
    )
    parser.add_argument(
        "--months",
        type=int,
        default=DEFAULT_MONTHS,
        help=(
            "When FILES is omitted, use only the first N sorted archive files "
            f"from ./data (default: {DEFAULT_MONTHS}); 0 uses all archives."
        ),
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="Output .npz path (default: data/chess_sequences.npz).",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=DEFAULT_MAX_GAMES,
        help=(
            "Total kept games, spread evenly across the input files; "
            f"0 means no limit (default: {DEFAULT_MAX_GAMES:,})."
        ),
    )
    parser.add_argument(
        "--max-scan",
        type=int,
        default=None,
        help="Stop after examining this many games, including rejected ones.",
    )
    parser.add_argument("--max-plies", type=int, default=40, help="Moves stored per game.")
    parser.add_argument("--vocab-size", type=int, default=4096, help="Moves kept in vocabulary.")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument(
        "--time-controls",
        nargs="+",
        choices=TIME_CONTROLS,
        default=list(TIME_CONTROLS),
        help="Event markers to keep (default: Rapid Blitz).",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    available_files = sorted(
        p for p in data_dir.glob("*") if p.name.endswith(".pgn") or p.name.endswith(".pgn.zst")
    )
    if args.files:
        files = args.files
    else:
        files = available_files
        if args.months < 0:
            parser.error("--months must be non-negative.")
        if args.months:
            files = files[: args.months]
    if not files:
        parser.error(f"No .pgn or .pgn.zst files found in {data_dir}; run fetch_data.sh first.")

    build_dataset(
        files,
        args.out or data_dir / "chess_sequences.npz",
        max_games=args.max_games or None,
        max_scan=args.max_scan,
        max_plies=args.max_plies,
        vocab_size=args.vocab_size,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        time_controls=tuple(args.time_controls),
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
