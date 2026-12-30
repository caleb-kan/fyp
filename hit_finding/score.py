"""Compare the hits found in each test recording with its MIDI."""

import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from hand_tracking.runs import local_path
from pad_hits.hits import Hit, read_hits
from pad_hits.score import TOLERANCES_MS, match_hits

Sides = tuple[list[Hit], list[Hit]]  # The notes played and predicted.
Recordings = dict[str, Sides]


def match_notes(
    played: list[Hit], predicted: list[Hit], tolerance_s: float
) -> list[tuple[Hit, Hit]]:
    """Match each key by itself, because a long recording is too large to match at once."""
    keys = defaultdict(lambda: ([], []))
    for side, hits in enumerate((played, predicted)):
        for hit in hits:
            keys[hit.pad][side].append(hit)
    return [pair for sides in keys.values() for pair in match_hits(*sides, tolerance_s)]


def _score(recordings: list[Sides]) -> dict[str, float]:
    row = {"played": sum(len(played) for played, _ in recordings)}
    total = row["played"] + sum(len(predicted) for _, predicted in recordings)
    for ms in TOLERANCES_MS:
        pairs = [pair for hits in recordings for pair in match_notes(*hits, ms / 1000)]
        row[f"f1_{ms}ms"] = 2 * len(pairs) / total
    # From the widest tolerance, which comes last.
    errors = [1000 * abs(guess.time_s - hit.time_s) for hit, guess in pairs]
    strengths = [abs(guess.velocity - hit.velocity) for hit, guess in pairs]
    row["median_error_ms"] = median(errors or [math.nan])
    row["mean_velocity_error"] = mean(strengths or [math.nan])
    return row


def _read_run(run: Path) -> Recordings:
    recordings = {
        folder.name: (read_hits(folder / "played.csv"), read_hits(folder / "predicted.csv"))
        for folder in sorted(local_path(run, "runs").glob("*/"))
    }
    if not recordings:
        raise FileNotFoundError(f"No recordings in {run}")
    return recordings


def read_runs(runs: list[Path]) -> dict[str, Recordings]:
    """Read runs that used the same recordings, so they can be compared."""
    recordings = {run.name: _read_run(run) for run in runs}
    played = [{name: hits[0] for name, hits in run.items()} for run in recordings.values()]
    if any(other != played[0] for other in played):
        raise ValueError("These runs can't be compared, because their recordings differ")
    return recordings


def score_run(recordings: Recordings) -> dict[str, dict[str, float]]:
    """Score each test recording, then all of them together."""
    rows = {name: _score([hits]) for name, hits in recordings.items()}
    return rows | {"all": _score(list(recordings.values()))}


def print_scores(runs: list[Path]) -> None:
    scores = {name: score_run(recordings) for name, recordings in read_runs(runs).items()}
    print("run", "recording", *scores[runs[0].name]["all"], sep=" | ")
    for run, rows in scores.items():
        for name, row in rows.items():
            values = (f"{v:.3f}" if isinstance(v, float) else v for v in row.values())
            print(run, name, *values, sep=" | ")
