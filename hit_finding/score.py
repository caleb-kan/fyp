"""Compare the hits found in each test recording with its MIDI."""

import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.optimize import linear_sum_assignment

from pad_hits.hits import Hit, read_hits
from shared.runs import local_path

TOLERANCES_MS = (5, 10, 20, 50)
SHUFFLES = 20
PAUSE_S = 1
NO_MATCH = 1e6

Sides = tuple[list[Hit], list[Hit]]  # The hits played and predicted.
Recordings = dict[str, Sides]


def match_hits(
    played: list[Hit], predicted: list[Hit], tolerance_s: float
) -> list[tuple[Hit, Hit]]:
    """Pair as many hits on the same key as possible, then keep the closest pairing."""
    keys = defaultdict(lambda: ([], []))
    for side, hits in enumerate((played, predicted)):
        for hit in hits:
            keys[hit.pad][side].append(hit)
    pairs = []
    for hits, guesses in keys.values():
        times = [[hit.time_s for hit in side] for side in (hits, guesses)]
        # Hits are saved in microseconds. Rounding keeps a gap of exactly the tolerance inside.
        gaps = np.abs(np.subtract.outer(*times)).round(6)
        allowed = gaps <= tolerance_s
        rows, columns = linear_sum_assignment(np.where(allowed, gaps, NO_MATCH))
        pairs += [(hits[r], guesses[c]) for r, c in zip(rows, columns) if allowed[r, c]]
    return pairs


def _move(played: list[Hit], predicted: list[Hit], rng: random.Random) -> list[Hit]:
    """Move the predictions of each key by a random time, so they only match by chance."""
    start, length = played[0].time_s, played[-1].time_s - played[0].time_s
    shifts = defaultdict(lambda: rng.uniform(0, length) - start)
    return [
        hit._replace(time_s=(hit.time_s + shifts[hit.pad]) % length + start)
        for hit in predicted
    ]


def _count_in_pauses(played: list[Hit], predicted: list[Hit]) -> int:
    """Count predictions over a second from every hit, such as when fingers stop above a pad."""
    times = np.array([hit.time_s for hit in played])
    return sum(np.abs(times - guess.time_s).min() > PAUSE_S for guess in predicted)


def _score(recordings: list[Sides]) -> dict[str, float]:
    played, found = (sum(map(len, side)) for side in zip(*recordings, strict=True))

    def match(recordings: list[Sides], ms: int) -> list[tuple[Hit, Hit]]:
        return [pair for hits in recordings for pair in match_hits(*hits, ms / 1000)]

    rng = random.Random(0)
    moved = [
        [(hits, _move(hits, guesses, rng)) for hits, guesses in recordings]
        for _ in range(SHUFFLES)
    ]
    row = {"played": played}
    for ms in TOLERANCES_MS:
        pairs = match(recordings, ms)
        row[f"found_{ms}ms"] = len(pairs) / played
        row[f"f1_{ms}ms"] = 2 * len(pairs) / (played + found)
        chance = mean(len(match(shuffle, ms)) for shuffle in moved)
        row[f"chance_{ms}ms"] = 2 * chance / (played + found)
    # From the widest tolerance, which comes last.
    row["missed"], row["false"] = played - len(pairs), found - len(pairs)
    row["false_in_pauses"] = sum(_count_in_pauses(*hits) for hits in recordings)
    errors = [1000 * (guess.time_s - hit.time_s) for hit, guess in pairs] or [math.nan]
    strengths = [abs(guess.velocity - hit.velocity) for hit, guess in pairs] or [math.nan]
    velocities = [hit.velocity for hit, _ in pairs] or [math.nan]
    middle = median(velocities)
    row["median_early_or_late_ms"] = median(errors)
    row["median_error_ms"] = median(map(abs, errors))
    row["mean_velocity_error"] = mean(strengths)
    # How far out the velocities would be if every one were the middle one.
    row["middle_velocity_error"] = mean(abs(velocity - middle) for velocity in velocities)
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


def shared_errors(runs: dict[str, Recordings]) -> tuple[int, dict[str, float]]:
    """Count the hits that every run found, and return the median error in ms on them.

    A run that misses the hardest hits can look exact. This compares the same hits in every run.
    """
    errors = {
        run: {
            (name, hit): 1000 * abs(guess.time_s - hit.time_s)
            for name, sides in recordings.items()
            for hit, guess in match_hits(*sides, TOLERANCES_MS[-1] / 1000)
        }
        for run, recordings in runs.items()
    }
    shared = set.intersection(*map(set, errors.values()))
    return len(shared), {
        run: median([found[hit] for hit in shared] or [math.nan])
        for run, found in errors.items()
    }


def print_scores(runs: list[Path]) -> None:
    recordings = read_runs(runs)
    scores = {name: score_run(run) for name, run in recordings.items()}
    print("run", "recording", *scores[runs[0].name]["all"], sep=" | ")
    for run, rows in scores.items():
        for name, row in rows.items():
            values = (f"{v:.3f}" if isinstance(v, float) else v for v in row.values())
            print(run, name, *values, sep=" | ")
    count, medians = shared_errors(recordings)
    print(f"Median error in ms on the {count} hits that every run found")
    for run, error in medians.items():
        print(run, f"{error:.3f}", sep=" | ")
