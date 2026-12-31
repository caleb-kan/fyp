"""Measure which notes are missed or badly timed: soft ones, fast ones or quick repeats.

Some recordings are harder than others, so this only compares notes of the same recording. It
shows what goes along with a mistake, which isn't always what causes it. It leaves out notes that
come too soon after the last one on the same key to be a new press.
"""

from pathlib import Path

import numpy as np

from hit_finding.score import TOLERANCES_MS, Recordings, match_hits, read_runs
from pad_hits.hits import Hit, strike_times

WINDOW_S = 5  # The playing speed at a note is the number of strikes in this time around it.
REPEAT_S = 1 / 6  # A key that is played again within this time counts as a quick repeat.
# In most of PianoVAM's repeats within this time, the key hardly came up in between.
TOO_SOON_S = 0.1
BLOCK_S = 10
SAMPLES = 1000
EFFECTS = ("20 more velocity", "4 more strikes per second", "quick repeat of the key")
OUTCOMES = (*(f"% found within {ms} ms" for ms in TOLERANCES_MS), "ms late", "ms early or late")


def describe_notes(played: list[Hit]) -> np.ndarray:
    """Return the velocity, playing speed and quick repeats, in the units of EFFECTS.

    A repeat that comes too soon is NaN.
    """
    times = np.array([hit.time_s for hit in played])
    window = np.clip([times - WINDOW_S / 2, times + WINDOW_S / 2], times[0], times[-1])
    around = np.searchsorted(strike_times(times), window)
    last = {}
    repeats = []
    for hit in played:
        # Hits are saved in microseconds. Rounding keeps a gap of exactly the limit above it.
        gap = round(hit.time_s - last.get(hit.pad, -np.inf), 6)
        repeats.append(np.nan if gap < TOO_SOON_S else gap < REPEAT_S)
        last[hit.pad] = hit.time_s
    velocities = [hit.velocity / 20 for hit in played]
    speeds = np.diff(around, axis=0)[0] / np.diff(window, axis=0)[0] / 4
    return np.stack([velocities, speeds, repeats], axis=1)


def _judge_notes(played: list[Hit], predicted: list[Hit]) -> np.ndarray:
    """Return the OUTCOMES of every note. The errors of missed notes are NaN."""
    numbers = {hit: number for number, hit in enumerate(played)}
    outcomes = np.zeros((len(played), len(OUTCOMES)))
    outcomes[:, -2] = np.nan
    for column, ms in enumerate(TOLERANCES_MS):
        pairs = match_hits(played, predicted, ms / 1000)
        outcomes[[numbers[hit] for hit, _ in pairs], column] = 100
    # From the widest tolerance, which comes last.
    for hit, guess in pairs:
        outcomes[numbers[hit], -2] = 1000 * (guess.time_s - hit.time_s)
    outcomes[:, -1] = np.abs(outcomes[:, -2])
    return outcomes


def _fit(recordings: list[np.ndarray]) -> np.ndarray:
    """Fit a line through the notes, with a separate starting level for each recording."""
    total = sum(
        # A recording without any matches has no timing errors, so all its sums are 0.
        sums[1:, 1:] - np.outer(sums[0, 1:], sums[0, 1:]) / max(sums[0, 0], 1)
        for sums in recordings
    )
    if np.linalg.matrix_rank(total[:-1, :-1], tol=1e-6) < len(EFFECTS):
        raise ValueError("There are too few soft, fast or quickly repeated notes to compare")
    return np.linalg.solve(total[:-1, :-1], total[:-1, -1])


def measure_effects(run: Recordings, other: Recordings | None = None) -> np.ndarray:
    """Return what each of the EFFECTS adds to each of the OUTCOMES, and its 95% range.

    With another run, use the difference between the two runs for the same note. The result is
    (outcomes, effects, 3).
    """
    parts = []
    for name, (played, predicted) in run.items():
        outcomes = _judge_notes(played, predicted)
        if other:
            outcomes -= _judge_notes(*other[name])
        blocks = np.array([hit.time_s // BLOCK_S for hit in played])
        parts.append((describe_notes(played), outcomes, blocks))
    results = []
    for number in range(len(OUTCOMES)):
        recordings = []
        for notes, outcomes, blocks in parts:
            rows = np.column_stack([np.ones(len(notes)), notes, outcomes[:, number]])
            rows[np.isnan(rows).any(axis=1)] = 0  # These notes then add nothing to the sums.
            sums = [
                rows[blocks == block].T @ rows[blocks == block] for block in np.unique(blocks)
            ]
            recordings.append(np.array(sums))
        # Neighboring notes are alike, so draw whole blocks of time and not single notes.
        rng = np.random.default_rng(0)
        draws = [
            _fit([sums[rng.integers(len(sums), size=len(sums))].sum(0) for sums in recordings])
            for _ in range(SAMPLES)
        ]
        effects = _fit([sums.sum(0) for sums in recordings])
        results.append(np.stack([effects, *np.percentile(draws, [2.5, 97.5], axis=0)], axis=1))
    return np.array(results)


def quick_repeats_found(run: Recordings) -> np.ndarray:
    """Return the % of all quick repeats that were found within each of the TOLERANCES_MS."""
    found = [
        _judge_notes(*hits)[describe_notes(hits[0])[:, 2] == 1, : len(TOLERANCES_MS)]
        for hits in run.values()
    ]
    return np.concatenate(found).mean(axis=0)


def print_effects(runs: list[Path]) -> None:
    """Print the effects in each run, then how those of the first run differ from the others."""
    recordings = read_runs(runs)
    first, *others = recordings
    tables = {name: measure_effects(run) for name, run in recordings.items()}
    for other in others:
        tables[f"{first} minus {other}"] = measure_effects(recordings[first], recordings[other])
    notes = np.concatenate([describe_notes(hits) for hits, _ in recordings[first].values()])
    too_soon = np.isnan(notes[:, 2]).sum()
    print(f"Left out {too_soon} of {len(notes)} notes, because they repeat a key too soon")
    quick = (notes[:, 2] == 1).sum()
    print(f"{quick} quick repeats, found within {', '.join(map(str, TOLERANCES_MS))} ms")
    for name, run in recordings.items():
        print(name, *(f"{found:.1f}%" for found in quick_repeats_found(run)), sep=" | ")
    print("Differences between notes of the same recording, with their 95% ranges")
    print("run", "outcome", *EFFECTS, sep=" | ")
    for name, table in tables.items():
        for outcome, row in zip(OUTCOMES, table, strict=True):
            cells = (f"{value:+.1f} ({low:+.1f} to {high:+.1f})" for value, low, high in row)
            print(name, outcome, *cells, sep=" | ")
