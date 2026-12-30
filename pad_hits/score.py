import random
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.optimize import linear_sum_assignment

from hand_tracking.runs import check_same_video, local_path
from pad_hits.hits import SYNC_HITS, Hit, read_hits

TOLERANCES_MS = (10, 20, 50)
SHUFFLES = 200
NO_MATCH = 1e6


def match_hits(
    played: list[Hit], predicted: list[Hit], tolerance_s: float
) -> list[tuple[Hit, Hit]]:
    """Pair as many hits on the same pad as possible, then keep the closest pairing."""
    if not played or not predicted:
        return []
    times = np.array([hit.time_s for hit in played])[:, None]
    pads = np.array([hit.pad for hit in played])[:, None]
    # Hits are saved in microseconds. Rounding keeps a gap of exactly the tolerance inside it.
    gaps = np.abs(times - [hit.time_s for hit in predicted]).round(6)
    allowed = (gaps <= tolerance_s) & (pads == [hit.pad for hit in predicted])
    rows, columns = linear_sum_assignment(np.where(allowed, gaps, NO_MATCH))
    return [(played[r], predicted[c]) for r, c in zip(rows, columns) if allowed[r, c]]


def _f1(played: list[Hit], predicted: list[Hit], tolerance_s: float) -> float:
    total = len(played) + len(predicted)
    return 2 * len(match_hits(played, predicted, tolerance_s)) / total


def _by_chance(
    played: list[Hit], predicted: list[Hit], tolerance_s: float, start: float, length: float
) -> float:
    """Average the F1 of the same predictions moved in time by random amounts."""
    rng = random.Random(0)
    scores = []
    for _ in range(SHUFFLES):
        shift = rng.uniform(0, length) - start
        moved = [
            hit._replace(time_s=(hit.time_s + shift) % length + start) for hit in predicted
        ]
        scores.append(_f1(played, moved, tolerance_s))
    return mean(scores)


def score_take(take: Path, predictions: Path) -> dict[str, float | int]:
    take, predictions = local_path(take, "runs"), local_path(predictions, "runs")
    check_same_video(take, predictions)
    hits = read_hits(take / "hits.csv")
    predicted = read_hits(predictions / "hits.csv")
    times = [hit.time_s for hit in hits]
    # The slow hits set the clock, so only score what was played between them.
    start = (times[SYNC_HITS - 1] + times[SYNC_HITS]) / 2
    stop = (times[-SYNC_HITS - 1] + times[-SYNC_HITS]) / 2
    played = hits[SYNC_HITS:-SYNC_HITS]
    predicted = [hit for hit in predicted if start <= hit.time_s < stop]

    result = {
        "played": len(played),
        "predicted": len(predicted),
        "hits_per_s": (len(played) - 1) / (played[-1].time_s - played[0].time_s),
    }
    for tolerance in TOLERANCES_MS:
        seconds = tolerance / 1000
        result[f"f1_{tolerance}ms"] = _f1(played, predicted, seconds)
        result[f"chance_{tolerance}ms"] = _by_chance(
            played, predicted, seconds, start, stop - start
        )
    pairs = match_hits(played, predicted, TOLERANCES_MS[-1] / 1000)
    result["missed"] = len(played) - len(pairs)
    result["false"] = len(predicted) - len(pairs)
    if pairs:
        errors = [1000 * (guess.time_s - hit.time_s) for hit, guess in pairs]
        result["median_early_or_late_ms"] = median(errors)
        result["median_error_ms"] = median(map(abs, errors))
    strengths = [(h.velocity, g.velocity) for h, g in pairs if g.velocity is not None]
    if strengths:
        result["mean_velocity_error"] = mean(abs(hit - guess) for hit, guess in strengths)
    return result
