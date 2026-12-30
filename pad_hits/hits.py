import csv
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

SYNC_HITS = 5  # Slow hits at the start and again at the end of every take.
CHECK_HITS = 5  # Hits from the playing, which test the sync without setting it.
MIN_GAP_S = 0.3
MIN_PAUSE_S = 0.1  # How much longer the pauses around the slow hits are than their other gaps.
CHORD_S = 0.03


class Hit(NamedTuple):
    time_s: float
    pad: int
    velocity: int | None = None


def read_hits(path: Path) -> list[Hit]:
    with path.open(newline="") as file:
        return [
            Hit(
                float(row["time_s"]),
                int(row["pad"]),
                int(row["velocity"]) if row.get("velocity") else None,
            )
            for row in csv.DictReader(file)
        ]


def write_hits(path: Path, hits: list[Hit]) -> None:
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(Hit._fields)
        writer.writerows((f"{hit.time_s:.6f}", hit.pad, hit.velocity) for hit in hits)


def strike_times(times: list[float]) -> list[float]:
    """Return when each strike starts, counting notes played together as one strike."""
    strikes = []
    for time in times:
        if not strikes or time - strikes[-1] > CHORD_S:
            strikes.append(time)
    return strikes


def split_take(hits: list[Hit]) -> tuple[list[Hit], list[Hit]]:
    """Return the slow hits at both ends and the played hits on the same pad."""
    slow = hits[:SYNC_HITS] + hits[-SYNC_HITS:]
    pads = {hit.pad for hit in slow}
    played = [hit for hit in hits[SYNC_HITS:-SYNC_HITS] if hit.pad in pads]
    gaps = [after.time_s - before.time_s for before, after in pairwise(hits)]
    if not (
        len(pads) == 1
        and len(played) >= CHECK_HITS
        and min(gaps[:SYNC_HITS] + gaps[-SYNC_HITS:]) >= MIN_GAP_S
        # Two hits, a pause and three hits, with another pause next to the playing. Without
        # this rhythm, a missed or extra hit could shift the whole take unnoticed.
        and min(gaps[1], gaps[4]) - max(gaps[0], gaps[2], gaps[3]) >= MIN_PAUSE_S
        and min(gaps[-5], gaps[-3]) - max(gaps[-4], gaps[-2], gaps[-1]) >= MIN_PAUSE_S
    ):
        raise ValueError(
            "This take can't be synced. It needs two slow hits, a longer pause and three more "
            "slow hits on one pad at each end, a longer pause between them and the playing, and "
            f"at least {CHECK_HITS} hits on that pad in the playing. If you touched a pad by "
            "accident before, between or after the slow hits, delete its row from hits.csv. "
            "Otherwise record a new take"
        )
    return slow, played


def split_playing(hits: list[Hit]) -> tuple[float, float, list[Hit]]:
    """Return when the playing starts and stops, and its hits without the slow ones."""
    times = [hit.time_s for hit in hits]
    start = (times[SYNC_HITS - 1] + times[SYNC_HITS]) / 2
    stop = (times[-SYNC_HITS - 1] + times[-SYNC_HITS]) / 2
    return start, stop, hits[SYNC_HITS:-SYNC_HITS]
