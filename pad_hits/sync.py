import csv
import math
import random
from contextlib import closing
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from pad_hits.hits import CHECK_HITS, Hit, read_hits, split_take, write_hits
from shared.frames import display_image, frame_times, frames_between
from shared.runs import local_path, video_run
from shared.window import ask, click, open_window

MAX_ERROR_S = 0.01  # For each slow hit.
MAX_MEDIAN_S = 0.005  # For the hits from the playing, about one frame at 240 per second.
CROP_VIEW = 800
STEPS = {"a": -1, "d": 1, "w": -10, "s": 10}
SAVE, UNCLEAR = " u"

Crop = tuple[slice, slice]
Touches = list[tuple[Hit, float]]


@dataclass
class Sync:
    checked: int
    median_error_ms: float
    worst_error_ms: float
    fps: float
    longest_gap_ms: float


def _choose_crop(video: Path, first_hit: float) -> Crop:
    """Ask where the sync pad is and return the area around it."""
    with closing(frames_between(video, first_hit, math.inf)) as frames:
        frame = next(frames, None)
    if frame is None:
        raise ValueError(f"The video ends before {first_hit} seconds. Check --first-hit")
    image = display_image(frame)
    height, width = image.shape[:2]
    center = click(image, "Click the pad you used for the slow hits")
    side = min(height, width) // 3
    left, top = np.clip(center - side / 2, 0, (width - side, height - side)).astype(int)
    return slice(top, top + side), slice(left, left + side)


def _find_touch(
    video: Path, crop: Crop, rng: random.Random, title: str, expected: float, width: float
) -> float | None:
    """Let the user step to the first frame where the finger touches the pad."""
    # Vary where each window starts, so the expected frame doesn't give itself away.
    start = expected - width * rng.uniform(0.5, 1)
    frames = [
        (frame.time, display_image(frame)[crop].copy())
        for frame in frames_between(video, start, expected + width)
    ]
    title += ". D/A = next/previous, S/W = 10 frames, Space = first touch, U = unclear"
    index = 0
    while frames:
        view = cv2.resize(frames[index][1], (CROP_VIEW, CROP_VIEW))
        answer = ask(view, title, SAVE + UNCLEAR + "".join(STEPS))
        if answer == UNCLEAR:
            return None
        if answer == SAVE and index:
            # The finger landed somewhere between this frame and the one before.
            return (frames[index - 1][0] + frames[index][0]) / 2
        index = min(max(index + STEPS.get(answer, 0), 0), len(frames) - 1)
    return None


def _fit(touches: Touches, playing_start: float) -> np.polynomial.Polynomial:
    """Map MIDI time to video time with a line through the slow hits."""
    early = sum(hit.time_s < playing_start for hit, _ in touches)
    # When the sync is one hit off, 3 of the 5 slow hits can still line up.
    if min(early, len(touches) - early) < 4:
        raise ValueError(
            "Mark at least 4 clear touches at the start and 4 at the end. "
            "If you couldn't see them, check --first-hit"
        )
    # The phone and the Mac keep slightly different time, so fit a rate and an offset.
    line = np.polynomial.Polynomial.fit(
        [hit.time_s for hit, _ in touches], [seen for _, seen in touches], 1
    ).convert()
    errors = [abs(error) for error in _errors(line, touches)]
    worst = max(errors)
    if worst > MAX_ERROR_S:
        seen = touches[errors.index(worst)][1]
        raise ValueError(
            "The slow hits don't match the recording. The worst is the one at "
            f"{seen:.1f} seconds, {1000 * worst:.0f} ms out. Check that touch and --first-hit"
        )
    return line


def _errors(line: np.polynomial.Polynomial, touches: Touches) -> list[float]:
    return [seen - float(line(hit.time_s)) for hit, seen in touches]


def _write_touches(
    path: Path, line: np.polynomial.Polynomial, groups: dict[str, Touches]
) -> None:
    with path.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "midi_s", "velocity", "touch_s", "error_ms"])
        for kind, touches in groups.items():
            for (hit, seen), error in zip(touches, _errors(line, touches), strict=True):
                row = [f"{hit.time_s:.6f}", hit.velocity, f"{seen:.6f}", f"{1000 * error:.3f}"]
                writer.writerow([kind, *row])


def sync_take(video: Path, recording: Path, output: Path, first_hit: float) -> Sync:
    """Convert recorded hits to video time, using first touches marked by hand."""
    hits = read_hits(local_path(recording, "runs") / "hits.csv")
    slow_hits, played = split_take(hits)
    with video_run(video, output) as tmp:
        times = frame_times(video)
        slow, checks = [], []
        with open_window():
            crop = _choose_crop(video, first_hit)
            rng = random.Random(video.name)
            # The first hit is only known to the second, so show all of that second.
            offset, width = first_hit + 0.25 - hits[0].time_s, 1.5
            for number, hit in enumerate(slow_hits, 1):
                title = f"Slow hit {number}/{len(slow_hits)}"
                touch = _find_touch(video, crop, rng, title, hit.time_s + offset, width)
                if touch is not None:
                    slow.append((hit, touch))
                    offset, width = touch - hit.time_s, 0.1
            line = _fit(slow, played[0].time_s)
            # Check one random hit from each part of the playing, so none goes untested.
            edges = [len(played) * part // CHECK_HITS for part in range(CHECK_HITS + 1)]
            for number, (start, stop) in enumerate(pairwise(edges), 1):
                hit = played[rng.randrange(start, stop)]
                title = f"Played hit {number}/{CHECK_HITS}"
                touch = _find_touch(video, crop, rng, title, float(line(hit.time_s)), 0.1)
                if touch is not None:
                    checks.append((hit, touch))
        errors = [abs(error) for error in _errors(line, checks)]
        if len(errors) < 3 or median(errors) > MAX_MEDIAN_S:
            raise ValueError(
                "The slow hits line up but the playing doesn't, so the sync may be wrong. "
                "Check --first-hit, and mark at least 3 clear touches in the playing"
            )
        write_hits(
            tmp / "hits.csv", [hit._replace(time_s=float(line(hit.time_s))) for hit in hits]
        )
        _write_touches(tmp / "sync.csv", line, {"slow": slow, "played": checks})
    return Sync(
        checked=len(errors),
        median_error_ms=1000 * median(errors),
        worst_error_ms=1000 * max(errors),
        fps=(len(times) - 1) / (times[-1] - times[0]),
        longest_gap_ms=1000 * max(after - before for before, after in pairwise(times)),
    )
