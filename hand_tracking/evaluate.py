import csv
import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from math import dist
from operator import itemgetter
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from hand_tracking.models.wilor import Hand
from hand_tracking.runs import local_path, new_run
from hand_tracking.video.overlay import INDEX_TIP, draw_hand

LABEL_COLOR = (255, 0, 255)

Point = tuple[float, float]


@dataclass
class Comparison:
    clip: str
    image: Path
    label: Point
    hand: Hand
    error_px: float
    error_gap: float | None


@dataclass
class Clip:
    name: str
    speed: str
    taps: int
    seconds: float
    hands_per_frame: list[int]
    unclear: int
    missed: int
    measured: list[Comparison]
    repeats: list[float]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _read_hands(path: Path) -> dict[str, Hand]:
    """Keep the most confident hand in each frame, since the clips show only one."""
    best = {}
    for (frame, _), group in groupby(_read_csv(path), key=itemgetter("frame", "hand")):
        rows = list(group)
        xy = np.array([[row["x_px"], row["y_px"]] for row in rows], dtype=float)
        hand = Hand(rows[0]["side"], float(rows[0]["confidence"]), xy)
        if frame not in best or hand.confidence > best[frame].confidence:
            best[frame] = hand
    return best


def _clear_points(labels: list[dict[str, str]], target: str) -> dict[str, Point]:
    return {
        row["frame"]: (float(row["x_px"]), float(row["y_px"]))
        for row in labels
        if row["target"] == target and row["x_px"]
    }


def _read_clip(runs: Path, name: str) -> Clip:
    match = re.fullmatch(r"(.+)-\d+", name)
    if not match:
        raise ValueError(f"Name each clip <speed>-<number>, such as slow-1. Got {name}")
    run = local_path(runs / name, "runs")
    labeled = local_path(runs / f"{name}-labels", "runs")
    digests = {(path / "source.sha256").read_text().split()[0] for path in (run, labeled)}
    if len(digests) > 1:
        raise ValueError(f"The labels and predictions for {name} come from different videos")

    labels = _read_csv(labeled / "labels.csv")
    tips = _clear_points(labels, "tip")
    marks = [
        *_clear_points(labels, "mark_1").values(),
        *_clear_points(labels, "mark_2").values(),
    ]
    gap = dist(*marks) if len(marks) == 2 else None
    predictions = _read_hands(run / "landmarks.csv")
    measured = []
    for frame, label in tips.items():
        if frame not in predictions:
            continue
        hand = predictions[frame]
        error = dist(label, hand.xy[INDEX_TIP])
        image = labeled / f"{int(frame):08d}.png"
        measured.append(
            Comparison(name, image, label, hand, error, error / gap if gap else None)
        )

    frames = _read_csv(run / "frames.csv")
    span = (int(frames[-1]["pts"]) - int(frames[0]["pts"])) * Fraction(frames[0]["time_base"])
    return Clip(
        name=name,
        speed=match.group(1),
        taps=int(labels[0]["taps"]),
        # The span stops at the start of the last frame, so add one frame interval.
        seconds=float(span * len(frames) / (len(frames) - 1)),
        hands_per_frame=[int(row["hands"]) for row in frames],
        unclear=sum(row["target"] == "tip" for row in labels) - len(tips),
        missed=len(tips) - len(measured),
        measured=measured,
        repeats=[
            dist(point, tips[frame])
            for frame, point in _clear_points(labels, "repeat").items()
            if frame in tips
        ],
    )


def _summarize(name: str, clips: list[Clip]) -> dict[str, object]:
    hands = [count for clip in clips for count in clip.hands_per_frame]
    measured = [item for clip in clips for item in clip.measured]
    errors = [item.error_px for item in measured]
    gaps = [item.error_gap for item in measured]
    repeats = [value for clip in clips for value in clip.repeats]
    rate = sum(clip.taps for clip in clips) / sum(clip.seconds for clip in clips)
    return {
        "clip": name,
        "taps_per_s": round(rate, 2),
        "frames": len(hands),
        "detected_pct": round(100 * sum(count > 0 for count in hands) / len(hands), 1),
        "extra_hand_frames": sum(count > 1 for count in hands),
        "unclear": sum(clip.unclear for clip in clips),
        "missed": sum(clip.missed for clip in clips),
        "measured": len(measured),
        "median_px": round(median(errors), 1) if errors else "",
        "max_px": round(max(errors), 1) if errors else "",
        # Leave this blank if any clip lacks a mark, so it covers the same frames as median_px.
        "median_gap": round(median(gaps), 3) if gaps and None not in gaps else "",
        "repeat_px": round(median(repeats), 1) if repeats else "",
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _save_example(path: Path, item: Comparison) -> None:
    image = cv2.imread(str(item.image))
    if image is None:
        raise OSError(f"Failed to read {item.image}")
    draw_hand(image, item.hand)
    center = np.rint(item.label).astype(int).tolist()
    size = max(image.shape[:2]) // 60
    cv2.drawMarker(image, center, LABEL_COLOR, cv2.MARKER_TILTED_CROSS, size, 2)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to write {path.name}")


def _save_errors(folder: Path, measured: list[Comparison]) -> None:
    rows = []
    for item in measured:
        x, y = item.hand.xy[INDEX_TIP]
        rows.append(
            {
                "clip": item.clip,
                "frame": int(item.image.stem),
                "label_x_px": item.label[0],
                "label_y_px": item.label[1],
                "predicted_x_px": round(x, 2),
                "predicted_y_px": round(y, 2),
                "error_px": round(item.error_px, 2),
            }
        )
    _write_csv(folder / "errors.csv", rows)
    ranked = sorted(measured, key=lambda item: item.error_px)
    _save_example(folder / "best.png", ranked[0])
    _save_example(folder / "worst.png", ranked[-1])


def evaluate(names: list[str], output: Path) -> list[dict[str, object]]:
    """Compare the labels and predictions for each clip, then pool them by speed."""
    with new_run(output) as tmp:
        clips = [_read_clip(output.absolute().parent, name) for name in dict.fromkeys(names)]
        summary = [_summarize(clip.name, [clip]) for clip in clips]
        for speed in dict.fromkeys(clip.speed for clip in clips):
            group = [clip for clip in clips if clip.speed == speed]
            summary.append(_summarize(f"all {speed}", group))
        _write_csv(tmp / "summary.csv", summary)
        measured = [item for clip in clips for item in clip.measured]
        if measured:
            _save_errors(tmp, measured)
    return summary
