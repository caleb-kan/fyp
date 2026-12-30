"""Check WiLoR on piano notes whose finger PianoVAM's authors labeled by hand.

A fingertip should be on its key when the note starts. How far it is from the middle of the key,
sideways, shows how accurately WiLoR follows fingers. That distance also includes where on the
key the finger landed, some wrong labels and a simple map of the keys. The map puts black keys
halfway between white ones, but in the video they are up to half a white key away from there. In
two of the recordings, the video is also about 50 ms late. So WiLoR's own error is probably
smaller.
"""

import csv
import math
import subprocess
from collections import defaultdict
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from hand_tracking import LOCAL
from hand_tracking.runs import checksum, local_path
from hand_tracking.video.frames import frames_between
from hand_tracking.video.overlay import FINGERTIPS
from hit_finding.keyboard import KEYS_HEIGHT, WHITE_WIDTH, WIDTH, key_center
from hit_finding.pianovam import FOLDER, FPS, URL, download, keyboard_corners, metadata

# Three are from September 2024, when the videos show every image twice. That can show a hand one
# frame late, which matters less for where a finger is than for when it lands.
LABELED = (
    "2024-02-15_20-07-54",
    "2024-02-15_21-40-43",
    "2024-02-15_21-57-38",
    "2024-02-17_21-44-37",
    "2024-02-17_22-33-45",
    "2024-02-22_11-58-09",
    "2024-03-11_22-23-29",
    "2024-04-08_22-49-18",
    "2024-09-02_14-10-41",
    "2024-09-04_19-52-57",
    "2024-09-05_13-25-10",
)
CHORD_S = 0.03  # Notes this close to the first one count as the same strike, as in a chord.
SIDES = {"L": "left", "R": "right"}
VIDEO = LOCAL / "inputs" / "piano-fingers.mp4"


def _read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


def _labeled_frames(name: str, folder: Path) -> Iterator[tuple[np.ndarray, list[list[str]]]]:
    """Yield each frame where labeled notes start, with a row for each of those notes."""
    labels = _read_csv(download(f"Fingering_GT/{name}.tsv", folder), "\t")
    # Only the first part of each recording is labeled.
    end = max(float(label["onset"]) for label in labels) + 1
    video = folder / "part.mp4"
    part = ["-t", str(end), "-i", f"{URL}/Video/{name}.mp4", "-an", "-c", "copy"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *part, video], check=True)
    waiting = sorted(labels, key=lambda label: float(label["onset"]))
    for time, image in frames_between(video, 0, end):
        rows = []
        while waiting and float(waiting[0]["onset"]) < time + 0.5 / FPS:
            label = waiting.pop(0)
            side = SIDES[label["hand"]]
            rows.append([name, label["onset"], label["note"], side, label["finger"]])
        if rows:
            yield image, rows
    if waiting:
        raise ValueError(f"The video of {name} ends before its last labeled note")


def prepare_piano() -> int:
    """Make one video from the frames where the labeled notes start. Return their number."""
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    VIDEO.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    download("metadata.json", FOLDER)
    notes = []
    with TemporaryDirectory(dir=FOLDER) as tmp:
        folder = Path(tmp)
        frames = chain.from_iterable(_labeled_frames(name, folder) for name in LABELED)
        with av.open(str(folder / VIDEO.name), "w") as output:
            stream = output.add_stream("libx264", rate=30, options={"crf": "12"})
            stream.width, stream.height, stream.pix_fmt = 1920, 1080, "yuv420p"
            for number, (image, rows) in enumerate(frames, 1):
                output.mux(stream.encode(av.VideoFrame.from_ndarray(image, "bgr24")))
                notes += [[number, *row] for row in rows]
            output.mux(stream.encode())
        with (FOLDER / "fingers.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "recording", "onset", "key", "side", "finger"])
            writer.writerows(notes)
        (folder / VIDEO.name).replace(VIDEO)
    return len(notes)


def _read_fingertips(run: Path) -> dict[tuple[str, str, int], tuple[float, float]]:
    """Return each fingertip of the most confident left and right hand in each frame."""
    rows = _read_csv(run / "landmarks.csv")
    rows.sort(key=lambda row: float(row["confidence"]))
    return {
        (row["frame"], row["side"], int(row["joint"]) // 4): (
            float(row["x_px"]),
            float(row["y_px"]),
        )
        for row in rows
        if int(row["joint"]) in FINGERTIPS
    }


def _strikes_per_s(onsets: list[float]) -> float:
    strikes = onsets[:1]
    for onset in onsets:
        if onset - strikes[-1] > CHORD_S:
            strikes.append(onset)
    return (len(strikes) - 1) / (strikes[-1] - strikes[0])


def check_piano(run: Path) -> list[dict[str, str | int | float]]:
    """Measure how far WiLoR's fingertips are from the keys they pressed, in white keys."""
    run = local_path(run, "runs")
    if (run / "source.sha256").read_text().split()[0] != checksum(VIDEO):
        raise ValueError(f"{run.name} doesn't come from the current {VIDEO.name}")
    keyboard = np.float32([[0, 0], [WIDTH, 0], [WIDTH, KEYS_HEIGHT], [0, KEYS_HEIGHT]])
    corners = {piece["record_time"]: keyboard_corners(piece) for piece in metadata()}
    tips = _read_fingertips(run)
    onsets, errors = defaultdict(list), defaultdict(list)
    for note in _read_csv(FOLDER / "fingers.csv"):
        name = note["recording"]
        onsets[name].append(float(note["onset"]))
        error = math.inf  # A missing fingertip is worse than any distance.
        tip = tips.get((note["frame"], note["side"], int(note["finger"])))
        if tip:
            view = cv2.getPerspectiveTransform(np.float32(corners[name]), keyboard)
            x = cv2.perspectiveTransform(np.float32([[tip]]), view)[0, 0, 0]
            error = float(abs(x - key_center(int(note["key"]))[0]) / WHITE_WIDTH)
        errors[name].append(error)
    speeds = {name: round(_strikes_per_s(times), 1) for name, times in onsets.items()}
    errors["all"] = [error for group in errors.values() for error in group]
    return [
        {
            "recording": name,
            "strikes_per_s": speeds.get(name, ""),
            "notes": len(group),
            "missed": group.count(math.inf),
            "median_error": round(median(group), 2),
            "within_half_a_key": round(sum(error < 0.5 for error in group) / len(group), 2),
        }
        for name, group in errors.items()
    ]
