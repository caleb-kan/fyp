"""Prepare synced takes of the finger pads, so the network can learn from them like the piano."""

import shutil
from fractions import Fraction
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from hit_finding.effects import describe_notes
from hit_finding.instrument import SPLITS, Instrument
from pad_hits.hits import SYNC_HITS, Hit, read_hits, split_playing, write_hits
from shared import LOCAL
from shared.frames import display_image, frames_between
from shared.runs import checksum, local_path, saved_checksum
from shared.window import ask, click, open_window

FOLDER = LOCAL / "pads"
SIZE = 208
GAP = 40  # Pixels between the centers of neighboring pads.
# Four rows of four pads. The numbers rise from left to right, then from bottom to top.
CENTERS = {
    36 + 4 * row + column: (44 + GAP * column, 164 - GAP * row)
    for row in range(4)
    for column in range(4)
}
CORNERS = {36: "bottom left", 39: "bottom right", 51: "top right", 48: "top left"}
# At 240 frames per second, one missing frame is fine, but not two in a row or many in total.
MAX_GAP_S = 0.011  # Phones round their times, so one missing frame can leave 10 ms.
MAX_MISSING = 0.02
SHARPNESS = 4  # Shrink from an image this many times larger, so that thin edges don't flicker.


def take_folders(split: str) -> list[Path]:
    return sorted((FOLDER / split).glob("*/"))


PADS = Instrument(CENTERS, SIZE, SIZE, fps=240, synced=True, folders=take_folders)


def _straighten(image: np.ndarray, view: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(image, view, (SHARPNESS * SIZE, SHARPNESS * SIZE))


def _choose_view(video: Path, before: Hit, after: Hit) -> np.ndarray:
    """Ask where the corner pads are, and return how to look at the pads from straight above."""
    images = [
        display_image(next(frames_between(video, hit.time_s, hit.time_s + 1)))
        for hit in (before, after)
    ]
    centers = SHARPNESS * np.float32([CENTERS[pad] for pad in CORNERS])
    with open_window():
        corners = [
            click(images[0], f"Click the middle of pad {pad}, {place} for the player")
            for pad, place in CORNERS.items()
        ]
        view = cv2.getPerspectiveTransform(np.float32(corners), centers)
        # A wrong corner, a moved camera or another pad layout all show up here.
        check = [_straighten(image, view) for image in images]
        for image in check:
            for pad, (x, y) in CENTERS.items():
                place = SHARPNESS * x - 20, SHARPNESS * y + 10
                cv2.putText(image, str(pad), place, cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
        title = (
            f"Is every number on its pad, and the finger on {before.pad}, in both? Space = yes"
        )
        ask(cv2.resize(np.hstack(check), None, fx=0.7, fy=0.7), title, " ")
    return view


def prepare_take(video: Path, take: Path, split: str) -> None:
    """Cut out the pads and the playing between the slow hits."""
    video, take = local_path(video, "inputs"), local_path(take, "runs")
    digest = checksum(video)
    if saved_checksum(take) != digest:
        raise ValueError(f"{take.name} doesn't come from {video.name}")
    output = FOLDER / split / take.name
    for other in chain.from_iterable(map(take_folders, SPLITS)):
        if other.name == take.name or saved_checksum(other) == digest:
            raise FileExistsError(f"{other} already has this take or video")
    hits = read_hits(take / "hits.csv")
    start, stop, played = split_playing(hits)
    unknown = {hit.pad for hit in played} - set(CENTERS)
    if unknown:
        raise ValueError(f"Expected pads {min(CENTERS)} to {max(CENTERS)}, got {unknown}")
    view = _choose_view(video, hits[SYNC_HITS - 1], hits[-SYNC_HITS])
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FOLDER) as tmp:
        folder = Path(tmp) / "take"
        folder.mkdir()
        shutil.copy(take / "source.sha256", folder)
        write_hits(folder / "hits.csv", played)
        with av.open(str(folder / "keys.mp4"), "w") as file:
            options = {"crf": "14", "preset": "veryfast", "tune": "fastdecode", "g": "120"}
            stream = file.add_stream("libx264", rate=PADS.fps, options=options)
            stream.width, stream.height, stream.pix_fmt = SIZE, SIZE, "yuv420p"
            stream.codec_context.time_base = Fraction(1, 90000)
            times = []
            for source in frames_between(video, start, stop):
                times.append(source.time)
                large = _straighten(display_image(source), view)
                small = cv2.resize(large, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                frame = av.VideoFrame.from_ndarray(gray, "gray")
                frame.pts, frame.time_base = round(90000 * source.time), Fraction(1, 90000)
                file.mux(stream.encode(frame))
            file.mux(stream.encode())
        gaps = np.diff(times)
        missing = abs(PADS.fps * gaps.mean() - 1) > MAX_MISSING
        if missing or gaps.max() > MAX_GAP_S:
            raise ValueError(
                f"Expected {PADS.fps} frames per second, but they are between "
                f"{1000 * gaps.min():.1f} and {1000 * gaps.max():.1f} ms apart"
            )
        np.save(folder / "times.npy", times)
        folder.replace(output)
    quick = (describe_notes(played)[:, 2] == 1).sum()
    print(f"Added {len(played)} hits, {quick} of them quick repeats")
