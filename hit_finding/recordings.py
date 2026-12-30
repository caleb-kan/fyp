import math
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from hit_finding.curves import hits_to_curves
from hit_finding.instrument import Instrument
from pad_hits.hits import Hit, read_hits
from shared.frames import display_image, frame_times, frames_between

EXAMPLE_S = 2
PART_S = 10
CONTEXT_S = 1
LIGHT = np.arange(256, dtype=np.float32) ** 2.2  # The light behind each pixel value.


@dataclass
class Recording:
    """A video of the keys, with the hits from its MIDI."""

    name: str
    video: Path
    hits: list[Hit]
    shown: np.ndarray  # When the video shows each frame.
    times: np.ndarray  # When the camera took it.
    instrument: Instrument
    step: int  # A slower camera takes only one of every so many frames.
    average: bool  # Whether it averages them instead.
    offset: float = 0.0  # Seconds that the video is later than the MIDI.

    def frames(self, start: int, stop: int) -> np.ndarray:
        """Return the images that the camera would take in part of the video."""
        first, last = self.shown[start] - 1e-6, self.shown[stop - 1] + 1e-6
        # The cluster allows few threads, and more don't make these small videos any faster.
        frames = frames_between(self.video, first, last, threads=1)
        # Skipping frames copies a slower camera with the same exposure time.
        kept = frames if self.average else islice(frames, 0, None, self.step)
        images = np.stack([display_image(frame)[:, :, 0] for frame in kept])
        if not self.average:
            return images
        # Averaging copies a longer exposure, in which a camera adds up the light.
        averages = []
        for i in range(0, len(images), self.step):
            light = LIGHT[images[i : i + self.step]].mean(axis=0)
            averages.append((light ** (1 / 2.2)).round().astype(np.uint8))
        return np.stack(averages)


def load_recordings(
    instrument: Instrument, split: str, fps: int, average: bool = False
) -> list[Recording]:
    if fps < 1 or instrument.fps % fps:
        raise ValueError(f"Choose a frame rate that divides {instrument.fps}")
    folders = instrument.folders(split)
    if not folders:
        raise FileNotFoundError(f"There are no {split} recordings yet")
    missing = sum(not folder.exists() for folder in folders)
    if missing:
        raise FileNotFoundError(f"{missing} {split} recordings are missing. Run prepare first")
    return [
        Recording(
            folder.name,
            folder / "keys.mp4",
            read_hits(folder / "hits.csv"),
            np.array(frame_times(folder / "keys.mp4")),
            np.load(folder / "times.npy"),
            instrument,
            instrument.fps // fps,
            average,
        )
        for folder in folders
    ]


class Examples:
    """Random short parts of the training recordings, with the curves to predict."""

    def __init__(self, recordings: list[Recording], count: int, *seed: int) -> None:
        self.recordings, self.count, self.seed = recordings, count, seed
        lengths = np.array([len(recording.times) for recording in recordings])
        self.chances = lengths / lengths.sum()

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng((*self.seed, index))
        recording = self.recordings[rng.choice(len(self.recordings), p=self.chances)]
        length = EXAMPLE_S * recording.instrument.fps
        start = rng.integers(len(recording.times) - length + 1)
        times = recording.times[start : start + length] - recording.offset
        return recording.frames(start, start + length), *hits_to_curves(
            recording.hits, times, recording.instrument.keys
        )


class Parts:
    """One recording in order, in parts that overlap so no hit is cut off at an edge."""

    def __init__(self, recording: Recording, seconds: int | None = None) -> None:
        self.recording, fps = recording, recording.instrument.fps
        self.length = len(recording.times[: seconds and seconds * fps])
        self.size, self.context = PART_S * fps, CONTEXT_S * fps

    def __len__(self) -> int:
        return math.ceil(self.length / self.size)

    def __getitem__(self, index: int) -> tuple[np.ndarray, slice]:
        start, stop = index * self.size, min((index + 1) * self.size, self.length)
        first = max(0, start - self.context)
        last = min(len(self.recording.times), stop + self.context)
        return self.recording.frames(first, last), slice(start - first, stop - first)
