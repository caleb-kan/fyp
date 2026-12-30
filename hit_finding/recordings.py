import math
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np

from hand_tracking.video.frames import frame_times, frames_between
from hit_finding.curves import hits_to_curves
from hit_finding.pianovam import FPS, recording_folders
from pad_hits.hits import Hit, read_hits

EXAMPLE_S = 2
PART_S = 10
CONTEXT_S = 1


@dataclass
class Recording:
    """A video of the keyboard, with the notes from its MIDI."""

    name: str
    video: Path
    hits: list[Hit]
    shown: np.ndarray  # When the video shows each frame.
    times: np.ndarray  # When the camera took it.
    step: int  # A slower camera takes only one of every so many frames.
    offset: float = 0.0  # Seconds that the video is later than the MIDI.

    def frames(self, start: int, stop: int) -> np.ndarray:
        """Return the images that the camera would take in part of the video."""
        first, last = self.shown[start] - 0.001, self.shown[stop - 1] + 0.001
        # The cluster allows few threads, and more don't make these small videos any faster.
        frames = frames_between(self.video, first, last, threads=1)
        # Skipping frames copies a slower camera with the same exposure time.
        return np.stack([image[:, :, 0] for _, image in islice(frames, 0, None, self.step)])


def load_recordings(split: str, fps: int) -> list[Recording]:
    if fps < 1 or FPS % fps:
        raise ValueError(f"Choose a frame rate that divides {FPS}")
    folders = recording_folders(split)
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
            FPS // fps,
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
        length = EXAMPLE_S * FPS
        start = rng.integers(len(recording.times) - length + 1)
        times = recording.times[start : start + length] - recording.offset
        return recording.frames(start, start + length), *hits_to_curves(recording.hits, times)


class Parts:
    """One recording in order, in parts that overlap so no hit is cut off at an edge."""

    def __init__(self, recording: Recording, seconds: int | None = None) -> None:
        self.recording = recording
        limit = seconds and seconds * FPS
        self.length = len(recording.times[:limit])

    def __len__(self) -> int:
        return math.ceil(self.length / (PART_S * FPS))

    def __getitem__(self, index: int) -> tuple[np.ndarray, slice]:
        size, context = PART_S * FPS, CONTEXT_S * FPS
        start, stop = index * size, min((index + 1) * size, self.length)
        first, last = max(0, start - context), min(len(self.recording.times), stop + context)
        return self.recording.frames(first, last), slice(start - first, stop - first)
