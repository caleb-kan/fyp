"""Get piano videos with MIDI from PianoVAM (Kim et al., ISMIR 2025).

Paper: https://arxiv.org/abs/2509.08800. License: CC BY-NC 4.0.
"""

import csv
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hit_finding.instrument import SPLITS, Instrument
from hit_finding.keyboard import HEIGHT, KEYS, KEYS_HEIGHT, WIDTH, key_center
from pad_hits.hits import Hit, write_hits
from shared import LOCAL
from shared.frames import display_image, frame_times, frames_between

FOLDER = LOCAL / "pianovam"
URL = (
    "https://huggingface.co/datasets/PianoVAM/PianoVAM_v1/resolve/"
    "bf69587774aa67d034664eed8f27fde33d7943ac"
)
LEFT_OUT = (
    "2024-09",  # These videos show every image twice, so they only have 30 per second.
    "2024-03-18_04-15-06",  # After 20 minutes, the video suddenly falls 65 ms further behind.
)
FPS = 60


def download(name: str, folder: Path) -> Path:
    path = folder / Path(name).name
    options = ["-q", "-fsSL", "--proto", "=https", "--retry", "5"]
    subprocess.run(["curl", *options, "-o", path, f"{URL}/{name}"], check=True)
    return path


def keyboard_corners(recording: dict) -> list[list[float]]:
    """Return the corners of the keyboard in the video, clockwise from the top left."""
    corners = ("Point_LT", "Point_RT", "Point_RB", "Point_LB")
    return [[float(value) for value in recording[name].split(",")] for name in corners]


def crop_filter(recording: dict) -> str:
    """Cut out the keyboard and the space just below it."""
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = keyboard_corners(recording)
    left, right = (x1 + x4) / 2, (x2 + x3) / 2
    top, bottom = (y1 + y2) / 2, (y3 + y4) / 2
    width, height = round(right - left), round((bottom - top) * HEIGHT / KEYS_HEIGHT)
    return (
        f"crop={width}:{height}:{round(left)}:{round(top)}:exact=1,"
        f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray,format=yuv420p"
    )


def camera_times(video: Path) -> np.ndarray:
    """Estimate when the camera took each frame, up to a constant delay.

    The camera took about 59.94 images per second, but the file has 60. So every 17 seconds the
    images fall a whole frame behind, and then slowly catch up. Many repeat while that happens.
    """
    changes, last = [], None
    for frame in frames_between(video, 0, math.inf, threads=1):
        image = display_image(frame)[:, :, 0].astype(np.int16)
        if last is not None:
            changes.append((np.abs(image - last) > 6).mean())
        last = image
    changes = np.array(changes)
    # A frame repeats the one before it if nothing changes while the hands are moving.
    moving = np.minimum(changes[:-2], changes[2:]) > 0.004
    repeats = np.flatnonzero(moving & (changes[1:-1] < 0.0008)) + 2
    # Find how many frames pass between those moments, from where the repeats line up best.
    periods = np.arange(995, 999, 0.05)
    alignment = np.exp(2j * np.pi * repeats / periods[:, None]).sum(1) / max(len(repeats), 1)
    best = np.abs(alignment).argmax()
    if abs(alignment[best]) < 0.8:
        raise ValueError(f"The repeated images in {video} aren't about 17 seconds apart")
    shown = np.array(frame_times(video))
    cycles = np.arange(len(shown)) / periods[best] - np.angle(alignment[best]) / (2 * np.pi)
    place = (cycles + 0.5) % 1 - 0.5
    # New and old images mix for about a tenth of a cycle on both sides, so change gradually.
    late = 0.5 * np.clip(place / 0.1, -1, 1) - place
    return shown - late / FPS


def read_notes(path: Path) -> list[Hit]:
    with path.open(newline="") as file:
        file.readline()  # The header starts with "# onset".
        rows = csv.reader(file, delimiter="\t")
        return sorted(Hit(float(row[0]), int(row[3]), int(row[4])) for row in rows)


def _folder(recording: dict) -> Path:
    return FOLDER / recording["split"] / recording["record_time"]


def metadata() -> list[dict]:
    return list(json.loads((FOLDER / "metadata.json").read_text()).values())


def _recordings(split: str) -> list[dict]:
    return [
        recording
        for recording in metadata()
        if recording["split"] == split and not recording["record_time"].startswith(LEFT_OUT)
    ]


def recording_folders(split: str) -> list[Path]:
    return [_folder(recording) for recording in _recordings(split)]


PIANO = Instrument(
    {key: key_center(key) for key in KEYS},
    WIDTH,
    HEIGHT,
    fps=FPS,
    synced=False,
    folders=recording_folders,
)


def _prepare(recording: dict) -> None:
    name = recording["record_time"]
    output = _folder(recording)
    if output.exists():
        return
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=FOLDER) as tmp:
        source = download(f"Video/{name}.mp4", Path(tmp))
        take = Path(tmp) / "take"
        take.mkdir()
        write_hits(take / "hits.csv", read_notes(download(f"TSV/{name}.tsv", Path(tmp))))
        # Keyframes every half second make it quick to read a short part later.
        encode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-g", "30"]
        crop = ["-an", "-vf", crop_filter(recording), "-fps_mode", "passthrough"]
        # FFmpeg would otherwise start hundreds of threads on a large cluster machine.
        threads = ["-threads", "8", "-filter_threads", "1"]
        command = ["ffmpeg", "-v", "error", *threads, "-i", source, *crop, *encode]
        video = take / "keys.mp4"
        subprocess.run([*command, "-threads", "8", video], check=True)
        before, after = frame_times(source), frame_times(video)
        if len(before) != len(after) or np.abs(np.subtract(before, after)).max() > 0.001:
            raise ValueError(f"The frame times of {name} changed when it was cropped")
        np.save(take / "times.npy", camera_times(video))
        take.replace(output)
    print(f"Prepared {name}", flush=True)


def prepare() -> None:
    """Download each recording once and keep only its keyboard and notes."""
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    download("metadata.json", FOLDER)
    # The other splits include recordings whose video and MIDI the authors had to realign.
    for split in SPLITS:
        for recording in _recordings(split):
            _prepare(recording)
