import csv
import random
from contextlib import closing
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from hand_tracking.runs import video_run
from hand_tracking.video.frames import decode

WINDOW = "Fingertip labels"
SAMPLES = 10
REPEATS = 3
SAVE, UNCLEAR, BACK, QUIT = " ubq"
VIEW = (1200, 800)
ZOOM_VIEW = 800

# WiLoR's index tip is MANO vertex 320, the farthest point along the finger.
TIP = "Click the very end of the index finger"
PROMPTS = {
    "mark_1": "Click the center of one mark",
    "mark_2": "Click the center of the other mark",
    "tip": TIP,
    "repeat": TIP,
}

Point = tuple[float, float]


def sample_frames(count: int, rng: random.Random) -> list[int]:
    """Pick one random frame from each tenth of the clip, in random order."""
    if count < SAMPLES:
        raise ValueError(f"Expected at least {SAMPLES} frames, got {count}")
    edges = [count * i // SAMPLES for i in range(SAMPLES + 1)]
    frames = [rng.randrange(start, stop) + 1 for start, stop in pairwise(edges)]
    rng.shuffle(frames)
    return frames


def _window_is_open() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:  # macOS raises once the user closes the window.
        return False


def _ask(view: np.ndarray, title: str, keys: str) -> Point | str:
    """Show an image until the user clicks it or presses one of the keys."""
    clicks = []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x + 0.5, y + 0.5))

    cv2.setMouseCallback(WINDOW, on_mouse)
    cv2.setWindowTitle(WINDOW, title)
    cv2.imshow(WINDOW, view)
    while not clicks:
        key = chr(cv2.waitKey(20) & 0xFF).lower()
        if key == QUIT or not _window_is_open():
            raise RuntimeError("Labeling stopped. No labels were saved.")
        if key in keys:
            return key
    return clicks[0]


def _refine(image: np.ndarray, point: np.ndarray) -> Point | str:
    """Magnify the area around a click and let the user adjust it."""
    height, width = image.shape[:2]
    side = min(max(height, width) // 12, height, width)
    corner = np.clip((point - side / 2).astype(int), 0, (width - side, height - side))
    left, top = corner
    zoom = ZOOM_VIEW / side
    crop = cv2.resize(
        image[top : top + side, left : left + side],
        (ZOOM_VIEW, ZOOM_VIEW),
        interpolation=cv2.INTER_CUBIC,
    )
    while True:
        view = crop.copy()
        x, y = ((point - corner) * zoom).astype(int).tolist()
        # Leave the center open so the cross never hides the fingertip.
        for start, stop in ((-40, -8), (8, 40)):
            cv2.line(view, (x + start, y), (x + stop, y), (255, 0, 255), 2)
            cv2.line(view, (x, y + start), (x, y + stop), (255, 0, 255), 2)
        title = "Click to adjust. Space = save, U = unclear, B = back, Q = quit"
        answer = _ask(view, title, SAVE + UNCLEAR + BACK)
        if answer == SAVE:
            return tuple(point.tolist())
        if isinstance(answer, str):
            return answer
        point = corner + np.array(answer) / zoom


def _locate(image: np.ndarray, prompt: str) -> Point | str:
    height, width = image.shape[:2]
    scale = min(VIEW[0] / width, VIEW[1] / height)
    overview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    title = f"{prompt}. U = unclear, B = back, Q = quit"
    while True:
        answer = _ask(overview, title, UNCLEAR + BACK)
        if isinstance(answer, str):
            return answer
        answer = _refine(image, np.array(answer) / scale)
        if answer != BACK:
            return answer


def _collect(
    targets: list[tuple[str, int]], images: dict[int, np.ndarray]
) -> list[Point | str]:
    answers = []
    while len(answers) < len(targets):
        target, number = targets[len(answers)]
        prompt = f"{len(answers) + 1}/{len(targets)}. {PROMPTS[target]}"
        answer = _locate(images[number], prompt)
        if answer == BACK:
            del answers[-1:]
        else:
            answers.append(answer)
    return answers


def label_video(video: Path, output: Path, taps: int) -> None:
    """Label the index fingertip by hand without showing any predictions."""
    if taps < 0:
        raise ValueError("The number of taps cannot be negative")
    with video_run(video, output) as tmp:
        with closing(decode(video)) as source:
            count = sum(1 for _ in source)
        # Seed with the name so that labeling a clip again shows the same frames.
        tips = sample_frames(count, random.Random(video.name))
        with closing(decode(video)) as source:
            images = {n: image for n, (_, image) in enumerate(source, 1) if n in {1, *tips}}
        targets = [
            ("mark_1", 1),
            ("mark_2", 1),
            *(("tip", number) for number in tips),
            *(("repeat", number) for number in tips[:REPEATS]),
        ]
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        try:
            answers = _collect(targets, images)
        finally:
            cv2.destroyAllWindows()

        with (tmp / "labels.csv").open("x", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["target", "frame", "taps", "x_px", "y_px"])
            for (target, number), answer in zip(targets, answers, strict=True):
                # Count from the center of the first pixel, as WiLoR and OpenCV do.
                xy = ["", ""] if answer == UNCLEAR else [round(v - 0.5, 2) for v in answer]
                writer.writerow([target, number, taps, *xy])
        for number in tips:
            filename = f"{number:08d}.png"
            if not cv2.imwrite(str(tmp / filename), images[number]):
                raise OSError(f"Failed to write {filename}")
