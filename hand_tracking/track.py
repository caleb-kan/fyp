import csv
import math
from itertools import batched
from pathlib import Path

from hand_tracking.wilor import load_wilor
from shared.frames import display_image, frames_between
from shared.runs import video_run


def track_video(video: Path, output: Path, batch_size: int = 8) -> tuple[int, int]:
    """Save the joints of every hand. Return the number of frames with hands and of all frames."""
    with (
        video_run(video, output) as tmp,
        (tmp / "landmarks.csv").open("x", newline="") as file,
    ):
        joints = csv.writer(file)
        joints.writerow(["frame", "hand", "side", "confidence", "joint", "x_px", "y_px"])
        infer = load_wilor()
        count = detected = 0
        for batch in batched(frames_between(video, 0, math.inf), batch_size):
            for hands in infer([display_image(frame) for frame in batch]):
                count += 1
                detected += bool(hands)
                for number, hand in enumerate(hands, 1):
                    for joint, xy in enumerate(hand.xy):
                        joints.writerow([count, number, hand.side, hand.confidence, joint, *xy])
    return detected, count
