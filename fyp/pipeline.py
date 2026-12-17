import csv
from contextlib import closing
from itertools import batched, chain
from pathlib import Path

import av

from fyp.models.wilor import load_wilor
from fyp.video.frames import decode, video_output
from fyp.video.overlay import overlay_stream, render_frame

DEFAULT_BATCH_SIZE = 8


def process_video(
    video: Path, output: Path, batch_size: int = DEFAULT_BATCH_SIZE
) -> tuple[int, int]:
    """Return the number of frames with detections and the total frame count."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    with (
        video_output(video, output) as tmp,
        closing(decode(video)) as source,
        (tmp / "frames.csv").open("x", newline="") as manifest,
        (tmp / "landmarks.csv").open("x", newline="") as landmarks,
        av.open(str(tmp / "overlay.mp4"), "w") as overlay,
    ):
        frames = csv.writer(manifest)
        frames.writerow(["frame", "pts", "time_base", "hands"])
        joints = csv.writer(landmarks)
        joints.writerow(
            ["frame", "hand", "side", "confidence", "joint", "x_px", "y_px", "x", "y", "z"]
        )
        first, image = next(source)
        height, width = image.shape[:2]
        stream = overlay_stream(overlay, width, height, first.time_base)
        infer = load_wilor()
        count = detected = 0
        for batch in batched(chain([(first, image)], source), batch_size):
            images = [image for _, image in batch]
            if any(image.shape[:2] != (height, width) for image in images):
                raise ValueError("Video dimensions changed during playback")
            for (frame, image), hands in zip(batch, infer(images), strict=True):
                count += 1
                detected += bool(hands)
                frames.writerow([count, frame.pts, frame.time_base, len(hands)])
                for number, hand in enumerate(hands, 1):
                    prefix = [count, number, hand.side, hand.confidence]
                    for joint, (xy, xyz) in enumerate(zip(hand.xy, hand.xyz, strict=True)):
                        joints.writerow([*prefix, joint, *xy, *xyz])
                rendered = render_frame(frame, image, hands, first.pts)
                overlay.mux(stream.encode(rendered))
        overlay.mux(stream.encode())
    return detected, count
