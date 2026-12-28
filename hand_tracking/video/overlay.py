from fractions import Fraction

import av
import cv2
import numpy as np

from hand_tracking.models.wilor import Hand

FINGERTIPS = (4, 8, 12, 16, 20)
INDEX_TIP = 8


def draw_hand(image: np.ndarray, hand: Hand) -> None:
    points = np.rint(hand.xy).astype(np.int32)
    color = (255, 210, 50) if hand.side == "left" else (70, 240, 120)
    width = max(2, round(min(image.shape[:2]) / 320))
    for tip in FINGERTIPS:
        finger = points[[0, tip - 3, tip - 2, tip - 1, tip]]
        cv2.polylines(image, [finger], False, color, width, cv2.LINE_AA)
        center = tuple(points[tip])
        fill = (0, 215, 255) if tip == INDEX_TIP else color
        cv2.circle(image, center, 2 * width + 1, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(image, center, 2 * width, fill, -1, cv2.LINE_AA)


def overlay_stream(
    overlay: av.container.OutputContainer, width: int, height: int, time_base: Fraction
) -> av.VideoStream:
    stream = overlay.add_stream("libx264", options={"preset": "veryfast", "crf": "18"})
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p" if width % 2 == height % 2 == 0 else "yuv444p"
    # The last sample has no following timestamp to set its duration.
    stream.time_base = stream.codec_context.time_base = time_base
    stream.codec_context.flags |= av.codec.context.Flags.frame_duration
    stream.codec_context.max_b_frames = 0
    return stream


def render_frame(
    frame: av.VideoFrame, image: np.ndarray, hands: list[Hand], start_pts: int
) -> av.VideoFrame:
    for hand in hands:
        draw_hand(image, hand)
    rendered = av.VideoFrame.from_numpy_buffer(image, format="bgr24")
    rendered.pts = frame.pts - start_pts
    rendered.time_base = frame.time_base
    rendered.duration = frame.duration
    return rendered
