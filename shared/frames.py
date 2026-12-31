from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import av
import numpy as np
from av.sidedata.sidedata import SideDataContainer

OPTIONS = {"protocol_whitelist": "file", "err_detect": "explode"}


@contextmanager
def check_media_errors() -> Iterator[None]:
    # FFmpeg can report a truncated file as normal end of stream plus an error log.
    level = av.logging.get_level()
    av.logging.set_level(av.logging.ERROR)
    try:
        before, _ = av.logging.get_last_error()
        yield
        after, error = av.logging.get_last_error()
        if after != before:
            raise ValueError(error[2].strip())
    finally:
        av.logging.set_level(level)


def display_image(frame: av.VideoFrame) -> np.ndarray:
    # PyAV 16 can skip the source color matrix if the destination is implicit.
    image = frame.to_ndarray(
        format="bgr24",
        dst_colorspace=0,  # AVCOL_SPC_RGB
        src_color_range=frame.color_range,
        dst_color_range="JPEG",
    )
    # The frame would keep frame.side_data, which points back at it, so neither is freed at once.
    matrix = SideDataContainer(frame).get("DISPLAYMATRIX")
    if matrix is None:
        return image
    if frame.rotation % 90:
        raise ValueError("Expected a rotation in multiples of 90 degrees")
    # The rotation alone loses reflections in front-facing phone footage.
    a, b, _, c, d, *_ = np.frombuffer(matrix, dtype=np.int32).tolist()
    if a * d < b * c:
        image = image[::-1]
    return np.ascontiguousarray(np.rot90(image, frame.rotation // 90))


def frames_between(
    video: Path, start: float, stop: float, threads: int = 0
) -> Iterator[av.VideoFrame]:
    """Yield the frames in part of a video, which goes from start to stop in seconds.

    With 0 threads, FFmpeg chooses how many to use.
    """
    with check_media_errors(), av.open(str(video.absolute()), options=OPTIONS) as source:
        stream = source.streams.video[0]
        stream.codec_context.thread_count = threads
        source.seek(round(max(start, 0) / stream.time_base), stream=stream)
        for frame in source.decode(stream):
            if frame.time >= stop:
                return
            if frame.time >= start:
                yield frame


def frame_times(video: Path) -> list[float]:
    """Read when each frame is shown, in seconds, without decoding the images."""
    with check_media_errors(), av.open(str(video.absolute()), options=OPTIONS) as source:
        stream = source.streams.video[0]
        times = []
        # A long video at 240 fps has gigabytes of packets, so don't keep them.
        for packet in source.demux(stream):
            if packet.is_corrupt:
                raise ValueError("Corrupt video packet")
            if packet.size and not packet.is_discard:
                times.append(float(packet.pts * packet.time_base))
        return sorted(times)
