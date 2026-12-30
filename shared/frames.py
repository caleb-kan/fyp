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


def checked_packets(
    source: av.container.InputContainer, stream: av.stream.Stream
) -> Iterator[av.Packet]:
    for packet in source.demux(stream):
        if packet.is_corrupt:
            raise ValueError("Corrupt video packet")
        yield packet


def _check_timing(frame: av.VideoFrame, previous: int | None, end: int) -> None:
    if frame.pts is None or not frame.time_base or frame.time_base <= 0:
        raise ValueError("Missing or invalid frame timing")
    if previous is not None:
        if frame.pts <= previous:
            raise ValueError("Presentation timestamps must increase strictly")
        if not frame.duration:
            frame.duration = frame.pts - previous
    # A MOV edit can shorten the final visible sample.
    if frame.pts < end < frame.pts + frame.duration:
        frame.duration = end - frame.pts


def decode(video: Path) -> Iterator[tuple[av.VideoFrame, np.ndarray]]:
    with check_media_errors(), av.open(str(video.absolute()), options=OPTIONS) as source:
        streams = [
            s
            for s in source.streams.video
            if not s.disposition & av.stream.Disposition.attached_pic
        ]
        if not streams:
            raise ValueError("No video stream found")
        stream = streams[0]
        end = (stream.start_time or 0) + (stream.duration or 0)
        previous = None
        count = 0
        frames = (f for packet in checked_packets(source, stream) for f in packet.decode())
        for frame in frames:
            if frame.is_corrupt:
                raise ValueError(f"Corrupt frame {count + 1}")
            _check_timing(frame, previous, end)
            previous = frame.pts
            count += 1
            yield frame, display_image(frame)

        if not count:
            raise ValueError("No video frames found")
        if "mov" in source.format.name.split(",") and count < stream.frames:
            # A trim can hide samples. Check the physical count without applying edits.
            with av.open(
                str(video.absolute()), options={**OPTIONS, "ignore_editlist": "1"}
            ) as raw:
                samples = checked_packets(raw, raw.streams[stream.index])
                packets = sum(bool(p.size) for p in samples)
            if packets < stream.frames:
                raise ValueError(
                    f"Incomplete MOV/MP4 video ({packets} of {stream.frames} packets)"
                )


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
        # A long video at 240 fps has gigabytes of packets, so don't keep them.
        return sorted(
            float(packet.pts * packet.time_base)
            for packet in checked_packets(source, stream)
            if packet.size and not packet.is_discard
        )
