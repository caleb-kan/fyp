import csv
import re
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from fyp import LOCAL


def _run_directory(output: Path) -> Path:
    runs = LOCAL / "runs"
    match = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", output.name)
    if output.absolute().parent != runs or not match:
        raise ValueError(
            "Use local/runs/<name>. Start with an ASCII letter or digit, "
            "then use letters, digits, periods, hyphens or underscores."
        )
    if LOCAL.is_symlink() or runs.is_symlink():
        raise ValueError("Expected local/ and local/runs/ to be real directories")
    return runs / match.group()


@contextmanager
def video_output(video: Path, output: Path) -> Iterator[Path]:
    if not video.is_file():
        raise ValueError(f"Expected a local video file, got {video}")
    output = _run_directory(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists at {output}")

    with TemporaryDirectory(dir=output.parent) as tmp:
        yield Path(tmp)
        # Reserve the name exclusively before publishing the completed directory.
        output.mkdir(mode=0o700)
        try:
            Path(tmp).replace(output)
        except OSError:
            output.rmdir()
            raise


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
    matrix = frame.side_data.get("DISPLAYMATRIX")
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
    options = {"protocol_whitelist": "file", "err_detect": "explode"}
    with check_media_errors(), av.open(str(video.absolute()), options=options) as source:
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
                str(video.absolute()), options={**options, "ignore_editlist": "1"}
            ) as raw:
                samples = checked_packets(raw, raw.streams[stream.index])
                packets = sum(bool(p.size) for p in samples)
            if packets < stream.frames:
                raise ValueError(
                    f"Incomplete MOV/MP4 video ({packets} of {stream.frames} packets)"
                )


def export_frames(video: Path, output: Path) -> None:
    with (
        video_output(video, output) as tmp,
        closing(decode(video)) as source,
        (tmp / "frames.csv").open("x", newline="") as manifest,
    ):
        writer = csv.writer(manifest)
        writer.writerow(["filename", "pts", "time_base"])
        for number, (frame, image) in enumerate(source, 1):
            filename = f"{number:08d}.png"
            if not cv2.imwrite(str(tmp / filename), image):
                raise OSError(f"Failed to write {filename}")
            writer.writerow([filename, frame.pts, frame.time_base])
