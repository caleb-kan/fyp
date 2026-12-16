import argparse
import csv
import json
import subprocess
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory


def run_media_tool(command: list[str | Path], cwd: str | None = None) -> bytes:
    result = subprocess.run(command, cwd=cwd, check=False, capture_output=True)
    # Both tools can report a truncated video at error level and still exit successfully.
    if result.stderr or result.returncode:
        raise ValueError(
            result.stderr.decode(errors="replace").strip() or f"{command[0]} failed"
        )
    return result.stdout


def read_frame_times(source: list[str | Path]) -> tuple[list[int], str]:
    options = [*source, "-select_streams", "V:0", "-count_packets", "-show_entries"]
    entries = "frame=pts:stream=time_base,nb_frames,nb_read_packets:format=format_name"
    video = json.loads(run_media_tool(["ffprobe", *options, entries, "-of", "json"]))
    if not video.get("frames"):
        raise ValueError("No video frames found")

    stream = video["streams"][0]
    declared = int(stream.get("nb_frames", 0))
    packets = int(stream.get("nb_read_packets", 0))
    if "mov" in video["format"]["format_name"].split(",") and packets < declared:
        # A trim can hide intact packets. Ignore edits only for the physical count.
        fields = ["stream=nb_read_packets", "-of", "csv=p=0"]
        packets = int(run_media_tool(["ffprobe", "-ignore_editlist", "1", *options, *fields]))
        if packets < declared:
            raise ValueError(f"Incomplete MOV/MP4 video ({packets} of {declared} packets)")

    time_base = stream["time_base"]
    if Fraction(time_base) <= 0:
        raise ValueError("Invalid video time base")
    timestamps = [frame.get("pts") for frame in video["frames"]]
    if any(not isinstance(pts, int) for pts in timestamps):
        raise ValueError("Every frame needs an integer presentation timestamp")
    if any(a >= b for a, b in pairwise(timestamps)):
        raise ValueError("Presentation timestamps must increase strictly")
    return timestamps, time_base


def export_frames(video: Path, output: Path) -> None:
    if not video.is_file():
        raise ValueError(f"Expected a local video file, got {video}")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists at {output}")

    source = ["-v", "error", "-protocol_whitelist", "file", "-i", video.absolute()]
    timestamps, time_base = read_frame_times(source)
    with TemporaryDirectory(dir=output.parent) as tmp:
        options = ["-map", "0:V:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24"]
        run_media_tool(
            ["ffmpeg", "-nostdin", "-xerror", *source, *options, "%08d.png"], cwd=tmp
        )
        images = sorted(Path(tmp).glob("*.png"))
        if len(images) != len(timestamps):
            raise ValueError("The PNG count differs from the source frame count")
        with (Path(tmp) / "frames.csv").open("x", newline="") as manifest:
            writer = csv.writer(manifest)
            writer.writerow(["filename", "pts", "time_base"])
            for image, pts in zip(images, timestamps, strict=True):
                writer.writerow([image.name, pts, time_base])

        # Reserve the name exclusively before publishing the completed directory.
        output.mkdir(mode=0o700)
        Path(tmp).replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export RGB PNGs and source frame timestamps.")
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the PNGs and frames.csv")
    args = parser.parse_args()
    try:
        export_frames(args.video, args.output)
    except (OSError, ValueError, ZeroDivisionError) as error:
        parser.error(str(error))
