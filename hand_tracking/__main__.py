import argparse
import subprocess
import tarfile
from pathlib import Path

import av
import cv2

from hand_tracking.evaluate import evaluate
from hand_tracking.label import label_video
from hand_tracking.track import track_video


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m hand_tracking",
        description="Measure how well WiLoR tracks a fingertip in video.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    label = commands.add_parser("label", help="Click the fingertip in 10 frames of a clip")
    track = commands.add_parser("track", help="Track the hand with WiLoR (needs an NVIDIA GPU)")
    compare = commands.add_parser("evaluate", help="Compare the labels with the predictions")
    for command in (label, track):
        command.add_argument("video", type=Path, help="Video in local/inputs/")
    for command in (label, track, compare):
        command.add_argument("output", type=Path, help="New run directory in local/runs/")
    label.add_argument(
        "--taps", type=int, required=True, help="Taps you counted while watching the clip"
    )
    compare.add_argument("clips", nargs="+", help="Clip names, such as slow-1 fast-1")

    args = parser.parse_args()
    try:
        if args.command == "label":
            label_video(args.video, args.output, args.taps)
        elif args.command == "evaluate":
            summary = evaluate(args.clips, args.output)
            print(*summary[0], sep=" | ")
            for row in summary:
                print(*row.values(), sep=" | ")
        else:
            detected, count = track_video(args.video, args.output)
            print(f"Detected hands in {detected} of {count} frames. Results in {args.output}")
    except (
        OSError,
        ValueError,
        RuntimeError,
        av.FFmpegError,
        cv2.error,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
