import argparse
import subprocess
import tarfile
from pathlib import Path

import av
import cv2

from hand_tracking.track import track_video


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m hand_tracking",
        description="Track hands in video with WiLoR, and check it on labeled piano notes.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Make a video of the labeled piano notes")
    track = commands.add_parser("track", help="Track the hands (needs an NVIDIA GPU)")
    track.add_argument("video", type=Path, help="Video in local/inputs/")
    track.add_argument("output", type=Path, help="New run directory in local/runs/")
    check = commands.add_parser("check", help="Compare the fingertips with the piano keys")
    check.add_argument("run", type=Path, help="Tracked video of the labeled piano notes")

    args = parser.parse_args()
    # The cluster only gets the code for tracking, so import the rest where it's needed.
    try:
        if args.command == "prepare":
            from hand_tracking.piano import VIDEO, prepare_piano

            print(f"Saved {prepare_piano()} notes in {VIDEO}")
        elif args.command == "check":
            from hand_tracking.piano import check_piano

            summary = check_piano(args.run)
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
