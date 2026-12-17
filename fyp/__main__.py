import argparse
import subprocess
import tarfile
from pathlib import Path

import av
import cv2

from fyp.models.assets import prepare_assets
from fyp.pipeline import DEFAULT_BATCH_SIZE, process_video
from fyp.video.frames import export_frames


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m fyp", description="Estimate hand poses in video."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Prepare local files and check MediaPipe")
    setup.add_argument("--wilor", action="store_true", help="Prepare WiLoR instead (2.6 GB)")
    frames = commands.add_parser(
        "frames", help="Export PNGs and timestamps for manual labeling"
    )
    video = commands.add_parser("video", help="Run WiLoR and save the overlay and hand poses")
    for command in (frames, video):
        command.add_argument("video", type=Path, help="Local video file")
        command.add_argument("output", type=Path, help="New run directory in local/runs/")
    video.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Frames per batch (default %(default)s)",
    )

    args = parser.parse_args()
    try:
        if args.command == "setup":
            prepare_assets(wilor=args.wilor)
        elif args.command == "frames":
            export_frames(args.video, args.output)
        else:
            detected, count = process_video(args.video, args.output, args.batch_size)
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
