import argparse
import subprocess
from pathlib import Path

import av
import cv2

from hit_finding.effects import print_effects
from hit_finding.instrument import SPLITS
from hit_finding.pads import PADS, prepare_take
from hit_finding.pianovam import PIANO, prepare
from hit_finding.score import print_scores


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m hit_finding",
        description="Find hits on piano keys or finger pads in video, and compare them with MIDI.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download the public PianoVAM recordings")
    add = commands.add_parser("add", help="Prepare a synced take of the finger pads")
    add.add_argument("video", type=Path, help="Video in local/inputs/")
    add.add_argument("take", type=Path, help="Run directory from pad_hits sync")
    add.add_argument("split", choices=SPLITS, help="What to use the take for")
    find = commands.add_parser(
        "find", help="Train and find the test hits (needs an NVIDIA GPU)"
    )
    find.add_argument("output", type=Path, help="New run directory in local/runs/")
    find.add_argument("--pads", action="store_true", help="Use the pads and not the piano")
    find.add_argument("--fps", type=int, help="Frames per second to keep, all by default")
    # The motion detector would find hits too early in averaged frames.
    how = find.add_mutually_exclusive_group()
    how.add_argument(
        "--average", action="store_true", help="Average frames in place of skipping them"
    )
    how.add_argument(
        "--motion", action="store_true", help="Look only at motion, without training"
    )
    find.add_argument("--steps", type=int, default=8000, help="Training steps")
    find.add_argument("--seed", type=int, default=0, help="Change it to repeat the training")
    score = commands.add_parser("score", help="Compare the hits found with the MIDI")
    score.add_argument("runs", type=Path, nargs="+", help="Run directories in local/runs/")
    effects = commands.add_parser("effects", help="Compare soft, fast and repeated hits")
    effects.add_argument("runs", type=Path, nargs="+", help="Run directories in local/runs/")

    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare()
        elif args.command == "add":
            prepare_take(args.video, args.take, args.split)
        elif args.command == "score":
            print_scores(args.runs)
        elif args.command == "effects":
            print_effects(args.runs)
        else:
            # This needs PyTorch, which is only in the GPU environment.
            from hit_finding.train import find_hits

            instrument = PADS if args.pads else PIANO
            find_hits(
                args.output,
                instrument,
                instrument.fps if args.fps is None else args.fps,
                args.average,
                args.steps,
                args.seed,
                args.motion,
            )
    except (
        OSError,
        ValueError,
        RuntimeError,
        av.FFmpegError,
        cv2.error,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
