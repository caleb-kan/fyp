import argparse
import subprocess
from pathlib import Path

import av

from hit_finding.effects import print_effects
from hit_finding.pianovam import prepare
from hit_finding.score import print_scores


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m hit_finding",
        description="Find piano notes in video of the keyboard, and compare them with MIDI.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download the public PianoVAM recordings")
    find = commands.add_parser("find", help="Train a network, then find the test notes")
    find.add_argument("output", type=Path, help="New run directory in local/runs/")
    find.add_argument("--fps", type=int, default=60, help="Images per second to keep")
    find.add_argument("--steps", type=int, default=8000, help="Training steps")
    find.add_argument("--seed", type=int, default=0, help="Change it to repeat the training")
    score = commands.add_parser("score", help="Compare the notes found with the MIDI")
    score.add_argument("runs", type=Path, nargs="+", help="Run directories in local/runs/")
    effects = commands.add_parser("effects", help="Compare soft, fast and repeated notes")
    effects.add_argument("runs", type=Path, nargs="+", help="Run directories in local/runs/")

    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare()
        elif args.command == "score":
            print_scores(args.runs)
        elif args.command == "effects":
            print_effects(args.runs)
        else:
            # This needs PyTorch, which is only in the GPU environment.
            from hit_finding.train import find_hits

            find_hits(args.output, args.fps, args.steps, args.seed)
    except (
        OSError,
        ValueError,
        RuntimeError,
        av.FFmpegError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
