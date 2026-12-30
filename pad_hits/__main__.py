import argparse
from pathlib import Path

import av
import cv2

from pad_hits.hits import split_take
from pad_hits.record import count_doubles, record_hits
from pad_hits.sync import sync_take


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pad_hits",
        description="Record finger pad hits and match them to a video.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="Record hits from the pads over MIDI")
    record.add_argument("output", type=Path, help="New run directory in local/runs/")
    record.add_argument("--device", default="", help="Part of the MIDI device's name")
    sync = commands.add_parser("sync", help="Convert recorded hits to video time")
    sync.add_argument("video", type=Path, help="Video in local/inputs/")
    sync.add_argument("recording", type=Path, help="Run directory from record")
    sync.add_argument("output", type=Path, help="New run directory in local/runs/")
    sync.add_argument(
        "--first-hit",
        type=float,
        required=True,
        help="Whole seconds that QuickTime Player shows when the first slow hit lands",
    )

    args = parser.parse_args()
    try:
        if args.command == "record":
            hits = record_hits(args.output, args.device)
            print(f"Saved {len(hits)} hits in {args.output}")
            print(f"Possible double triggers: {count_doubles(hits)}")
            split_take(hits)
        else:
            sync = sync_take(args.video, args.recording, args.output, args.first_hit)
            print(f"Sync error on {sync.checked} played hits:", end=" ")
            print(f"median {sync.median_error_ms:.1f} ms, worst {sync.worst_error_ms:.1f} ms")
            print(f"Video: {sync.fps:.1f} frames per second", end=", ")
            print(f"longest gap between frames {sync.longest_gap_ms:.1f} ms")
    except (OSError, ValueError, RuntimeError, av.FFmpegError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
