import csv
import json
import math
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hand_tracking.piano import check_piano, prepare_piano
from hand_tracking.runs import checksum
from hand_tracking.video.frames import frames_between
from hit_finding import pianovam

HEADER = "onset\tkey_offset\tframe_offset\tnote\tvelocity\thand\tfinger\n"


class PianoTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        local = self.root / "local"
        self.runs = local / "runs"
        self.runs.mkdir(parents=True)
        self.video = local / "inputs" / "piano-fingers.mp4"
        self.source = self.root / "source"
        for name, value in {
            "hand_tracking.runs.LOCAL": local,
            "hand_tracking.piano.FOLDER": local / "pianovam",
            "hit_finding.pianovam.FOLDER": local / "pianovam",
            "hand_tracking.piano.VIDEO": self.video,
            "hand_tracking.piano.URL": self.source,
            "hand_tracking.piano.LABELED": ("slow", "fast"),
            "hand_tracking.piano.download": lambda name, folder: Path(
                shutil.copy(self.source / name, folder)
            ),
        }.items():
            self.enterContext(patch(name, value))
        # The third note starts exactly halfway between two frames, and must only be counted once.
        self.notes = {
            "slow": [(0.5, 60, "L", 1), (0.505, 64, "R", 2), (2.025, 61, "L", 5)],
            "fast": [(0.5 + number / 10, 72, "R", 3) for number in range(10)],
        }
        (self.source / "Video").mkdir(parents=True)
        (self.source / "Fingering_GT").mkdir()
        pieces = {}
        for left, (name, notes) in zip((100, 160), self.notes.items(), strict=True):
            # The labels don't have to be in order.
            rows = [
                f"{t}\t{t}\t{t}\t{key}\t64\t{hand}\t{f}\n" for t, key, hand, f in notes[::-1]
            ]
            (self.source / "Fingering_GT" / f"{name}.tsv").write_text(HEADER + "".join(rows))
            corners = {"Point_LT": f"{left}, 200", "Point_RT": f"{left + 1560}, 200"}
            # The camera isn't straight, so at the fingertips the keys are 30 px further right.
            corners |= {"Point_RB": f"{left + 1600}, 400", "Point_LB": f"{left + 40}, 400"}
            pieces[name] = {"record_time": name, "split": "train", **corners}
        (self.source / "metadata.json").write_text(json.dumps(pieces))
        # Brightness rises by 4 with every frame. Scaling up a small video is much faster.
        light = "color=s=16x8:r=60:d=3.5,format=gray,geq=lum='40+4*mod(N,50)'"
        light += ",scale=1920:1080:flags=neighbor"
        command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", light, "-qp", "0"]
        subprocess.run([*command, self.source / "Video" / "slow.mp4"], check=True)
        shutil.copy(self.source / "Video" / "slow.mp4", self.source / "Video" / "fast.mp4")

    def track(self, tips):
        """Save hands as WiLoR would, from the finger and the place of its tip."""
        run = self.runs / "piano-fingers"
        run.mkdir()
        (run / "source.sha256").write_text(f"{checksum(self.video)}  piano-fingers.mp4\n")
        with (run / "landmarks.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["frame", "hand", "side", "confidence", "joint", "x_px", "y_px"])
            for frame, side, finger, confidence, x in tips:
                for joint in range(21):
                    # Every other joint is far away.
                    place = x if joint == 4 * finger else 0
                    writer.writerow([frame, 1, side, confidence, joint, place, 350])
        return run

    def test_keeps_the_frame_where_each_note_starts(self):
        onsets = [onset for notes in self.notes.values() for onset, *_ in notes]
        self.assertEqual(prepare_piano(), len(onsets))
        frames = [int(image[0, 0, 0]) for _, image in frames_between(self.video, 0, 99)]
        # The first two notes are 5 ms apart, so they share a frame.
        self.assertEqual(len(frames), len(onsets) - 1)
        for onset, value in zip(onsets[1:], frames, strict=True):
            # Converting the colors to save the video makes it darker by 3 or 4.
            frame = math.floor(onset * 60 + 0.5)
            self.assertAlmostEqual(value + 3.5, 40 + 4 * (frame % 50), delta=1.5)
        with (pianovam.FOLDER / "fingers.csv").open(newline="") as file:
            rows = list(csv.reader(file))[1:]
        self.assertEqual(rows[1], ["1", "slow", "0.505", "64", "right", "2"])
        self.assertEqual(rows[-1], ["12", "fast", "1.4", "72", "right", "3"])

    def test_needs_the_whole_video(self):
        with (self.source / "Fingering_GT" / "fast.tsv").open("a") as file:
            file.write("9\t9\t9\t72\t64\tR\t3\n")
        with self.assertRaisesRegex(ValueError, "fast ends before its last labeled note"):
            prepare_piano()
        self.assertFalse(self.video.exists())

    def test_measures_known_errors(self):
        prepare_piano()
        # Each white key is 30 px wide. Keys 60, 61, 64 and 72 are centered on these places.
        c4, c4_sharp, e4 = (130 + 30 * place for place in (23.5, 24, 25.5))
        c5 = 190 + 30 * 30.5
        tips = [(1, "left", 1, 0.9, c4 + 6), (1, "right", 2, 0.9, e4 - 13.5)]
        # The less confident hand is exactly right and must be ignored.
        tips += [(2, "left", 5, 0.8, c4_sharp + 16.5), (2, "left", 5, 0.4, c4_sharp)]
        tips += [(frame, "right", 3, 0.9, c5 + 4 * (frame - 2)) for frame in range(3, 10)]
        # Calling a right hand a left hand counts as missing it.
        tips += [(frame, "left", 3, 0.9, c5) for frame in range(10, 13)]
        run = self.track(tips)
        rows = [list(row.values()) for row in check_piano(run)]
        expected = [["slow", 0.7, 3, 0, 0.45, 0.67], ["fast", 10, 10, 3, 0.73, 0.3]]
        self.assertEqual(rows, [*expected, ["all", "", 13, 3, 0.55, 0.38]])

        self.video.write_bytes(b"another video")
        with self.assertRaisesRegex(ValueError, "doesn't come from"):
            check_piano(run)
