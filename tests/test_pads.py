import shutil
import subprocess
import unittest
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from hit_finding import pads
from hit_finding.pads import CENTERS, CORNERS, PADS, prepare_take
from hit_finding.recordings import load_recordings
from pad_hits.hits import Hit, write_hits
from shared.runs import checksum
from shared.window import ask

# A camera that looks at the pads from one side, so they don't form a square.
VIEW = cv2.getPerspectiveTransform(
    np.float32([CENTERS[pad] for pad in CORNERS]),
    np.float32([[60, 200], [250, 190], [210, 60], [90, 50]]),
)


def seen(pad):
    return cv2.perspectiveTransform(np.float32([[CENTERS[pad]]]), VIEW)[0, 0]


class PadsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve() / "local"
        self.enterContext(patch("shared.runs.LOCAL", root))
        self.enterContext(patch.object(pads, "FOLDER", root / "pads"))
        for name in ("namedWindow", "destroyAllWindows"):
            self.enterContext(patch.object(cv2, name))
        clicks = cycle([seen(pad) for pad in CORNERS])
        self.enterContext(patch.object(pads, "click", side_effect=clicks))
        self.ask = self.enterContext(patch.object(pads, "ask"))
        self.video, self.take = root / "inputs" / "take.mov", root / "runs" / "take"
        self.video.parent.mkdir(parents=True)
        self.take.mkdir(parents=True)

    def film(self, hits, fps=240, edit="null"):
        """Film pads that turn white for 50 ms when they're hit."""
        # The first slow hit can be missing from the video, because four of the five are enough.
        slow = [Hit(second, 36, 100) for second in (-0.1, 0.4, 1.1, 1.6, 2.1)]
        end = [hit._replace(time_s=hit.time_s + 6.5) for hit in slow]
        hits = [*slow, *hits, *end]
        boxes = []
        for hit in hits:
            x, y = seen(hit.pad).round().astype(int) - 6
            when = f"between(t,{hit.time_s},{hit.time_s + 0.05})"
            boxes.append(f"drawbox={x}:{y}:13:13:white:fill:enable='{when}'")
        # At the end of the take, another pad stays white.
        x, y = seen(51).round().astype(int) - 6
        boxes.append(f"drawbox={x}:{y}:13:13:white:fill:enable='gt(t,6)'")
        graph = ",".join([f"color=black:s=320x240:r={fps}:d=9", *boxes, edit])
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", graph, "-qp", "1"]
            + ["-fps_mode", "passthrough", self.video],
            check=True,
        )
        write_hits(self.take / "hits.csv", hits)
        (self.take / "source.sha256").write_text(f"{checksum(self.video)}  take.mov\n")

    def test_every_pad_lands_on_its_center(self):
        hits = [Hit(3 + 0.1 * number, pad, 64) for number, pad in enumerate(CENTERS)]
        hits.append(Hit(4.64, 51, 64))  # A quick repeat of the last pad.
        self.film(hits)
        # An unfinished take from a closed terminal and a file from Finder don't count.
        shutil.copytree(self.take, pads.FOLDER / "tmp1" / "take")
        (pads.FOLDER / "train").mkdir()
        (pads.FOLDER / "train" / ".DS_Store").touch()

        with patch("builtins.print") as say:
            prepare_take(self.video, self.take, "train")

        say.assert_called_once_with("Added 17 hits, 1 of them quick repeats")
        view, title, _ = self.ask.call_args.args
        self.assertIn("finger on 36", title)
        # The numbers on the pads are green, so only the light shows up in red.
        red = cv2.resize(view, (2 * PADS.width, PADS.height))[:, :, 2] > 40
        lit = [
            [
                pad
                for pad, (x, y) in CENTERS.items()
                if picture[y - 8 : y + 8, x - 8 : x + 8].any()
            ]
            for picture in np.hsplit(red, 2)
        ]
        self.assertEqual(lit, [[36], [36, 51]])
        (recording,) = load_recordings(PADS, "train", 240)
        self.assertEqual(recording.hits, hits)
        self.assertAlmostEqual(recording.times[0], 2.55, delta=1 / 240)
        self.assertAlmostEqual(recording.times[-1], 5.52, delta=1 / 240)
        frames = recording.frames(0, len(recording.times))
        for hit in hits:
            x, y = CENTERS[hit.pad]
            near = np.abs(recording.times - hit.time_s) < 0.08
            light = near & (frames[:, y, x] > 128)
            first, last = recording.times[light][[0, -1]]
            self.assertAlmostEqual(first, hit.time_s, delta=1 / 240)
            self.assertAlmostEqual(last, hit.time_s + 0.05, delta=1 / 240)
        (slower,) = load_recordings(PADS, "train", 60)
        np.testing.assert_array_equal(slower.frames(4, 12), frames[4:12:4])
        (blurred,) = load_recordings(PADS, "train", 60, average=True)
        # White for half of the exposure is half of the light, which looks brighter than half.
        x, y = CENTERS[36]
        light = blurred.frames(0, len(frames))[:-1, y, x]
        white = (frames[: 4 * len(light), y, x].reshape(-1, 4) > 128).mean(1)
        self.assertGreater(len(set(white)), 2)
        np.testing.assert_allclose(light, 255 * white ** (1 / 2.2), atol=12)
        with self.assertRaisesRegex(FileNotFoundError, "no valid recordings"):
            load_recordings(PADS, "valid", 240)
        renamed = self.video.rename(self.video.with_name("renamed.mov"))
        (self.take / "source.sha256").write_text(f"{checksum(renamed)}  renamed.mov\n")
        take = self.take.rename(self.take.with_name("renamed"))
        with self.assertRaisesRegex(FileExistsError, "already has this take or video"):
            prepare_take(renamed, take, "test")
        with renamed.open("ab") as file:
            file.write(b"0")
        take = take.rename(self.take)
        (take / "source.sha256").write_text(f"{checksum(renamed)}  renamed.mov\n")
        with self.assertRaisesRegex(FileExistsError, "already has this take or video"):
            prepare_take(renamed, take, "test")

    def test_rejects_other_videos_pads_and_frame_rates(self):
        self.film([Hit(3, 36, 64), Hit(4, 37, 64)], fps=120)
        with self.assertRaisesRegex(
            ValueError, "Expected 240 frames per second, but they are between 8.3 and 8.3 ms"
        ):
            prepare_take(self.video, self.take, "train")
        (self.take / "hits.csv").unlink()
        # Two frames in a row are missing.
        self.film([Hit(3, 36, 64), Hit(4, 37, 64)], edit="select='not(between(n,840,841))'")
        with self.assertRaisesRegex(ValueError, "between 4.2 and 12.5 ms"):
            prepare_take(self.video, self.take, "train")
        hits = self.take / "hits.csv"
        hits.write_text(hits.read_text().replace(",37,", ",60,"))
        with self.assertRaisesRegex(ValueError, "Expected pads 36 to 51, got .60."):
            prepare_take(self.video, self.take, "train")
        (self.take / "source.sha256").write_text("0  other.mov\n")
        with self.assertRaisesRegex(ValueError, "take doesn't come from take.mov"):
            prepare_take(self.video, self.take, "train")
        self.assertEqual(list(pads.FOLDER.glob("*/*")), [])

    def test_a_click_does_not_replace_a_key(self):
        with patch("shared.window.cv2") as window:
            window.getWindowProperty.return_value = 1

            def click_then_press_space(_):
                window.setMouseCallback.call_args.args[1](window.EVENT_LBUTTONDOWN, 5, 5)
                return ord(" ") if window.waitKey.call_count > 1 else 255

            window.waitKey.side_effect = click_then_press_space
            self.assertEqual(ask(None, "Is this right?", " "), " ")
            self.assertEqual(ask(None, "Click the pad", ""), (5.5, 5.5))
