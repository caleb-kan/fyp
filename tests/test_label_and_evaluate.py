import csv
import io
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from hand_tracking.__main__ import main
from hand_tracking.evaluate import evaluate
from hand_tracking.label import label_video
from hand_tracking.models.wilor import Hand
from hand_tracking.track import track_video

FRAMES = 40
RED, BLUE = (41.5, 201.5), (241.5, 201.5)


def dot(frame):
    """The center of the moving white dot, which covers four pixels each way."""
    return 11.5 + 6 * frame, 21.5 + 4 * frame


def hand(index_tip, confidence):
    xy = np.tile([300.0, 20.0], (21, 1))
    xy[8] = index_tip
    return Hand("right", confidence, xy)


class Window:
    """Stand in for the OpenCV window and a user who follows the prompts.

    The user clicks the red and blue marks, then the white dot in each frame.
    The three repeated clicks can miss the dot by a chosen number of pixels.
    """

    def __init__(self, test, *, keys=(), misses=(0, 0, 0)):
        self.keys = list(keys)
        self.misses = dict(zip(("13/15", "14/15", "15/15"), misses, strict=True))
        self.shown = 0
        self.open = True
        for name in ("namedWindow", "destroyAllWindows"):
            test.enterContext(patch.object(cv2, name))
        for name in (
            "imshow",
            "setMouseCallback",
            "setWindowTitle",
            "getWindowProperty",
            "waitKey",
        ):
            test.enterContext(patch.object(cv2, name, getattr(self, name)))

    def setWindowTitle(self, _, title):
        for prompt, color in (("one mark", "red"), ("other mark", "blue"), ("finger", "white")):
            if prompt in title:
                self.color = color
                self.miss = self.misses.get(title.split(".")[0], 0)

    def setMouseCallback(self, _, callback):
        self.click = callback

    def imshow(self, _, view):
        self.view = view
        self.shown += 1

    def getWindowProperty(self, *_):
        if not self.open:
            raise cv2.error("NULL window")
        return 1.0

    def waitKey(self, _):
        if self.keys and (key := self.keys.pop(0)):
            return ord(key)
        # The magnified view is square. Click once to refine, then save.
        magnified = self.view.shape[0] == self.view.shape[1]
        if magnified and self.refined:
            self.refined = False
            return ord(" ")
        blue, green, red = (self.view[:, :, channel] > 128 for channel in range(3))
        target = {"red": red & ~blue & ~green, "blue": blue & ~red & ~green, "white": green}
        ys, xs = np.nonzero(target[self.color])
        x, y = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
        # A person's first click is only roughly right.
        right, up = (round(self.miss * 800 / 26), 0) if magnified else (6, 6)
        self.refined = magnified
        self.click(cv2.EVENT_LBUTTONDOWN, int(x) + right, int(y) - up, 0, None)
        return -1


class LabelAndEvaluateTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("hand_tracking.runs.LOCAL", self.root / "local"))
        self.runs = self.root / "local" / "runs"
        self.runs.mkdir(parents=True)
        self.inputs = self.root / "local" / "inputs"
        self.inputs.mkdir()

    def clip(self, name="slow-1.mkv", frames=FRAMES):
        path = self.inputs / name
        graph = (
            "color=black:s=320x240:r=10,format=gbrp,drawbox=40:200:4:4:red:fill,"
            "drawbox=240:200:4:4:blue:fill[b];color=white:s=4x4:r=10[d];"
            "[b][d]overlay=x=10+6*n:y=20+4*n:format=gbrp"
        )
        command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", graph]
        subprocess.run(
            [*command, "-frames:v", str(frames), "-c:v", "ffv1", "-pix_fmt", "bgr0", path],
            check=True,
        )
        return path

    def label(self, video, *, taps=8, name=None, **user):
        output = self.runs / (name or f"{video.stem}-labels")
        window = Window(self, **user)
        label_video(video, output, taps)
        with (output / "labels.csv").open(newline="") as file:
            return list(csv.DictReader(file)), window

    def predict(self, video, hands):
        frames = count(1)
        with patch("hand_tracking.track.load_wilor") as load:
            load.return_value = lambda images: [hands(next(frames)) for _ in images]
            track_video(video, self.runs / video.stem)

    def test_labels_record_where_the_user_clicked(self):
        rows, _ = self.label(self.clip())
        self.assertEqual([row["target"] for row in rows[:2]], ["mark_1", "mark_2"])
        self.assertEqual([row["frame"] for row in rows[:2]], ["1", "1"])
        expected = {"mark_1": RED, "mark_2": BLUE}
        for row in rows:
            x, y = expected.get(row["target"], dot(int(row["frame"])))
            self.assertAlmostEqual(float(row["x_px"]), x, delta=0.1)
            self.assertAlmostEqual(float(row["y_px"]), y, delta=0.1)
            self.assertEqual(row["taps"], "8")

    def test_labels_cover_the_whole_clip_and_can_be_reproduced(self):
        video = self.clip()
        rows, _ = self.label(video)
        tips = [int(row["frame"]) for row in rows if row["target"] == "tip"]
        self.assertEqual(sorted((frame - 1) // 4 for frame in tips), list(range(10)))
        repeats = [int(row["frame"]) for row in rows if row["target"] == "repeat"]
        self.assertEqual(repeats, tips[:3])
        self.assertEqual(
            {path.stem for path in (self.runs / "slow-1-labels").glob("*.png")},
            {f"{frame:08d}" for frame in tips},
        )
        again, _ = self.label(video, name="again")
        self.assertEqual(again, rows)

    def test_unclear_and_back(self):
        video = self.clip()
        expected, _ = self.label(video)
        # Skip the first mark, label the second, go back twice, then label normally.
        rows, _ = self.label(video, name="corrected", keys=["u", None, None, None, "b", "b"])
        self.assertEqual(rows, expected)
        # The first mark is unclear, and so is the second after its magnified view opens.
        rows, _ = self.label(video, name="unclear", keys=["U", None, "u"])
        self.assertEqual([row["x_px"] for row in rows[:2]], ["", ""])
        self.assertEqual(rows[2:], expected[2:])

    def test_stopping_early_saves_nothing(self):
        video = self.clip()
        with self.assertRaisesRegex(RuntimeError, "No labels were saved"):
            self.label(video, keys=[None, None, None, "q"])
        window = Window(self)
        window.open = False
        with self.assertRaisesRegex(RuntimeError, "No labels were saved"):
            label_video(video, self.runs / "closed", 8)
        self.assertEqual(list(self.runs.iterdir()), [])

    def test_short_clip_is_rejected_before_labeling(self):
        video = self.clip(frames=9)
        window = Window(self)
        with self.assertRaisesRegex(ValueError, "at least 10 frames"):
            label_video(video, self.runs / "slow-1-labels", 8)
        self.assertEqual(window.shown, 0)
        self.assertEqual(list(self.runs.iterdir()), [])

    def test_labels_and_model_see_the_same_pixels(self):
        phone = self.inputs / "phone-1.mov"
        options = ["-display_rotation", "90", "-display_hflip", "-i", self.clip()]
        subprocess.run(["ffmpeg", "-v", "error", *options, "-c:v", "png", phone], check=True)
        self.label(phone)
        with patch("hand_tracking.track.load_wilor") as load:
            infer = load.return_value
            infer.side_effect = lambda images: [[] for _ in images]
            track_video(phone, self.runs / "phone-1")
        images = [image for call in infer.call_args_list for image in call.args[0]]
        labeled = sorted((self.runs / "phone-1-labels").glob("*.png"))
        self.assertEqual(len(labeled), 10)
        for path in labeled:
            np.testing.assert_array_equal(cv2.imread(str(path)), images[int(path.stem) - 1])

    def test_evaluation_measures_known_errors(self):
        slow, fast = self.clip("slow-1.mkv"), self.clip("fast-1.mkv")
        # Each target takes three steps, so this marks the first fingertip as unclear.
        labels, _ = self.label(slow, taps=4, keys=[None] * 6 + ["u"], misses=(1, 2, 6))
        self.label(fast, taps=12, keys=["u"], misses=(1, 2, 6))
        tips = [int(row["frame"]) for row in labels if row["target"] == "tip"]

        def predict_slow(frame):
            if frame == tips[1]:
                return []
            # The errors in the measured frames are 3, 6, 10, 15, 21, 28, 36 and 45 px.
            step = tips.index(frame) if frame in tips else 0
            shift = np.multiply((0.3, 0.4), step * (step + 1))
            # The less confident hand sits exactly on the dot and must be ignored.
            hands = [hand(dot(frame), 0.4), hand(dot(frame) + shift, 0.9)]
            return hands[:: 1 if step % 2 else -1]

        self.predict(slow, predict_slow)
        self.predict(fast, lambda frame: [hand(np.add(dot(frame), (6, 8)), 0.9)])

        summary = evaluate(["slow-1", "fast-1"], self.runs / "pilot")

        expected = {
            "clip": "slow-1",
            "taps_per_s": 1.0,
            "frames": 40,
            "detected_pct": 97.5,
            "extra_hand_frames": 39,
            "unclear": 1,
            "missed": 1,
            "measured": 8,
            "median_px": 18.0,
            "max_px": 45.0,
            "median_gap": 0.09,
            "repeat_px": 4.0,
        }
        self.assertEqual(summary[0], expected)
        self.assertEqual(summary[2], expected | {"clip": "all slow"})
        expected = {
            "clip": "fast-1",
            "taps_per_s": 3.0,
            "frames": 40,
            "detected_pct": 100.0,
            "extra_hand_frames": 0,
            "unclear": 0,
            "missed": 0,
            "measured": 10,
            "median_px": 10.0,
            "max_px": 10.0,
            "median_gap": "",
            "repeat_px": 2.0,
        }
        self.assertEqual(summary[1], expected)
        self.assertEqual(summary[3], expected | {"clip": "all fast"})
        self.check_examples()

    def check_examples(self):
        with (self.runs / "pilot" / "errors.csv").open(newline="") as file:
            errors = list(csv.DictReader(file))
        expected = [3, 6, 10, 15, 21, 28, 36, 45] + [10] * 10
        np.testing.assert_allclose(
            [float(row["error_px"]) for row in errors], expected, atol=0.1
        )
        for name, row in (("best", errors[0]), ("worst", errors[7])):
            blue, green, red = cv2.split(cv2.imread(str(self.runs / "pilot" / f"{name}.png")))
            ys, xs = np.nonzero((blue < 60) & (green > 180) & (red > 220))
            marker = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            predicted = float(row["predicted_x_px"]), float(row["predicted_y_px"])
            np.testing.assert_allclose(marker, predicted, atol=1.5, err_msg=name)

    def test_clips_at_one_speed_are_pooled(self):
        long, short = self.clip("slow-1.mkv"), self.clip("slow-2.mkv", frames=20)
        labels, _ = self.label(long, taps=4, keys=["u"])
        self.label(short, taps=4)
        seen = [int(row["frame"]) for row in labels if row["target"] == "tip"][:2]
        self.predict(
            long, lambda frame: [hand(np.add(dot(frame), (6, 8)), 0.9)] * (frame in seen)
        )
        self.predict(short, lambda frame: [hand(dot(frame), 0.9)])
        summary = evaluate(["slow-1", "slow-2", "slow-1"], self.runs / "pilot")
        for column, expected in {
            "clip": ["slow-1", "slow-2", "all slow"],
            "taps_per_s": [1.0, 2.0, 1.33],
            "detected_pct": [5.0, 100.0, 36.7],
            "missed": [8, 0, 8],
            "measured": [2, 10, 12],
            "median_px": [10.0, 0.0, 0.0],
            # One clip has an unclear mark, so the pooled value would cover fewer frames.
            "median_gap": ["", 0.0, ""],
        }.items():
            with self.subTest(column=column):
                self.assertEqual([row[column] for row in summary], expected)

    def test_no_detections_is_still_a_result(self):
        video = self.clip()
        self.label(video)
        self.predict(video, lambda frame: [])
        summary = evaluate(["slow-1"], self.runs / "pilot")
        self.assertEqual((summary[0]["detected_pct"], summary[0]["missed"]), (0.0, 10))
        self.assertTrue((self.runs / "pilot" / "summary.csv").is_file())

    def test_labels_and_predictions_must_share_a_video(self):
        self.label(self.clip())
        self.predict(self.clip(frames=39), lambda frame: [])
        with self.assertRaisesRegex(ValueError, "different videos"):
            evaluate(["slow-1"], self.runs / "pilot")
        self.assertFalse((self.runs / "pilot").exists())

    def test_clip_names_need_a_speed_and_number(self):
        for name in ("slow", "../slow-1"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                evaluate([name], self.runs / "pilot")

    def run_command(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["hand_tracking", *map(str, args)]),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                main()
            except SystemExit as error:
                return error.code, stderr.getvalue()
        return 0, stdout.getvalue()

    def test_command_line(self):
        video = self.clip()
        Window(self)
        self.assertEqual(
            self.run_command("label", video, self.runs / "slow-1-labels", "--taps", 4)[0], 0
        )
        self.predict(video, lambda frame: [hand(np.add(dot(frame), (3, 4)), 0.9)])
        code, table = self.run_command("evaluate", self.runs / "pilot", "slow-1")
        self.assertEqual(code, 0)
        header, row, pooled = (line.split(" | ") for line in table.splitlines())
        self.assertEqual(dict(zip(header, row, strict=True))["median_px"], "5.0")
        self.assertEqual(pooled[0], "all slow")
        code, error = self.run_command("evaluate", self.runs / "again", "fast-1")
        self.assertEqual(code, 2)
        self.assertIn("fast-1", error)
