import csv
import io
import signal
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from pad_hits.__main__ import main
from pad_hits.hits import Hit, read_hits, split_take, write_hits
from pad_hits.record import count_doubles, record_hits
from pad_hits.sync import sync_take
from shared.frames import display_image, frame_times, frames_between

FPS = 120


class RunsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve() / "local"
        self.enterContext(patch("shared.runs.LOCAL", root))
        self.inputs = root / "inputs"
        self.runs = root / "runs"
        self.inputs.mkdir(parents=True)
        self.runs.mkdir()


class Pads:
    """Stand in for a MIDI port that receives messages as soon as it opens."""

    ports = ("Built-in", "MPD218 Port A")
    messages = ()

    def get_ports(self):
        return list(self.ports)

    def set_callback(self, callback):
        self.callback = callback

    def open_port(self, number):
        assert number == 1
        for message in self.messages:
            # RtMidi repeats the gap for messages that arrive together, so it can't be trusted.
            self.callback((message, 99.0), None)

    def cancel_callback(self):
        self.callback = None

    def close_port(self):
        # The real library can freeze here if a message arrives, so none may still come.
        assert self.callback is None
        assert Pads.saved.exists()


class RecordTest(RunsTest):
    def close_terminal(self, _):
        # Let the recorder print the hits first.
        self.waits += 1
        if self.waits > 1:
            # The recorder can get it twice, from the terminal and from uv.
            signal.raise_signal(signal.SIGHUP)
            signal.raise_signal(signal.SIGHUP)

    def record(self, messages, times, device="MPD218"):
        self.waits = 0
        Pads.saved = self.runs / "take" / "hits.csv"
        for number in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
            self.addCleanup(signal.signal, number, signal.getsignal(number))
        with (
            patch("pad_hits.record.rtmidi.MidiIn", Pads),
            patch.object(Pads, "messages", messages),
            patch("pad_hits.record.time.perf_counter", side_effect=times),
            patch("pad_hits.record.time.sleep", side_effect=self.close_terminal),
            redirect_stdout(io.StringIO()),
        ):
            record_hits(self.runs / "take", device)
        return read_hits(self.runs / "take" / "hits.csv")

    def test_saves_only_hits_with_times_from_the_first(self):
        messages = [
            [0x89, 40, 0],  # Release
            [0x99, 36, 90],
            [0xD9, 55],  # Pressure while held
            [0x99, 36, 0],  # Release sent as a silent hit
            [0x99, 41, 127],
            [0x90, 36, 1],
        ]
        hits = self.record(messages, [9.0, 10.0, 10.1, 10.2, 10.5, 10.5])
        self.assertEqual(hits, [Hit(0.0, 36, 90), Hit(0.5, 41, 127), Hit(0.5, 36, 1)])

    def test_keeps_recording_when_it_can_no_longer_print(self):
        with patch("builtins.print", side_effect=[None, OSError, OSError]):
            hits = self.record([[0x99, 36, 90], [0x99, 41, 80]], [1.0, 2.0])
        self.assertEqual(hits, [Hit(0.0, 36, 90), Hit(1.0, 41, 80)])

    def test_counts_possible_double_triggers(self):
        hits = [
            Hit(0, 36, 64),
            Hit(0.02, 41, 64),
            Hit(0.03, 36, 64),
            Hit(0.1, 41, 64),
            Hit(0.13, 41, 64),
        ]
        self.assertEqual(count_doubles(hits), 2)

    def test_rejects_a_missing_device_or_an_empty_take(self):
        with self.assertRaisesRegex(ValueError, "Connected: Built-in, MPD218 Port A"):
            self.record([], [], device="Launchpad")
        with self.assertRaisesRegex(ValueError, "Connected"):
            self.record([], [], device="")
        with self.assertRaisesRegex(ValueError, "No hits"):
            self.record([], [])
        self.assertEqual(list(self.runs.iterdir()), [])


class Player:
    """Stand in for the window and a user who steps to the first white frame."""

    def __init__(self, test, *, unclear=(), late=None):
        self.unclear = unclear
        self.late = late or {}
        self.hit = None
        for name in ("namedWindow", "destroyAllWindows"):
            test.enterContext(patch.object(cv2, name))
        for name in ("imshow", "setMouseCallback", "setWindowTitle", "waitKey"):
            test.enterContext(patch.object(cv2, name, getattr(self, name)))
        test.enterContext(patch.object(cv2, "getWindowProperty", return_value=1.0))

    def setMouseCallback(self, _, callback):
        self.click = callback

    def setWindowTitle(self, _, title):
        hit = title.split("/")[0]
        if hit != self.hit:
            self.hit, self.steps, self.was_dark = hit, 0, False
            self.extra = self.late.get(hit, 0)

    def imshow(self, _, view):
        self.view = view

    def waitKey(self, _):
        if self.hit.startswith("Click"):
            self.click(cv2.EVENT_LBUTTONDOWN, 800, 533, 0, None)
            return -1
        self.steps += 1
        if self.hit in self.unclear or self.steps > 400:
            return ord("u")
        touching = self.view[400, 400].min() > 128
        self.was_dark |= not touching
        if touching and self.was_dark:
            self.extra -= 1
            if self.extra < 0:
                return ord(" ")
        return ord("d")


class SyncTest(RunsTest):
    # The finger touches the pads at these times in the video.
    slow = (1.003, 1.501, 2.204, 2.598, 3.002)
    playing = (4.011, 4.202, 4.399, 4.703, 4.951, 5.302, 5.497)
    end = (6.103, 6.501, 7.196, 7.602, 8.099)
    OTHER_PAD = 4.703

    def take(self):
        """Film a pad that turns white when touched, with a MIDI clock that runs fast."""
        self.touches = [*self.slow, *self.playing, *self.end]
        lit = [touch for touch in self.touches if touch != self.OTHER_PAD]
        when = "+".join(f"between(t,{touch},{touch + 0.06})" for touch in lit)
        graph = (
            f"color=black:s=320x240:r={FPS}:d=9,"
            f"drawbox=220:140:40:40:white:fill:enable='{when}'"
        )
        video = self.inputs / "take.mov"
        # These timestamps can't hold 120 fps exactly, so the gaps alternate, as on phones.
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", graph, "-c:v", "libx264"]
            + ["-g", "60", "-pix_fmt", "yuv420p", "-video_track_timescale", "1000", video],
            check=True,
        )
        hits = [
            Hit(1.002 * touch, 40 if touch == self.OTHER_PAD else 36, 50 + number)
            for number, touch in enumerate(self.touches)
        ]
        start = hits[0].time_s
        (self.runs / "midi").mkdir()
        write_hits(
            self.runs / "midi" / "hits.csv",
            [hit._replace(time_s=hit.time_s - start) for hit in hits],
        )
        return video

    def sync(self, video, first_hit=1):
        return sync_take(video, self.runs / "midi", self.runs / "take", first_hit)

    def test_converts_hits_to_video_time_despite_clock_drift(self):
        video = self.take()
        Player(self, unclear=["Slow hit 4", "Played hit 1"])
        result = self.sync(video)
        hits = read_hits(self.runs / "take" / "hits.csv")
        errors = [hit.time_s - touch for hit, touch in zip(hits, self.touches, strict=True)]
        # Frames are 8.3 ms apart. Ten touches locate the clock more finely than one.
        self.assertLess(max(map(abs, errors)), 0.004)
        self.assertLess(abs(np.mean(errors)), 0.002)
        self.assertEqual({hit.pad for hit in hits}, {36, 40})
        self.assertEqual([hit.velocity for hit in hits], list(range(50, 67)))

        self.assertEqual(result.checked, 4)
        self.assertLess(result.worst_error_ms, 1000 / FPS)
        self.assertLessEqual(result.median_error_ms, result.worst_error_ms)
        self.assertAlmostEqual(result.fps, FPS, delta=0.1)
        self.assertAlmostEqual(result.longest_gap_ms, 9, places=3)

        with (self.runs / "take" / "sync.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["kind"] for row in rows], ["slow"] * 9 + ["played"] * 4)
        played = [abs(float(row["error_ms"])) for row in rows[9:]]
        self.assertAlmostEqual(max(played), result.worst_error_ms, places=2)
        for row in rows:
            touch = self.touches[int(row["velocity"]) - 50]
            self.assertAlmostEqual(float(row["touch_s"]), touch, delta=1 / FPS)

    def test_rejects_a_first_hit_that_is_one_slow_hit_off(self):
        # Off by one, 3 of the 5 slow hits at each end still line up, and so does even playing.
        self.slow = (1, 1.5, 2.5, 3, 3.5)
        self.playing = (4.25, 4.5, 4.75, 5, 5.25, 5.5)
        self.end = (6.25, 6.75, 7.75, 8.25, 8.75)
        video = self.take()
        Player(self)
        with self.assertRaisesRegex(ValueError, "--first-hit"):
            self.sync(video, first_hit=2)
        self.assertEqual([path.name for path in self.runs.iterdir()], ["midi"])

    def test_rejects_touches_marked_late(self):
        video = self.take()
        Player(self, late={"Slow hit 2": 3})
        with self.assertRaisesRegex(
            ValueError, "worst is the one at 1.5 seconds, [12][0-9] ms"
        ):
            self.sync(video)
        # A line fits these well, so only the playing between them shows the mistake.
        Player(self, late={f"Slow hit {number}": 4 for number in range(6, 11)})
        with self.assertRaisesRegex(ValueError, "playing doesn't"):
            self.sync(video)
        # Even one frame, or 8 ms, is too much when most of the played hits are late.
        Player(self, late={f"Played hit {number}": 1 for number in range(1, 6)})
        with self.assertRaisesRegex(ValueError, "playing doesn't"):
            self.sync(video)

    def test_explains_what_to_do_when_touches_are_missing(self):
        video = self.take()
        Player(self, unclear=["Slow hit 2", "Slow hit 5"])
        with self.assertRaisesRegex(ValueError, "4 at the end.*--first-hit"):
            self.sync(video)
        Player(self, unclear=["Played hit 1", "Played hit 2", "Played hit 3"])
        with self.assertRaisesRegex(ValueError, "3 clear touches in the playing"):
            self.sync(video)
        with self.assertRaisesRegex(ValueError, "ends before 60 seconds"):
            self.sync(video, first_hit=60)

    def test_filming_can_stop_before_the_last_hit(self):
        video = self.inputs / "shorter.mov"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", self.take(), "-t", "8", "-c", "copy", video],
            check=True,
        )
        Player(self)
        # The first hit lands at 1.003 seconds, so this also tests one late in its second.
        self.assertEqual(self.sync(video, first_hit=0.05).checked, 5)

    def test_a_take_needs_two_then_three_slow_hits_on_one_pad(self):
        slow = [Hit(time, 36, 64) for time in (0, 0.5, 1.5, 2, 2.5)]
        played = [Hit(4 + 0.2 * number, 36 + number % 2, 64) for number in range(10)]
        end = [hit._replace(time_s=hit.time_s + 8) for hit in slow]
        take = [*slow, *played, *end]
        self.assertEqual(split_take(take), ([*slow, *end], played[::2]))
        for name, hits in {
            "stray touch": [Hit(-1, 41, 64), *take],
            "sync pad touched before": [Hit(-1, 36, 64), *take],
            "sync pad touched in the first pause": sorted([*take, Hit(1.16, 36, 64)]),
            "sync pad touched in the last pause": sorted([*take, Hit(8.84, 36, 64)]),
            "sync pad touched after": [*take, Hit(12, 36, 64)],
            "missed slow hit": [*slow[:2], *slow[3:], Hit(3.5, 36, 64), *played, *end],
            "double trigger": [*slow, *played, end[0], Hit(8.02, 36, 64), *end[1:]],
            "even start": [*(Hit(number / 2, 36, 64) for number in range(5)), *played, *end],
            "even end": [*slow, *played, *(Hit(8 + number / 2, 36, 64) for number in range(5))],
            "different pads": [*slow, *played, *(hit._replace(pad=41) for hit in end)],
            "too little playing": [*slow, *played[:8], *end],
            "nothing": [],
        }.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "can't be synced"):
                split_take(hits)

    def test_reads_the_same_frames_from_the_middle_of_a_trimmed_video(self):
        video = self.take()
        trimmed = self.inputs / "trimmed.mov"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", "0.7", "-i", video, "-c", "copy", trimmed],
            check=True,
        )
        everything = [(f.time, display_image(f)) for f in frames_between(trimmed, 0, 99)]
        self.assertEqual(frame_times(trimmed), [time for time, _ in everything])
        for start, stop in ((-1, 0.2), (2.77, 3.21), (8.2, 99)):
            expected = [item for item in everything if start <= item[0] < stop]
            found = list(frames_between(trimmed, start, stop))
            self.assertEqual([frame.time for frame in found], [time for time, _ in expected])
            for frame, (_, image) in zip(found, expected, strict=True):
                np.testing.assert_array_equal(display_image(frame), image)


class CommandTest(RunsTest):
    def test_record_keeps_a_take_that_cannot_be_synced(self):
        output, errors = io.StringIO(), io.StringIO()
        with (
            patch("sys.argv", ["pad_hits", "record", "local/runs/take"]),
            patch("pad_hits.__main__.record_hits", return_value=[Hit(0, 36, 90)]),
            redirect_stdout(output),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("Saved 1 hits", output.getvalue())
        self.assertIn("can't be synced", errors.getvalue())

    def test_reports_errors_without_a_traceback(self):
        errors = io.StringIO()
        with (
            patch(
                "sys.argv", ["pad_hits", "sync", "take.mov", "midi", "out", "--first-hit", "1"]
            ),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("error: ", errors.getvalue())
