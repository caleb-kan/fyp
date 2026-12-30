import csv
import io
import shutil
import signal
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from hand_tracking.video.frames import decode, frame_times, frames_between
from pad_hits.__main__ import main
from pad_hits.hits import Hit, read_hits, split_take, write_hits
from pad_hits.record import count_doubles, record_hits
from pad_hits.score import match_hits, score_take
from pad_hits.sync import sync_take

FPS = 120


class RunsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve() / "local"
        self.enterContext(patch("hand_tracking.runs.LOCAL", root))
        self.inputs = root / "inputs"
        self.runs = root / "runs"
        self.inputs.mkdir(parents=True)
        self.runs.mkdir()

    def save_hits(self, name, hits):
        (self.runs / name).mkdir()
        write_hits(self.runs / name / "hits.csv", hits)
        return self.runs / name

    def save_run(self, name, hits, source="a"):
        run = self.save_hits(name, hits)
        (run / "source.sha256").write_text(f"{source}  take.mov\n")
        return run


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
        hits = [Hit(0, 36), Hit(0.02, 41), Hit(0.03, 36), Hit(0.1, 41), Hit(0.13, 41)]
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
            self.click(cv2.EVENT_LBUTTONDOWN, 900, 600, 0, None)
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
    slow = (1.003, 1.501, 2.204, 2.598, 3.302)
    playing = (4.011, 4.202, 4.399, 4.703, 4.951, 5.302, 5.497)
    end = (6.103, 6.501, 7.196, 7.602, 8.299)
    OTHER_PAD = 4.703

    def take(self, slow=slow, end=end, offset=0.8, rate=1.002):
        """Film a pad that turns white when touched, with a MIDI clock that runs fast."""
        self.touches = [*slow, *self.playing, *end]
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
            Hit((touch - offset) * rate, 40 if touch == self.OTHER_PAD else 36, 50 + number)
            for number, touch in enumerate(self.touches)
        ]
        self.hits = [hit._replace(time_s=hit.time_s - hits[0].time_s) for hit in hits]
        self.save_hits("midi", self.hits)
        return video

    def replace_midi(self, hits):
        shutil.rmtree(self.runs / "midi")
        self.save_hits(
            "midi", [hit._replace(time_s=hit.time_s - hits[0].time_s) for hit in hits]
        )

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

    def test_rejects_a_recording_that_is_one_slow_hit_off(self):
        # A stray touch makes the hits look 0.5 s later than they were.
        video = self.take()
        self.replace_midi([Hit(-0.5, 36, 90), *self.hits])
        Player(self)
        with self.assertRaisesRegex(ValueError, "--first-hit"):
            self.sync(video)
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

    def test_explains_what_to_do_when_touches_are_missing(self):
        video = self.take()
        Player(self, unclear=["Slow hit 1", "Slow hit 2", "Slow hit 3"])
        with self.assertRaisesRegex(ValueError, "3 at the end.*--first-hit"):
            self.sync(video)
        Player(self, unclear=["Played hit 1", "Played hit 2", "Played hit 3"])
        with self.assertRaisesRegex(ValueError, "3 clear touches in the playing"):
            self.sync(video)
        with self.assertRaisesRegex(ValueError, "ends before 60 seconds"):
            self.sync(video, first_hit=60)

    def test_filming_can_stop_before_the_last_hit(self):
        video = self.take()
        self.replace_midi([*self.hits[:-1], self.hits[-1]._replace(time_s=30)])
        Player(self)
        # The first hit lands at 1.003 seconds, so this also tests one late in its second.
        self.assertEqual(self.sync(video, first_hit=0.05).checked, 5)

    def test_a_take_needs_uneven_slow_hits_on_one_pad(self):
        slow = [Hit(time, 36) for time in (0, 0.5, 1.5, 2, 2.5)]
        played = [Hit(4 + 0.2 * number, 36 + number % 2) for number in range(10)]
        end = [hit._replace(time_s=hit.time_s + 8) for hit in slow]
        self.assertEqual(split_take([*slow, *played, *end]), ([*slow, *end], played[::2]))
        for name, hits in {
            "stray touch": [Hit(-1, 41), *slow, *played, *end],
            "double trigger": [*slow, *played, end[0], Hit(8.02, 36), *end[1:]],
            "even start": [*(Hit(number / 2, 36) for number in range(5)), *played, *end],
            "even end": [*slow, *played, *(Hit(8 + number / 2, 36) for number in range(5))],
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
        everything = [(float(f.pts * f.time_base), image) for f, image in decode(trimmed)]
        self.assertEqual(frame_times(trimmed), [time for time, _ in everything])
        for start, stop in ((-1, 0.2), (2.77, 3.21), (8.2, 99)):
            expected = [item for item in everything if start <= item[0] < stop]
            found = list(frames_between(trimmed, start, stop))
            self.assertEqual([time for time, _ in found], [time for time, _ in expected])
            for (_, image), (_, other) in zip(found, expected, strict=True):
                np.testing.assert_array_equal(image, other)


class ScoreTest(RunsTest):
    def take(self, played):
        """Surround the played hits with sync hits a second apart."""
        before = [Hit(float(second), 36, 100) for second in range(5)]
        after = [Hit(100.0 + second, 36, 100) for second in range(5)]
        return self.save_run("take", [*before, *played, *after])

    def score(self, played, predicted):
        return score_take(self.take(played), self.save_run("predicted", predicted))

    def test_counts_missed_false_and_mistimed_hits(self):
        played = [Hit(10, 36, 80), Hit(20, 37, 60), Hit(30, 38, 40), Hit(40, 39, 20)]
        predicted = [
            Hit(2.0, 36, 100),  # A sync hit, which is not scored
            Hit(10.008, 36, 90),
            Hit(19.985, 37, 40),
            Hit(30.001, 36, 40),  # The wrong pad
            Hit(40.030, 39, None),
            Hit(40.045, 39, None),  # A double hit
        ]
        result = self.score(played, predicted)
        self.assertEqual((result["played"], result["predicted"]), (4, 5))
        # Three gaps of 10 seconds. The pauses around the playing don't count.
        self.assertAlmostEqual(result["hits_per_s"], 0.1)
        self.assertAlmostEqual(result["f1_10ms"], 2 * 1 / 9)
        self.assertAlmostEqual(result["f1_20ms"], 2 * 2 / 9)
        self.assertAlmostEqual(result["f1_50ms"], 2 * 3 / 9)
        self.assertEqual((result["missed"], result["false"]), (1, 2))
        self.assertAlmostEqual(result["median_early_or_late_ms"], 8, places=3)
        self.assertAlmostEqual(result["median_error_ms"], 15, places=3)
        self.assertEqual(result["mean_velocity_error"], 15)

    def test_pairs_each_hit_with_the_closest_prediction(self):
        result = self.score([Hit(10, 36), Hit(10.04, 36)], [Hit(10.041, 36), Hit(10.001, 36)])
        self.assertAlmostEqual(result["median_error_ms"], 1, places=3)

    def test_predictions_need_the_same_video_but_not_velocities(self):
        take = self.take([Hit(10, 36, 80), Hit(11, 36, 80)])
        predicted = self.save_run("predicted", [])
        (predicted / "hits.csv").write_text("time_s,pad\n10,36\n11,36\n")
        self.assertEqual(score_take(take, predicted)["f1_10ms"], 1)
        other = self.save_run("other", [Hit(10, 36)], source="b")
        with self.assertRaisesRegex(ValueError, "take and other come from different videos"):
            score_take(take, other)
        # The folder from record also has hits.csv, but its times aren't video times.
        recording = self.save_hits("take-midi", [Hit(10, 36)])
        with self.assertRaisesRegex(FileNotFoundError, "take-midi/source.sha256"):
            score_take(recording, predicted)

    def test_does_not_miss_a_hit_to_get_a_closer_pair(self):
        result = self.score([Hit(10, 36), Hit(10.04, 36)], [Hit(10.03, 36), Hit(10.08, 36)])
        self.assertEqual(result["missed"], 0)

    def test_a_gap_of_exactly_the_tolerance_counts(self):
        played, predicted = [Hit(373.525, 36)], [Hit(373.535, 36)]
        self.assertEqual(len(match_hits(played, predicted, 0.01)), 1)

    def test_chance_rises_with_playing_speed(self):
        # Hits 145 ms apart, about 6.9 per second. A 50 ms window covers 100 of every 145 ms.
        played = [Hit(4.6 + 0.145 * number, 36) for number in range(655)]
        late = [hit._replace(time_s=hit.time_s + 0.07) for hit in played]
        result = self.score(played, late)
        self.assertLess(result["f1_50ms"], 0.01)
        self.assertAlmostEqual(result["chance_50ms"], 100 / 145, delta=0.06)
        self.assertAlmostEqual(result["chance_10ms"], 20 / 145, delta=0.03)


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

    def test_prints_scores_and_reports_errors_without_a_traceback(self):
        hits = [Hit(float(second), 36, 100) for second in range(12)]
        output, errors = io.StringIO(), io.StringIO()
        take = str(self.save_run("take", hits))
        predicted = str(self.save_run("predicted", hits))
        with patch("sys.argv", ["pad_hits", "score", take, predicted]), redirect_stdout(output):
            main()
        self.assertIn("f1_10ms: 1\n", output.getvalue())
        with (
            patch("sys.argv", ["pad_hits", "score", take, predicted]),
            patch("pad_hits.__main__.score_take", return_value={"played": 1234}),
            redirect_stdout(output),
        ):
            main()
        self.assertIn("played: 1234\n", output.getvalue())
        with (
            patch("sys.argv", ["pad_hits", "score", take, "predicted.csv"]),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("local/runs/<name>", errors.getvalue())
