import json
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import av
import numpy as np

from hit_finding import pianovam
from hit_finding.curves import curves_to_hits, find_offset, hits_to_curves
from hit_finding.keyboard import KEYS, key_center
from hit_finding.pianovam import PIANO
from hit_finding.recordings import Examples, Parts, load_recordings
from hit_finding.score import (
    _score,
    match_hits,
    print_scores,
    read_runs,
    score_run,
    shared_errors,
)
from pad_hits.hits import Hit, write_hits
from shared.frames import frame_times


class KeyboardTest(unittest.TestCase):
    def test_reads_the_map_at_the_center_of_each_key(self):
        stride = 8
        # Maps that hold their own x and y positions return the position of every key.
        y, x = np.mgrid[:16, :104] * stride + 0.5
        found = np.stack([x.ravel(), y.ravel()]) @ PIANO.weights(stride)
        np.testing.assert_allclose(found.T, [key_center(key) for key in KEYS], atol=1e-3)
        self.assertEqual(key_center(21), (8, 75))
        self.assertEqual(key_center(22), (16, 35))  # Black, between the first two white keys.
        self.assertEqual(key_center(108), (824, 75))


class CurvesTest(unittest.TestCase):
    def test_hits_survive_the_round_trip(self):
        hits = [Hit(1.003, 21, 30), Hit(1.017, 60, 90), Hit(1.5, 60, 100), Hit(1.98, 108, 64)]
        times = np.arange(180) / 60
        found = curves_to_hits(*hits_to_curves(hits, times, KEYS), times, KEYS, 0.3)
        self.assertEqual([hit[1:] for hit in found], [hit[1:] for hit in hits])
        errors = [hit.time_s - other.time_s for hit, other in zip(found, hits)]
        self.assertLess(max(map(abs, errors)), 0.001)

    def test_a_shallow_dip_is_not_another_hit(self):
        for fps, dip, threshold, count in (
            (60, 0.82, 0.3, 1),
            (60, 0.6, 0.3, 2),
            (60, 0.6, 0.91, 1),
            (240, 0.82, 0.3, 1),
            (240, 0.5, 0.3, 2),
        ):
            with self.subTest(fps=fps, dip=dip, threshold=threshold):
                times = np.arange(2 * fps) / fps
                curves, velocities = np.zeros((2, len(KEYS), len(times)))
                heights = 0, 0.8, 1, 0.88, dip, 0.88, 0.96, 0.8, 0
                curves[0] = np.interp(times, np.arange(56, 65) / 60, heights)
                found = curves_to_hits(curves, velocities, times, KEYS, threshold)
                self.assertEqual(len(found), count)

    def test_a_flat_top_is_one_hit(self):
        curves, velocities = np.zeros((2, len(KEYS), 120))
        curves[0, 59:63] = 1
        (hit,) = curves_to_hits(curves, velocities, np.arange(120) / 60, KEYS, 0.3)
        self.assertAlmostEqual(hit.time_s, 60.5 / 60)

    def test_times_a_hit_when_frames_are_not_evenly_spaced(self):
        # iPhones round the time of each frame to 1/600 s.
        times = np.round(np.arange(480) / 240 * 600) / 600
        for second in (1, 1.001, 1.002, 1.003):
            curves, velocities = hits_to_curves([Hit(second, 60, 64)], times, KEYS)
            (hit,) = curves_to_hits(curves, velocities, times, KEYS, 0.3)
            self.assertAlmostEqual(hit.time_s, second, delta=2e-4)

    def test_keeps_fast_repeats(self):
        times = np.arange(120) / 60
        hits = [Hit(1.002, 60, 64), Hit(1.072, 60, 64), Hit(1.01, 61, 64)]
        found = curves_to_hits(*hits_to_curves(hits, times, KEYS), times, KEYS, 0.3)
        self.assertEqual(sorted(hit.pad for hit in found), [60, 60, 61])

    def test_finds_how_late_the_video_is(self):
        rng = np.random.default_rng(0)
        hits = [Hit(time, int(rng.integers(21, 109)), 64) for time in rng.uniform(1, 29, 200)]
        times = np.arange(30 * 60) / 60
        for offset in (0.045, -0.03):
            with self.subTest(offset=offset):
                moved = [hit._replace(time_s=hit.time_s + offset) for hit in hits]
                curves, _ = hits_to_curves(moved, times, KEYS)
                self.assertAlmostEqual(find_offset(curves, times, KEYS, hits), offset)


class PianoVamTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory())).resolve() / "pianovam"
        self.folder.mkdir()
        self.enterContext(patch.object(pianovam, "FOLDER", self.folder))

    def download(self, name, folder):
        path = folder / Path(name).name
        if path.suffix == ".json":
            corners = {"Point_LT": "40, 60", "Point_RT": "248, 60"}
            corners |= {"Point_RB": "248, 84", "Point_LB": "40, 84"}
            piece = {"record_time": "piece", "split": "train", **corners}
            other = piece | {"split": "ext-train"}
            repeated = piece | {"record_time": "2024-09-02_14-10-41"}
            jumps = piece | {"record_time": "2024-03-18_04-15-06"}
            path.write_text(json.dumps(dict(enumerate((piece, other, repeated, jumps)))))
        elif path.suffix == ".tsv":
            path.write_text(
                "# onset\tkey_offset\tframe_offset\tnote\tvelocity\n"
                "2.5\t3\t3\t62\t47\n0.5\t1\t1\t60\t36\n"
            )
        else:
            # The brightness shows which frame it is, and only the keyboard area is lit. It has
            # the same pixel format as the real videos, as FFmpeg versions convert gray differently.
            light = "color=black:s=320x180:r=60:d=4,format=gray,geq=lum='if(between(X,40,247)*between(Y,60,83),16+mod(13*N,211),0)',format=yuv420p"
            command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", light, "-qp", "0", path]
            subprocess.run(command, check=True)
        return path

    def prepare(self):
        def times(video):
            return np.array(frame_times(video)) - 0.004

        with (
            patch.object(pianovam, "download", self.download),
            patch.object(pianovam, "camera_times", times),
        ):
            pianovam.prepare()

    def test_prepares_a_recording_and_reads_it_at_a_lower_frame_rate(self):
        self.prepare()
        self.assertEqual([path.name for path in self.folder.glob("*/*")], ["piece"])
        for fps, images in ((60, range(5, 11)), (30, (5, 7, 9)), (15, (5, 9))):
            with self.subTest(fps=fps):
                (recording,) = load_recordings(PIANO, "train", fps)
                self.assertEqual(recording.hits, [Hit(0.5, 60, 36), Hit(2.5, 62, 47)])
                np.testing.assert_allclose(recording.times, np.arange(240) / 60 - 0.004)
                frames = recording.frames(5, 11)
                self.assertEqual(frames.shape, (len(images), 128, 832))
                light = 16 + 13 * np.array(images) % 211
                np.testing.assert_allclose(frames[:, 48].mean(1), light, atol=2)
                self.assertLess(frames[:, 110:].max(), 12)

    def test_finds_when_the_camera_took_each_frame(self):
        video = self.folder / "keys.mp4"
        rng = np.random.default_rng(0)
        # The camera takes 996 images in the time of 997 frames, and they don't arrive evenly.
        taken = (np.arange(3200) + 700) * 996 / 997 + rng.normal(0, 0.05, 3200)
        images = np.maximum.accumulate(np.floor(taken).astype(int))
        looks = rng.integers(0, 250, (8, 16, 16), np.uint8)
        with av.open(str(video), "w") as output:
            stream = output.add_stream("libx264", rate=60, options={"qp": "0"})
            stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
            for image in images:
                # The hands rest for a while, and every image has some noise.
                look = looks[0 if 1500 < image < 1800 else image % 8]
                look = look + rng.integers(0, 4, look.shape, np.uint8)
                output.mux(stream.encode(av.VideoFrame.from_ndarray(look, "gray")))
            output.mux(stream.encode())
        errors = pianovam.camera_times(video) - images * 997 / 996 / 60
        errors = np.abs(errors - np.median(errors))  # A constant delay doesn't matter.
        most, nearly_all = np.percentile(errors, [75, 99])
        self.assertLess(most, 0.0002)
        # Where new and old images mix, single frames can be off, but by less than a frame.
        self.assertLess(nearly_all, 0.0135)

        with (
            patch.object(
                pianovam,
                "frames_between",
                lambda *_, **__: [av.VideoFrame.from_ndarray(looks[0], "gray")] * 2,
            ),
            self.assertRaisesRegex(ValueError, "aren't about 17 seconds apart"),
        ):
            pianovam.camera_times(video)

    def test_parts_cover_every_frame_once(self):
        self.prepare()
        (recording,) = load_recordings(PIANO, "train", 15)
        self.enterContext(patch("hit_finding.recordings.PART_S", 1))
        for seconds, count in ((None, 4), (3, 3)):
            with self.subTest(seconds=seconds):
                parts = Parts(recording, seconds)
                self.assertEqual(len(parts), count)
                self.assertEqual(len(parts[1][0]), 3 * 15)  # With a second on both sides.
                # The network holds each image for four time steps.
                held = [
                    images.repeat(4, 0)[inside]
                    for images, inside in map(parts.__getitem__, range(count))
                ]
                whole = recording.frames(0, 60 * count).repeat(4, 0)
                np.testing.assert_array_equal(np.concatenate(held), whole)

    def test_examples_have_the_hits_at_the_time_of_the_video(self):
        self.prepare()
        (recording,) = load_recordings(PIANO, "train", 15)
        # Exactly one example fits into this recording.
        recording.shown, recording.times = recording.shown[:120], recording.times[:120]
        recording.offset = 0.1
        frames, curves, velocities = Examples([recording], 1, 0)[0]
        np.testing.assert_array_equal(frames, recording.frames(0, 120))
        (hit,) = curves_to_hits(curves, velocities, recording.times, KEYS, 0.6)
        self.assertEqual(hit.pad, 60)
        self.assertAlmostEqual(hit.time_s, 0.5 + recording.offset, delta=0.001)

    def test_reads_single_frames_that_are_close_together(self):
        self.prepare()
        (recording,) = load_recordings(PIANO, "train", 60)
        video = recording.video.with_name("uneven.mp4")
        # Every other frame is only 0.05 ms after the one before it.
        late = "settb=1/90000,setpts='PTS+mod(N,2)*(0.00005-1/60)/TB'"
        command = ["ffmpeg", "-v", "error", "-i", recording.video, "-vf", late, "-qp", "0"]
        command += ["-fps_mode", "passthrough", "-enc_time_base", "1:90000", video]
        subprocess.run(command, check=True)
        whole = recording.frames(0, 20)
        recording.video, recording.shown = video, np.array(frame_times(video))
        for number in range(20):
            np.testing.assert_allclose(
                recording.frames(number, number + 1), whole[[number]], atol=2
            )

    def test_rejects_other_frame_rates(self):
        for fps in (25, 0, -60):
            with self.subTest(fps=fps), self.assertRaisesRegex(ValueError, "divides 60"):
                load_recordings(PIANO, "train", fps)

    def test_needs_every_recording(self):
        self.download("metadata.json", self.folder)
        with self.assertRaisesRegex(FileNotFoundError, "1 train recordings are missing"):
            load_recordings(PIANO, "train", 60)


class ScoreTest(unittest.TestCase):
    def test_pairs_hits_on_the_same_key(self):
        for name, played, predicted, pairs in (
            ("other keys", [(1, 60), (1.01, 62)], [(1.012, 60), (1.0, 64)], [(0, 0)]),
            ("closest", [(1, 60), (1.04, 60)], [(1.041, 60), (1.001, 60)], [(0, 1), (1, 0)]),
            # Pairing the closest two first would miss a hit.
            ("most", [(1, 60), (1.04, 60)], [(1.03, 60), (1.08, 60)], [(0, 0), (1, 1)]),
            ("exactly the tolerance", [(373.475, 60)], [(373.525, 60)], [(0, 0)]),
        ):
            with self.subTest(name):
                played, predicted = (
                    [Hit(*hit, 64) for hit in side] for side in (played, predicted)
                )
                self.assertEqual(
                    match_hits(played, predicted, 0.05),
                    [(played[a], predicted[b]) for a, b in pairs],
                )

    def test_chance_rises_with_playing_speed(self):
        # Hits 145 ms apart, about 6.9 per second. A 50 ms window covers 100 of every 145 ms.
        played = [Hit(4.6 + 0.145 * n, pad, 64) for n in range(100) for pad in range(36, 52)]
        late = [hit._replace(time_s=hit.time_s + 0.07) for hit in played]
        row = _score([(played, late)])
        self.assertLess(row["f1_50ms"], 0.01)
        self.assertAlmostEqual(row["chance_50ms"], 100 / 145, delta=0.06)
        self.assertAlmostEqual(row["chance_10ms"], 20 / 145, delta=0.03)

    def test_compares_the_errors_on_hits_that_every_run_found(self):
        played = [Hit(second, 60, 64) for second in range(1, 5)]

        def find(*errors_ms):
            return [
                hit._replace(time_s=hit.time_s + error / 1000)
                for hit, error in zip(played, errors_ms)
                if error is not None
            ]

        # The slow run misses the hit that the fast one gets most wrong.
        runs = {
            "fast": {"a": (played, find(1, -3, 40, 2)), "b": (played, find(5))},
            "slow": {"a": (played, find(6, -30, None, 7)), "b": (played, [])},
        }
        self.assertEqual(shared_errors(runs)[0], 3)
        np.testing.assert_allclose(list(shared_errors(runs)[1].values()), [2, 7])

    def test_scores_each_recording_and_all_together(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve() / "local"
        self.enterContext(patch("shared.runs.LOCAL", root))
        piano = root / "runs" / "piano"
        played = [Hit(second, 60, 70 + 2 * second) for second in range(1, 5)]
        # Two notes of the first recording are 15 ms early. The second is 30 ms late.
        early = [Hit(hit.time_s - 0.015 * (hit.time_s < 3), 60, 60) for hit in played]
        late = [Hit(hit.time_s + 0.03, 60, 74) for hit in played[:2]]
        for name, notes, found in (
            ("a", played, early),
            ("b", played[:2], [*late, Hit(2.5, 62, 1), Hit(3.5, 60, 1)]),
        ):
            (piano / name).mkdir(parents=True)
            write_hits(piano / name / "played.csv", notes)
            write_hits(piano / name / "predicted.csv", found)

        rows = score_run(read_runs([piano])["piano"])

        self.assertEqual(
            {name: row["played"] for name, row in rows.items()}, {"a": 4, "b": 2, "all": 6}
        )
        for name, expected in {
            "a": (4 / 8, 1, 1),
            "b": (0, 0, 4 / 6),
            "all": (4 / 14, 8 / 14, 12 / 14),
        }.items():
            found = [rows[name][f"f1_{ms}ms"] for ms in (10, 20, 50)]
            np.testing.assert_allclose(found, expected, err_msg=name)
        found = [rows["all"][f"found_{ms}ms"] for ms in (5, 10, 20, 50)]
        np.testing.assert_allclose(found, [2 / 6, 2 / 6, 4 / 6, 1])
        names = ("missed", "false", "false_in_pauses")
        self.assertEqual([rows["b"][name] for name in names], [0, 2, 1])
        self.assertEqual([rows["a"][name] for name in names], [0, 0, 0])
        self.assertAlmostEqual(rows["a"]["median_error_ms"], 7.5)
        self.assertAlmostEqual(rows["a"]["median_early_or_late_ms"], -7.5)
        self.assertAlmostEqual(rows["all"]["median_error_ms"], 15)
        self.assertAlmostEqual(rows["all"]["mean_velocity_error"], (12 + 14 + 16 + 18 + 2) / 6)
        self.assertAlmostEqual(rows["all"]["middle_velocity_error"], (2 + 2 + 4 + 2) / 6)

        (root / "runs" / "other" / "a").mkdir(parents=True)
        (root / "runs" / "other" / "b").mkdir()
        # The other run has as many notes, but at other times.
        for name, notes in (("a", played), ("b", played[1:3])):
            for file in ("played.csv", "predicted.csv"):
                write_hits(root / "runs" / "other" / name / file, notes)
        with self.assertRaisesRegex(ValueError, "recordings differ"):
            print_scores([piano, root / "runs" / "other"])
