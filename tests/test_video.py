import csv
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import av
import numpy as np

from fyp.models.wilor import Hand, project
from fyp.pipeline import process_video
from fyp.video.frames import display_image, export_frames


class VideoTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        local = self.root / "local"
        self.enterContext(patch("fyp.video.frames.LOCAL", local))
        self.runs = local / "runs"
        self.runs.mkdir(parents=True)
        self.output = self.runs / "output"
        self.load = self.enterContext(patch("fyp.pipeline.load_wilor"))
        self.load.return_value.side_effect = lambda images: [[] for _ in images]

    def clip(self, *options, name="clip.mov", codec="png", pts="N*N+5"):
        path = self.root / name
        source = ["-f", "lavfi", "-i", "testsrc=size=96x64:rate=10"]
        timing = ["-frames:v", "3", "-vf", f"setpts={pts}", "-fps_mode", "passthrough"]
        subprocess.run(
            ["ffmpeg", "-v", "error", *source, *timing, "-c:v", codec, *options, path],
            check=True,
        )
        return path

    def rotate_and_mirror(self, video):
        rotated = self.root / "phone.mov"
        options = ["-display_rotation", "90", "-display_hflip"]
        command = ["ffmpeg", "-v", "error", *options, "-i", video, "-c", "copy", rotated]
        subprocess.run(command, check=True)
        return rotated

    def test_variable_timing_misses_and_partial_batch(self):
        video = self.clip("-video_track_timescale", "1000")
        xyz = np.tile([0.0, 0.0, 2.0], (21, 1))
        xyz[8] = [0.5, -0.25, 1.0]
        xy = project(xyz, np.array([96, 64]), 40)
        left = Hand("left", 0.8, xyz, xy)
        right = Hand("right", 0.9, xyz, xy)
        infer = self.load.return_value
        infer.side_effect = [[[left, right], []], [[right]]]

        self.assertEqual(process_video(video, self.output, batch_size=2), (2, 3))

        self.load.assert_called_once_with()
        self.assertEqual([len(call.args[0]) for call in infer.call_args_list], [2, 1])
        with (self.output / "frames.csv").open() as manifest:
            self.assertEqual(
                list(csv.reader(manifest))[1:],
                [
                    ["1", "500", "1/1000", "2"],
                    ["2", "600", "1/1000", "0"],
                    ["3", "900", "1/1000", "1"],
                ],
            )
        with (self.output / "landmarks.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 63)
        self.assertEqual({row["frame"] for row in rows}, {"1", "3"})
        self.assertEqual([row["side"] for row in rows[8::21]], ["left", "right", "right"])
        self.assertEqual([row["hand"] for row in rows[8::21]], ["1", "2", "1"])
        tip = rows[8]
        self.assertEqual(tip["joint"], "8")
        self.assertEqual(
            [float(tip[k]) for k in ("x_px", "y_px", "x", "y", "z")], [68, 22, 0.5, -0.25, 1]
        )
        with av.open(str(self.output / "overlay.mp4")) as overlay:
            frames = list(overlay.decode(video=0))
            self.assertEqual(
                [f.pts * f.time_base for f in frames], [0, Fraction(1, 10), Fraction(2, 5)]
            )
            red, green, blue = frames[0].to_ndarray(format="rgb24")[22, 68]
            self.assertTrue(red > 180 and green > 150 and blue < 100)

    def test_rotated_and_mirrored_video_without_detections(self):
        video = self.clip()
        process_video(self.rotate_and_mirror(video), self.output)
        images = self.load.return_value.call_args.args[0]
        with av.open(str(video)) as original:
            image = next(original.decode(video=0)).to_ndarray(format="bgr24")
        np.testing.assert_array_equal(images[0], np.rot90(image)[:, ::-1])
        with av.open(str(self.output / "overlay.mp4")) as overlay:
            self.assertEqual(
                [(f.width, f.height) for f in overlay.decode(video=0)], [(64, 96)] * 3
            )
        self.assertEqual(len((self.output / "landmarks.csv").read_text().splitlines()), 1)

    def test_export_matches_model_inputs_for_rotated_and_mirrored_video(self):
        video = self.rotate_and_mirror(self.clip("-video_track_timescale", "1000"))
        export = self.runs / "frames"
        export_frames(video, export)
        process_video(video, self.output, batch_size=3)

        images = self.load.return_value.call_args.args[0]
        with (export / "frames.csv").open() as file:
            pngs = list(csv.DictReader(file))
        with (self.output / "frames.csv").open() as file:
            frames = list(csv.DictReader(file))
        self.assertEqual(len(images), 3)
        for png, frame, image in zip(pngs, frames, images, strict=True):
            self.assertEqual(png["pts"], frame["pts"])
            self.assertEqual(png["time_base"], frame["time_base"])
            with av.open(str(export / png["filename"])) as source:
                pixels = next(source.decode(video=0)).to_ndarray(format="bgr24")
            np.testing.assert_array_equal(pixels, image)

    def test_bt709_input_respects_color_range(self):
        for color_range, expected in (("MPEG", [0, 216, 0]), ("JPEG", [8, 203, 0])):
            with self.subTest(color_range=color_range):
                frame = av.VideoFrame(16, 16, "yuv444p")
                frame.colorspace = av.video.reformatter.Colorspace.ITU709
                frame.color_range = av.video.reformatter.ColorRange[color_range]
                for plane, value in zip(frame.planes, (145, 54, 34), strict=True):
                    plane.update(bytes([value]) * plane.buffer_size)

                np.testing.assert_allclose(display_image(frame)[0, 0], expected, atol=2)

    def test_trimmed_video_keeps_visible_duration(self):
        video = self.clip(
            "-output_ts_offset", "-0.6", "-avoid_negative_ts", "disabled", "-use_editlist", "1"
        )
        process_video(video, self.output)
        with av.open(str(self.output / "overlay.mp4")) as overlay:
            stream = overlay.streams.video[0]
            self.assertEqual(stream.frames, 2)
            self.assertEqual(stream.duration * stream.time_base, Fraction(2, 5))

    def test_incomplete_video_leaves_no_output(self):
        for video in (
            self.clip("-movflags", "faststart"),
            self.clip(name="clip.mkv", codec="ffv1"),
        ):
            with self.subTest(video=video):
                with av.open(str(video)) as source:
                    packets = [p.pos for p in source.demux(video=0) if p.size]
                with video.open("r+b") as file:
                    file.truncate(packets[-1])
                with av.logging.Capture(), self.assertRaises((ValueError, av.FFmpegError)):
                    process_video(video, self.output)
                self.assertFalse(self.output.exists())

    def test_truncated_mjpeg_packet_leaves_no_output(self):
        video = self.clip("-movflags", "faststart", codec="mjpeg")
        with video.open("r+b") as file:
            file.truncate(video.stat().st_size - 2)
        for operation in (export_frames, process_video):
            with self.subTest(operation=operation.__name__):
                output = self.runs / operation.__name__
                with av.logging.Capture(), self.assertRaises((ValueError, av.FFmpegError)):
                    operation(video, output)
                self.assertFalse(output.exists())

    def test_invalid_depth_cannot_produce_pixel_coordinates(self):
        for depth in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                xyz = np.ones((21, 3))
                xyz[8, 2] = depth
                project(xyz, np.array([96, 64]), 40)

    def test_duplicate_timestamps_leave_no_output(self):
        video = self.clip(name="repeated.mkv", codec="ffv1", pts="0")
        with self.assertRaisesRegex(ValueError, "increase strictly"):
            process_video(video, self.output)
        self.assertFalse(self.output.exists())

    def test_invalid_batch_size_does_not_load_the_model(self):
        video = self.clip()
        with self.assertRaisesRegex(ValueError, "Batch size"):
            process_video(video, self.output, batch_size=0)
        self.load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_unsafe_run_names_are_rejected_before_inference(self):
        video = self.clip()
        for name in ("..", ".hidden", "a/b", "a\\b", "invalid name"):
            output = self.runs / name
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "local/runs/"):
                process_video(video, output)
        self.load.assert_not_called()
        self.assertEqual(list(self.runs.iterdir()), [])

    def test_broken_output_symlink_is_preserved(self):
        video = self.clip()
        target = self.root / "missing"
        self.output.symlink_to(target)
        with self.assertRaises(FileExistsError):
            process_video(video, self.output)
        self.assertEqual(self.output.readlink(), target)
        self.assertFalse(target.exists())
        self.load.assert_not_called()

    def test_failed_publish_releases_the_run_name(self):
        video = self.clip()
        with (
            patch.object(Path, "replace", side_effect=OSError("rename failed")),
            self.assertRaisesRegex(OSError, "rename failed"),
        ):
            export_frames(video, self.output)
        self.assertEqual(list(self.runs.iterdir()), [])
        export_frames(video, self.output)
        self.assertTrue((self.output / "frames.csv").is_file())

    def test_failed_run_never_publishes_or_replaces_output(self):
        video = self.clip()
        self.load.return_value.side_effect = [[[], []], RuntimeError("inference failed")]
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            process_video(video, self.output, batch_size=2)
        self.assertEqual(list(self.runs.iterdir()), [])
        self.output.mkdir()
        saved = self.output / "frames.csv"
        saved.write_text("keep")
        with self.assertRaises(FileExistsError):
            process_video(video, self.output)
        self.assertEqual(saved.read_text(), "keep")
        self.load.assert_called_once_with()
