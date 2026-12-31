import csv
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import av
import numpy as np

from hand_tracking.track import track_video
from hand_tracking.wilor import Hand, crop_to_image
from shared.frames import display_image, frame_times, frames_between


class TrackTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        local = self.root / "local"
        self.enterContext(patch("shared.runs.LOCAL", local))
        self.runs = local / "runs"
        self.runs.mkdir(parents=True)
        self.inputs = local / "inputs"
        self.inputs.mkdir()
        self.output = self.runs / "output"
        self.load = self.enterContext(patch("hand_tracking.track.load_wilor"))
        self.load.return_value.side_effect = lambda images: [[] for _ in images]

    def clip(self):
        path = self.inputs / "clip.mov"
        source = ["-f", "lavfi", "-i", "testsrc=size=96x64:rate=10", "-frames:v", "3"]
        subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "png", path], check=True)
        return path

    def rotate_and_mirror(self, video):
        rotated = self.inputs / "phone.mov"
        options = ["-display_rotation", "90", "-display_hflip"]
        command = ["ffmpeg", "-v", "error", *options, "-i", video, "-c", "copy", rotated]
        subprocess.run(command, check=True)
        return rotated

    def test_saves_every_hand_in_the_right_frame(self):
        video = self.clip()
        xy = np.tile([48.0, 32.0], (21, 1))
        xy[8] = [68, 22]
        left = Hand("left", 0.8, xy)
        right = Hand("right", 0.9, xy)
        infer = self.load.return_value
        infer.side_effect = [[[left, right], []], [[right]]]

        self.assertEqual(track_video(video, self.output, batch_size=2), (2, 3))

        self.load.assert_called_once_with()
        self.assertEqual([len(call.args[0]) for call in infer.call_args_list], [2, 1])
        with (self.output / "landmarks.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 63)
        self.assertEqual({row["frame"] for row in rows}, {"1", "3"})
        self.assertEqual([row["side"] for row in rows[8::21]], ["left", "right", "right"])
        self.assertEqual([row["hand"] for row in rows[8::21]], ["1", "2", "1"])
        tip = rows[8]
        self.assertEqual(tip["joint"], "8")
        self.assertEqual([float(tip["x_px"]), float(tip["y_px"])], [68, 22])

    def test_rotated_and_mirrored_video_without_detections(self):
        video = self.clip()
        track_video(self.rotate_and_mirror(video), self.output)
        images = self.load.return_value.call_args.args[0]
        with av.open(str(video)) as original:
            image = next(original.decode(video=0)).to_ndarray(format="bgr24")
        np.testing.assert_array_equal(images[0], np.rot90(image)[:, ::-1])
        self.assertEqual(len((self.output / "landmarks.csv").read_text().splitlines()), 1)

    def test_bt709_input_respects_color_range(self):
        for color_range, expected in (("MPEG", [0, 216, 0]), ("JPEG", [8, 203, 0])):
            with self.subTest(color_range=color_range):
                frame = av.VideoFrame(16, 16, "yuv444p")
                frame.colorspace = av.video.reformatter.Colorspace.ITU709
                frame.color_range = av.video.reformatter.ColorRange[color_range]
                for plane, value in zip(frame.planes, (145, 54, 34), strict=True):
                    plane.update(bytes([value]) * plane.buffer_size)

                np.testing.assert_allclose(display_image(frame)[0, 0], expected, atol=2)

    def test_frames_do_not_stay_in_memory(self):
        frame = av.VideoFrame.from_ndarray(np.zeros((64, 64), np.uint8), "gray")
        before = sys.getrefcount(frame)
        display_image(frame)
        self.assertEqual(sys.getrefcount(frame), before)

    def test_cut_off_video_is_rejected(self):
        video = self.inputs / "clip.mkv"
        source = ["-f", "lavfi", "-i", "testsrc=size=96x64:rate=10", "-frames:v", "9"]
        subprocess.run(["ffmpeg", "-v", "error", *source, video], check=True)
        with video.open("r+b") as file:
            file.truncate(video.stat().st_size * 7 // 10)
        for read in (frame_times, lambda path: list(frames_between(path, 0, 9))):
            with av.logging.Capture(), self.assertRaises((ValueError, av.FFmpegError)):
                read(video)

    def test_joints_map_from_the_crop_to_the_image(self):
        joints = np.tile([0.25, -0.1], (21, 1))
        crop = {"box_center": np.array([300, 150]), "box_size": 200}
        for right, expected in ((1.0, [350, 130]), (0.0, [250, 130])):
            with self.subTest(right=right):
                xy = crop_to_image(joints, crop | {"right": right})
                np.testing.assert_allclose(xy, [expected] * 21)
        joints[8, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            crop_to_image(joints, crop | {"right": 1.0})

    def test_unsafe_outputs_are_rejected_before_inference(self):
        video = self.clip()
        for name in ("..", ".hidden", "a/b", "a\\b", "invalid name", "../../outside", "/tmp/x"):
            output = self.runs / name
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "local/runs/"):
                track_video(video, output)
        self.load.assert_not_called()
        self.assertEqual(list(self.runs.iterdir()), [])

    def test_videos_outside_inputs_are_rejected(self):
        video = self.clip().rename(self.root / "clip.mov")
        for path in (video, self.inputs / "../../clip.mov"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "local/inputs/"):
                track_video(path, self.output)
        self.load.assert_not_called()
        self.assertEqual(list(self.runs.iterdir()), [])

    def test_symlinked_runs_directory_is_rejected(self):
        video = self.clip()
        self.runs.rmdir()
        self.runs.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "real directories"):
            track_video(video, self.output)
        self.assertFalse(self.output.exists())

    def test_broken_output_symlink_is_preserved(self):
        video = self.clip()
        target = self.root / "missing"
        self.output.symlink_to(target)
        with self.assertRaises(FileExistsError):
            track_video(video, self.output)
        self.assertEqual(self.output.readlink(), target)
        self.assertFalse(target.exists())
        self.load.assert_not_called()

    def test_failed_publish_releases_the_run_name(self):
        video = self.clip()
        with (
            patch.object(Path, "replace", side_effect=OSError("rename failed")),
            self.assertRaisesRegex(OSError, "rename failed"),
        ):
            track_video(video, self.output)
        self.assertEqual(list(self.runs.iterdir()), [])
        track_video(video, self.output)
        self.assertTrue((self.output / "landmarks.csv").is_file())

    def test_failed_run_never_publishes_or_replaces_output(self):
        video = self.clip()
        self.load.return_value.side_effect = [[[], []], RuntimeError("inference failed")]
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            track_video(video, self.output, batch_size=2)
        self.assertEqual(list(self.runs.iterdir()), [])
        self.output.mkdir()
        saved = self.output / "landmarks.csv"
        saved.write_text("keep")
        with self.assertRaises(FileExistsError):
            track_video(video, self.output)
        self.assertEqual(saved.read_text(), "keep")
        self.load.assert_called_once_with()
