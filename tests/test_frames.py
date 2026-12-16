import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class FrameExportTest(unittest.TestCase):
    def make_clip(self, name="clip.mkv", codec="ffv1", *options):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.video = tmp / name
        self.output = tmp / "frames"
        source = ["-f", "lavfi", "-i", "testsrc=size=32x16:rate=10"]
        timing = ["-frames:v", "3", "-vf", "setpts=N*N+5", "-fps_mode", "passthrough"]
        command = ["ffmpeg", "-v", "error", *source, *timing, "-c:v", codec, *options]
        subprocess.run([*command, self.video], check=True)
        script = Path(__file__).resolve().parents[1] / "scripts" / "frames.py"
        self.command = [sys.executable, script, self.video, self.output]

    def test_irregular_timestamps(self):
        self.make_clip()
        subprocess.run(self.command, check=True)
        manifest = self.output / "frames.csv"
        self.assertEqual(
            manifest.read_text().splitlines(),
            [
                "filename,pts,time_base",
                "00000001.png,500,1/1000",
                "00000002.png,600,1/1000",
                "00000003.png,900,1/1000",
            ],
        )
        self.assertEqual(
            sorted(image.name for image in self.output.glob("*.png")),
            ["00000001.png", "00000002.png", "00000003.png"],
        )

    def test_existing_output_is_untouched(self):
        self.make_clip()
        self.output.mkdir()
        manifest = self.output / "frames.csv"
        manifest.write_text("keep")
        retry = subprocess.run(self.command, check=False, capture_output=True)
        self.assertNotEqual(retry.returncode, 0)
        self.assertIn(b"already exists", retry.stderr)
        self.assertEqual(manifest.read_text(), "keep")

    def test_truncated_clip_leaves_no_output(self):
        self.make_clip()
        self.video.write_bytes(self.video.read_bytes()[:-50])
        export = subprocess.run(self.command, check=False, capture_output=True)
        self.assertNotEqual(export.returncode, 0)
        self.assertFalse(self.output.exists())

    def test_mov_missing_last_packet_leaves_no_output(self):
        self.make_clip("clip.mov", "png", "-movflags", "faststart")
        fields = ["-show_entries", "packet=pos", "-of", "csv=p=0"]
        positions = subprocess.check_output(["ffprobe", "-v", "error", *fields, self.video])
        with self.video.open("r+b") as clip:
            clip.truncate(int(positions.splitlines()[-1]))
        export = subprocess.run(self.command, check=False, capture_output=True)
        self.assertEqual(export.returncode, 2, export.stderr)
        self.assertFalse(self.output.exists())

    def test_mov_edit_list_keeps_only_visible_frames(self):
        # Shift the first of the three samples before the start of playback.
        trim = [
            "-output_ts_offset",
            "-0.6",
            "-avoid_negative_ts",
            "disabled",
            "-use_editlist",
            "1",
        ]
        self.make_clip("edited.mov", "png", *trim, "-video_track_timescale", "1000")
        subprocess.run(self.command, check=True)
        self.assertEqual(
            (self.output / "frames.csv").read_text().splitlines(),
            ["filename,pts,time_base", "00000001.png,0,1/1000", "00000002.png,300,1/1000"],
        )
