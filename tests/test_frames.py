import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class FrameExportTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.video = tmp / "clip.mkv"
        self.output = tmp / "frames"
        source = ["-f", "lavfi", "-i", "testsrc=size=32x16:rate=10"]
        timing = ["-frames:v", "3", "-vf", "setpts=N*N+5", "-fps_mode", "passthrough"]
        subprocess.run(
            ["ffmpeg", "-v", "error", *source, *timing, "-c:v", "ffv1", self.video], check=True
        )
        script = Path(__file__).resolve().parents[1] / "scripts" / "frames.py"
        self.command = [sys.executable, script, self.video, self.output]

    def test_irregular_timestamps(self):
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
        self.output.mkdir()
        manifest = self.output / "frames.csv"
        manifest.write_text("keep")
        retry = subprocess.run(self.command, check=False, capture_output=True)
        self.assertNotEqual(retry.returncode, 0)
        self.assertIn(b"already exists", retry.stderr)
        self.assertEqual(manifest.read_text(), "keep")

    def test_truncated_clip_leaves_no_output(self):
        self.video.write_bytes(self.video.read_bytes()[:-50])
        export = subprocess.run(self.command, check=False, capture_output=True)
        self.assertNotEqual(export.returncode, 0)
        self.assertFalse(self.output.exists())
