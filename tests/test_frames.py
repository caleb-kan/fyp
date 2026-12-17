import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class FrameExportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        package = Path(__file__).resolve().parents[1] / "fyp"
        shutil.copytree(
            package, self.root / "fyp", ignore=shutil.ignore_patterns("__pycache__")
        )
        self.runs = self.root / "local" / "runs"
        self.runs.mkdir(parents=True)
        self.output = self.runs / "take01-frames"

    def make_clip(self, name="clip.mkv", codec="ffv1", *options):
        self.video = self.root / name
        source = ["-f", "lavfi", "-i", "testsrc=size=32x16:rate=10"]
        timing = ["-frames:v", "3", "-vf", "setpts=N*N+5", "-fps_mode", "passthrough"]
        command = ["ffmpeg", "-v", "error", *source, *timing, "-c:v", codec, *options]
        subprocess.run([*command, self.video], check=True)

    def run_cli(self, operation="frames", *, output=None, expected_code=0):
        if output is None:
            output = self.output.relative_to(self.root)
        command = [sys.executable, "-m", "fyp", operation, self.video, output]
        result = subprocess.run(command, cwd=self.root, check=False, capture_output=True)
        self.assertEqual(result.returncode, expected_code, result.stderr)
        return result

    def test_both_commands_reject_outputs_outside_runs(self):
        self.make_clip()
        for operation in ("frames", "video"):
            for path in ("local/runs/../../outside", self.root / "outside"):
                with self.subTest(operation=operation, path=path):
                    result = self.run_cli(operation, output=path, expected_code=2)
                    self.assertIn(b"local/runs/", result.stderr)
                    self.assertFalse((self.root / "outside").exists())
        self.assertEqual(list(self.runs.iterdir()), [])

    def test_symlinked_runs_directory_is_rejected(self):
        self.make_clip()
        self.runs.rmdir()
        self.runs.symlink_to(self.root, target_is_directory=True)
        self.run_cli(expected_code=2)
        self.assertFalse(self.output.exists())

    def test_irregular_timestamps(self):
        self.make_clip()
        self.run_cli()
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
        retry = self.run_cli(expected_code=2)
        self.assertIn(b"already exists", retry.stderr)
        self.assertEqual(manifest.read_text(), "keep")

    def test_truncated_clip_leaves_no_output(self):
        self.make_clip()
        self.video.write_bytes(self.video.read_bytes()[:-50])
        self.run_cli(expected_code=2)
        self.assertFalse(self.output.exists())

    def test_mov_missing_last_packet_leaves_no_output(self):
        self.make_clip("clip.mov", "png", "-movflags", "faststart")
        fields = ["-show_entries", "packet=pos", "-of", "csv=p=0"]
        positions = subprocess.check_output(["ffprobe", "-v", "error", *fields, self.video])
        with self.video.open("r+b") as clip:
            clip.truncate(int(positions.splitlines()[-1]))
        self.run_cli(expected_code=2)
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
        self.run_cli()
        self.assertEqual(
            (self.output / "frames.csv").read_text().splitlines(),
            ["filename,pts,time_base", "00000001.png,0,1/1000", "00000002.png,300,1/1000"],
        )
