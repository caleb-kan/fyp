import hashlib
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hand_tracking.models.download import WILOR_REV, fetch, unpack_wilor


class DownloadTest(unittest.TestCase):
    def test_cached_file_is_verified_and_never_replaced(self):
        with TemporaryDirectory() as tmp, patch("subprocess.run") as download:
            model = Path(tmp) / "model"
            model.write_bytes(b"original")
            digest = hashlib.sha256(b"original").hexdigest()
            fetch(model, "https://example.org/model", digest)
            model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch(model, "https://example.org/model", digest)
            self.assertEqual(model.read_bytes(), b"changed")
            download.assert_not_called()

    def test_corrupt_download_does_not_leave_a_model(self):
        def bad_download(command, **kwargs):
            Path(command[command.index("-o") + 1]).write_bytes(b"partial")

        with TemporaryDirectory() as tmp, patch("subprocess.run", side_effect=bad_download):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch(Path(tmp) / "model", "https://example.org/model", "0" * 64)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_wilor_reuse_preserves_edits_and_extra_files(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "source.tar.gz"
            source = Path(tmp) / "WiLoR"
            config = Path(tmp) / "config.yaml"
            config.write_text("original")
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(config, f"WiLoR-{WILOR_REV}/config.yaml")
            unpack_wilor(archive, source)
            extra = source / "local.txt"
            extra.write_text("keep")
            unpack_wilor(archive, source)
            edited = source / "config.yaml"
            edited.write_text("edited")
            with self.assertRaisesRegex(ValueError, "config.yaml"):
                unpack_wilor(archive, source)
            self.assertEqual(edited.read_text(), "edited")
            self.assertEqual(extra.read_text(), "keep")
