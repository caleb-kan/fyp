import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from hand_tracking import LOCAL


def run_directory(path: Path) -> Path:
    runs = LOCAL / "runs"
    match = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", path.name)
    if path.absolute().parent != runs or not match:
        raise ValueError(
            "Use local/runs/<name>. Start with an ASCII letter or digit, "
            "then use letters, digits, periods, hyphens or underscores."
        )
    if LOCAL.is_symlink() or runs.is_symlink():
        raise ValueError("Expected local/ and local/runs/ to be real directories")
    return runs / match.group()


@contextmanager
def new_run(output: Path) -> Iterator[Path]:
    output = run_directory(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists at {output}")

    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        yield Path(tmp)
        # Reserve the name exclusively before publishing the completed directory.
        output.mkdir(mode=0o700)
        try:
            Path(tmp).replace(output)
        except OSError:
            output.rmdir()
            raise


@contextmanager
def video_run(video: Path, output: Path) -> Iterator[Path]:
    """Create a run that records which video it came from."""
    if not video.is_file():
        raise ValueError(f"Expected a local video file, got {video}")
    with new_run(output) as tmp:
        with video.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        (tmp / "source.sha256").write_text(f"{digest}  {video.name}\n")
        yield tmp
