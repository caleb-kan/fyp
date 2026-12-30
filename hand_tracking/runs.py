import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from hand_tracking import LOCAL


def local_path(path: Path, folder: str) -> Path:
    """Accept only a simple name directly inside local/<folder>/."""
    parent = LOCAL / folder
    match = re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", path.name)
    if path.absolute().parent != parent or not match:
        raise ValueError(
            f"Use local/{folder}/<name>. Start with an ASCII letter or digit, "
            "then use letters, digits, periods, hyphens or underscores."
        )
    if LOCAL.is_symlink() or parent.is_symlink():
        raise ValueError(f"Expected local/ and local/{folder}/ to be real directories")
    return parent / match.group()


@contextmanager
def new_run(output: Path) -> Iterator[Path]:
    output = local_path(output, "runs")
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


def checksum(video: Path) -> str:
    with video.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@contextmanager
def video_run(video: Path, output: Path) -> Iterator[Path]:
    """Create a run that records which video it came from."""
    video = local_path(video, "inputs")
    with new_run(output) as tmp:
        (tmp / "source.sha256").write_text(f"{checksum(video)}  {video.name}\n")
        yield tmp


def check_same_video(*runs: Path) -> None:
    digests = {(run / "source.sha256").read_text().split()[0] for run in runs}
    if len(digests) > 1:
        names = " and ".join(run.name for run in runs)
        raise ValueError(f"{names} come from different videos")
