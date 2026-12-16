import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

LOCAL = Path(__file__).resolve().parents[1] / "local"
WILOR_REV = "fcb911312a38fa8badd30d9656a167485d61b8f9"
WEIGHTS = (
    "https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/"
    "99fe3d7acff8104ecca1055df7467709506c2fa6/pretrained_models"
)


def verify(path: Path, sha256: str) -> None:
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {path}. Check the file before retrying.")


def fetch(path: Path, url: str, sha256: str) -> None:
    if path.exists():
        verify(path, sha256)
        return
    print(f"Downloading {path.name}", flush=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        download = Path(temp) / path.name
        subprocess.run(
            ["curl", "-q", "-fsSL", "--proto", "=https", "--retry", "2", "-o", download, url],
            check=True,
        )
        verify(download, sha256)
        path.hardlink_to(download)


def check_mediapipe() -> None:
    import mediapipe as mp

    model = LOCAL / "hand_landmarker.task"
    sample = LOCAL / "right_hands.jpg"
    fetch(
        model,
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
        "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    )
    fetch(
        sample,
        "https://storage.googleapis.com/mediapipe-assets/right_hands.jpg",
        "4b5134daa4cb60465535239535f9f74c2842aba3aa5fd30bf04ef5678f93d87f",
    )
    with mp.tasks.vision.HandLandmarker.create_from_model_path(str(model)) as detector:
        result = detector.detect(mp.Image.create_from_file(str(sample)))
    if not result.hand_landmarks or len(result.hand_landmarks[0]) != 21:
        raise ValueError("Expected 21 landmarks on the sample hand")
    print("MediaPipe detected 21 landmarks on the sample hand.")


def unpack_wilor(archive: Path, source: Path) -> None:
    root = f"WiLoR-{WILOR_REV}"
    with tarfile.open(archive) as tar:
        if not source.exists():
            with TemporaryDirectory(dir=source.parent) as temp:
                tar.extractall(temp, filter="data")
                (Path(temp) / root).rename(source)
            return

        # Check the original files without overwriting local edits or licensed data.
        for member in tar:
            if not member.isfile():
                continue
            path = source / Path(member.name).relative_to(root)
            with tar.extractfile(member) as original:
                if path.read_bytes() != original.read():
                    raise ValueError(f"{path} differs from the pinned WiLoR revision.")


def prepare_wilor() -> None:
    archive = LOCAL / "wilor.tar.gz"
    source = LOCAL / "WiLoR"
    fetch(
        archive,
        f"https://codeload.github.com/rolpotamias/WiLoR/tar.gz/{WILOR_REV}",
        "1cee4bbd31feb6ad98394099bd0066f057a7a848d9f03d8fe4c8fd7a7ebf209f",
    )
    unpack_wilor(archive, source)
    weights = source / "pretrained_models"
    fetch(
        weights / "detector.pt",
        f"{WEIGHTS}/detector.pt",
        "5ef3df44e42d2db52d4ffe91f83a22ce9925e2acc9abebf453f2c5d22e380033",
    )
    fetch(
        weights / "wilor_final.ckpt",
        f"{WEIGHTS}/wilor_final.ckpt",
        "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2",
    )
    print("Verified the WiLoR archive and both model files.")
    mano = source / "mano_data" / "MANO_RIGHT.pkl"
    if not mano.is_file():
        print(f"Before inference, place your licensed MANO file at {mano}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare local files and check MediaPipe.")
    parser.add_argument("--wilor", action="store_true", help="Prepare WiLoR instead (2.6 GB).")
    args = parser.parse_args()
    try:
        LOCAL.mkdir(mode=0o700, exist_ok=True)
        for folder in ("inputs", "runs"):
            (LOCAL / folder).mkdir(mode=0o700, exist_ok=True)
        if args.wilor:
            prepare_wilor()
        else:
            check_mediapipe()
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")
