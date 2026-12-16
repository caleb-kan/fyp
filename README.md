# Music as a Testbed for Visual Perception of Fast Human Motion

Can a camera tell which notes a musician plays and when? The first experiment
uses short RGB videos to see how accurately one camera can track a fingertip
as the player speeds up. Measuring note timing will require synchronized MIDI
from the instrument.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), curl and
[FFmpeg](https://ffmpeg.org/download.html) 6 or newer with ffprobe. On macOS,
the pinned MediaPipe version requires Apple silicon. Install any missing tools
with `brew install uv ffmpeg`. From the repository root, run

```sh
uv sync --locked
uv run --locked python scripts/setup.py
uv run --locked python -m unittest
```

uv manages Python 3.12. The setup script downloads a [MediaPipe hand model and
sample](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
and checks that it finds 21 landmarks on one hand. The tests generate their
own clips. They run without a camera, a GPU or personal recordings.

## Prepare a clip

Put a short video in `local/inputs/`. Use a fresh output directory for each run.

```sh
uv run --locked python scripts/frames.py local/inputs/take01.mov local/runs/take01
```

Each PNG has a row in `frames.csv`. Multiply `pts` by `time_base` to get the
original presentation time in seconds. Use the table to count missed detections.
The exporter rejects missing or non-increasing timestamps. For MOV and MP4
files, it also checks for missing video packets when the file provides a count.

## Run WiLoR on Linux

Use x86-64 Linux with glibc 2.28 or newer, an NVIDIA driver that supports
CUDA 12.8, and OpenGL 4.1 with EGL. Install Git, curl and uv. Prepare the separate
environment on a lab workstation with space for PyTorch, CUDA and 2.6 GB of
model files.

```sh
uv sync --project gpu --locked
uv run --project gpu --locked python scripts/setup.py --wilor
```

The script downloads [WiLoR](https://github.com/rolpotamias/WiLoR/tree/fcb911312a38fa8badd30d9656a167485d61b8f9)
and the authors' [checkpoints](https://huggingface.co/spaces/rolpotamias/WiLoR/tree/99fe3d7acff8104ecca1055df7467709506c2fa6/pretrained_models).
It checks their SHA-256 hashes. Obtain [MANO](https://mano.is.tue.mpg.de/)
under your own license and put `MANO_RIGHT.pkl` in `local/WiLoR/mano_data/`.

On the GPU machine, run `./gpu/check.sh`. It checks CUDA, runs the upstream
demo on `test1.jpg` and checks for a new overlay and mesh in `local/runs/`.
Inspect the overlay to see whether the mesh lines up with the fingers.

## Keep data private

Keep recordings, labels, model files and results under `local/`. Git ignores
that directory. Check `git status` before committing. Only load checkpoints
from trusted sources. The original licenses apply to each download.
