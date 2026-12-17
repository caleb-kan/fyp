# Music as a Testbed for Visual Perception of Fast Human Motion

Can a camera tell which notes a musician plays and when? The first experiment
uses short RGB videos to see how accurately one camera can track a fingertip
as the player speeds up. Measuring note timing will require synchronized MIDI
from the instrument.

## Project structure

- `fyp/models/` prepares the model files and runs WiLoR on batches of images.
- `fyp/video/` decodes video, exports frames for labeling, and draws the overlay.
- `fyp/pipeline.py` runs the model on a video and saves the predictions.
- `gpu/` defines the Linux GPU environment and checks the WiLoR image demo.
- `tests/` checks setup, frame export, and video processing without a GPU.

Run `python -m fyp --help` from the repository root in either environment.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), curl and
[FFmpeg](https://ffmpeg.org/download.html) 6 or newer with ffprobe. On macOS,
the pinned MediaPipe version requires Apple silicon. Install any missing tools
with `brew install uv ffmpeg`. From the repository root, run

```sh
uv sync --locked
uv run --locked python -m fyp setup
uv run --locked python -m unittest
```

uv manages Python 3.12. The setup script downloads a [MediaPipe hand model and
sample](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python)
and checks that it finds 21 landmarks on one hand. The tests generate their
own clips. They run without a camera, a GPU or personal recordings.

Put your recordings in `local/inputs/`. Both `frames` and `video` need a new
directory directly under `local/runs/`, such as `local/runs/take01`. Start the
name with an ASCII letter or digit. The rest can also include periods,
hyphens and underscores. Both commands reject symbolic links in the output path.

## Export frames for manual labeling

Skip this step if you only need WiLoR.

```sh
uv run --locked python -m fyp frames local/inputs/take01.mov local/runs/take01-frames
```

The exporter and WiLoR use the same decoder, so the PNGs match the images
seen by the model. For each row in `frames.csv`, multiply `pts` by `time_base`
to get the original presentation time in seconds. Both commands reject missing
or non-increasing timestamps and check for missing MOV or MP4 packets when
the file provides a count.

## Run WiLoR on Linux

Use x86-64 Linux with glibc 2.28 or newer, an NVIDIA driver that supports
CUDA 12.8, and OpenGL 4.1 with EGL. Install Git, curl and uv. Prepare the separate
environment on a lab workstation with space for PyTorch, CUDA and 2.6 GB of
model files.

```sh
uv sync --project gpu --locked
uv run --project gpu --locked python -m fyp setup --wilor
```

The script downloads [WiLoR](https://github.com/rolpotamias/WiLoR/tree/fcb911312a38fa8badd30d9656a167485d61b8f9)
and the authors' [checkpoints](https://huggingface.co/spaces/rolpotamias/WiLoR/tree/99fe3d7acff8104ecca1055df7467709506c2fa6/pretrained_models).
It checks their SHA-256 hashes. Obtain [MANO](https://mano.is.tue.mpg.de/)
under your own license and put `MANO_RIGHT.pkl` in `local/WiLoR/mano_data/`.

On the GPU machine, run `./gpu/check.sh`. It checks CUDA, runs the upstream
demo on `test1.jpg` and checks for a new overlay and mesh in `local/runs/`.
Inspect the overlay to see whether the mesh lines up with the fingers.

## Process a video

On a GPU node, run this from the repository root. Choose a new name under
`local/runs/` for each run.

```sh
gpu/.venv/bin/python -m fyp video local/inputs/take01.mov local/runs/take01
```

The detector and WiLoR load once. The script reads eight frames at a time
and reconstructs up to 16 hands per model call. Use `--batch-size 4` for
a smaller frame batch. No intermediate images are written.

- `overlay.mp4` shows the predicted hands with yellow dots on the index
  fingertips. Playback starts at zero and keeps the original frame intervals.
  The video has no audio.
- `frames.csv` lists every frame starting at 1, its original `pts` and
  `time_base`, and the number of detected hands. A zero means no detection.
- `landmarks.csv` contains 21 rows per detected hand. Join on `frame` for
  timing. The `hand` number only identifies a detection within that frame.
  `side` is the predicted left or right hand. `confidence` is the detector score.

For the index fingertip, select `joint = 8` and use `x_px` and `y_px` in
the displayed image. The origin is the top left. The other fingertips are
4 (thumb), 12 (middle), 16 (ring), and 20 (little finger). The 3D coordinates
`x`, `y`, and `z` are estimates in WiLoR's camera frame. Check the overlay
for errors, especially when fingers overlap or move quickly.

## Keep data private

Keep recordings, labels, model files and results under `local/`. Git ignores
that directory. Check `git status` before committing. Only load checkpoints
from trusted sources. The original licenses apply to each download.
