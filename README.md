# Music as a Testbed for Visual Perception of Fast Human Motion

Fast finger movements are hard for a camera to see. The moment a finger lands
lasts a few milliseconds. It can fall between two frames, blur, or be hidden by
the hand.

Music is a good way to study this. Instruments with MIDI record which key or pad
was hit, when and how hard, so there is a precise record to check the camera
against.

**The question:** as someone plays faster, what limits how well a camera can time
each hit, the frame rate or the type of camera?

## The idea

1. Film someone playing an instrument that records MIDI.
2. Find each hit using only the video.
3. Compare those hits with the MIDI: how many were missed, how many were false,
   and how many milliseconds out they were.
4. Repeat at lower frame rates, then with an event camera, which reports changes
   in brightness instead of taking frames.

## What works so far

| Folder | What it does |
|---|---|
| `pad_hits/` | Records finger pads over MIDI and matches the hits to the video |
| `hit_finding/` | Finds hits on piano keys or finger pads in video, and compares its timing on soft, fast and quickly repeated hits. The piano videos come from [PianoVAM](https://arxiv.org/abs/2509.08800), a public dataset with MIDI. Its video and MIDI are out of step, so one offset for each recording is measured with the MIDI and removed before scoring |
| `hand_tracking/` | Tracks hands with [WiLoR](https://rolpotamias.github.io/WiLoR/), a 3D hand model, and checks its fingertips on piano notes labeled by hand. This was a separate check, so it doesn't find hits |
| `shared/` | Reads videos, shows them in a window and saves results, for the folders above |
| `gpu/` | Runs the training and WiLoR on a GPU cluster |

The next step is to record finger pads at 240 frames per second.

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and FFmpeg 6.0
or newer, then run this from the root of the repository:

```sh
uv sync --locked
uv run python -m unittest
```

Recordings, labels, model files and results stay in `local/`, which Git ignores.
WiLoR, the MANO hand model it needs and PianoVAM have their own licenses.

## Repeat the piano study

This downloads the videos, trains a network at 60 frames per second and scores the
hits it finds. `prepare` needs curl. `find` needs Git and an x86-64 Linux machine with
an NVIDIA GPU, and `find --help` lists its other options.

```sh
uv run python -m hit_finding prepare
uv run --project gpu --locked python -m hit_finding find local/runs/piano-60 --fps 60
uv run python -m hit_finding score local/runs/piano-60
uv run python -m hit_finding effects local/runs/piano-60
```
