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
| `pad_hits/` | Records finger pads over MIDI, matches them to the video and scores predicted hits |
| `hand_tracking/` | Tracks hands with [WiLoR](https://rolpotamias.github.io/WiLoR/), a 3D hand model, and checks its fingertips on piano notes labeled by hand |
| `hit_finding/` | Finds piano notes in video with a small network trained on [PianoVAM](https://arxiv.org/abs/2509.08800), a public set of piano videos with MIDI, and compares its timing on soft, fast and quickly repeated notes |
| `gpu/` | Runs WiLoR and the training on a GPU cluster |

Finding hits on finger pads is the next step.

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and FFmpeg,
then run this from the root of the repository:

```sh
uv sync --locked
uv run python -m unittest
```

Recordings, labels, model files and results stay in `local/`, which Git ignores.
WiLoR, the MANO hand model it needs and PianoVAM have their own licenses.
