# Music as a Testbed for Visual Perception of Fast Human Motion

Can a camera tell which notes a musician plays and when? The first experiment
measures how accurately [WiLoR](https://rolpotamias.github.io/WiLoR/) tracks
a fingertip in ordinary video, and whether it gets worse as the finger taps
faster. Measuring note timing comes later, with synchronized MIDI.

The pilot has four steps:

1. **Record** short clips of one finger tapping between two marks.
2. **Label** the fingertip by hand in 10 frames of each clip.
3. **Track** the hand in every frame with WiLoR on the DoC GPU cluster.
4. **Evaluate** WiLoR by comparing its fingertip with the labels at each speed.

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
this from the repository root.

```sh
uv sync --locked
```

The tests also need FFmpeg (`brew install ffmpeg`). They make their own clips.

```sh
uv run python -m unittest
```

## 1. Record

Put two small marks on a table, about as far apart as two drum pads. Fix the
phone in landscape at an angle that shows both marks and the whole hand. Don't
move it or change the lighting between clips.

On an iPhone, choose HD at 60 fps. In Settings > Camera > Record Video, turn
off HDR Video, Auto FPS and Enhanced Stabilization, which change the colors,
frame rate or framing. Bright light shortens the exposure and reduces blur.

Tap the marks in turn with one index finger. Keep the other hand out of view.
Record nine clips, each with about 6 seconds of tapping. Make three at each
speed:

- `slow` is 1 tap per second, with a metronome at 60 bpm.
- `fast` is 3 taps per second, with a metronome at 180 bpm.
- `fastest` is as fast as you can still hit the marks, without a metronome.

Go through the three speeds in turn, three times, so that tiredness and lighting
affect them equally. Rest between clips.

Trim each clip so that it starts and ends midway between two taps. That way the
tap rate is right, the finger covers neither mark in the first frame and every
frame shows tapping. Save it in `local/inputs/`, the only folder that the
commands read videos from. Name it by speed and number, from `slow-1.mov` to
`fastest-3.mov`.

## 2. Label

Watch the clip and count the taps, in slow motion if they're hard to follow.
Label it before looking at any predictions.

```sh
uv run python -m hand_tracking label local/inputs/slow-1.mov local/runs/slow-1-labels --taps 6
```

A window asks for the two marks, then the fingertip in 10 frames. Click the
very end of the finger, adjust it in the magnified view and press space. If the
fingertip is blurred, click the middle of the blur, which is where it was
halfway through the exposure. Clicking one end would make fast tapping look less
accurate than it is.

Press U only if you can't find the fingertip, B to go back or Q to stop without
saving.

The frames are picked at random, one from each tenth of the clip, so nobody
chooses easy ones. Three come up twice to show how consistent the clicks are.

## 3. Track

```sh
gpu/track_on_cluster.sh local/inputs/*
```

This uploads the clips, waits for a GPU and saves the results in `local/runs/`.
It then deletes all clips and results from the cluster. If it stops early, they
stay there until the next successful run, so run it again. Clips that already
have results are skipped. Allow up to an hour for all nine clips, plus any time
spent waiting for a GPU, and keep the Mac awake.

Watch `overlay.mp4` in each run to check the predicted hand. The index
fingertip is yellow.

## 4. Evaluate

```sh
uv run python -m hand_tracking evaluate local/runs/pilot {slow,fast,fastest}-{1,2,3}
```

This prints one row per clip and one per speed, and saves these files in
`local/runs/pilot/`:

- `summary.csv` holds the printed table.
- `errors.csv` lists the labeled and predicted fingertip in every measured frame.
- `best.png` and `worst.png` show the smallest and largest errors. The label is
  a magenta cross.

| Column | Meaning |
|---|---|
| `taps_per_s` | The taps you counted divided by the clip length |
| `frames` | All frames in the clip |
| `detected_pct` | Percentage of all frames with a predicted hand |
| `extra_hand_frames` | Frames with more than one hand, where the most confident is used |
| `unclear` | Labeled frames where you couldn't see the fingertip |
| `missed` | Labeled frames with a clear fingertip but no prediction |
| `measured` | Labeled frames with both |
| `median_px`, `max_px` | Distance between the label and the prediction |
| `median_gap` | The median distance as a fraction of the gap between the marks, or blank if a mark was unclear |
| `repeat_px` | Median distance between two clicks on the same frame |

The medians leave out unclear and missed frames, so compare those counts between
speeds too. An error close to `repeat_px` is too small to tell apart from
labeling noise.
Comparing predicted 2D joints with hand-made labels follows the HInt benchmark
in [HaMeR](https://arxiv.org/abs/2312.05251).

## Predictions

Each tracked clip has a folder in `local/runs/` with three data files.

- `frames.csv` lists every frame from 1, with its timestamp and number of hands.
  Multiply `pts` by `time_base` to get seconds.
- `landmarks.csv` has 21 joints per hand, using the 2D positions that WiLoR
  itself is trained and tested on. `x_px` and `y_px` count from the center of the
  top left pixel, as in the labels. Joints 4, 8, 12, 16 and 20 are the
  fingertips from thumb to little finger. `hand` only identifies a detection
  within its frame.
- `source.sha256` identifies the video, so labels can't be compared with
  predictions from a different one.

## Cluster

`gpu/track_on_cluster.sh` connects to the `gpucluster2` host in your SSH config.
It keeps the code, model files and Python environment in a
[workspace](https://systems.pages.doc.ic.ac.uk/gpucluster/step2.html) named
`fyp`, on the storage the department recommends for GPU jobs. It uses a T4 by
default. Set `CLUSTER_PARTITION=a30` to use another GPU type, or `CLUSTER_HOST`
to use another login server. Predictions differ slightly between GPU types, so
use one type for every clip in an experiment.

To set up a new account, run this once on `gpucluster2`. It creates the
workspace for a year and installs uv in it.

```sh
ws_allocate fyp 365
curl -LsSf https://astral.sh/uv/install.sh |
    env UV_UNMANAGED_INSTALL="$(ws_find fyp)/local/bin" sh
```

The first run downloads WiLoR and its weights, checks their hashes, then asks
for `MANO_RIGHT.pkl`. Get it from [MANO](https://mano.is.tue.mpg.de/) under your
own license, copy it to the path in the message and run the command again.

## Code

The Python code is in `hand_tracking/`, with one file for each command.

- `label.py` shows the frames and records the clicks.
- `track.py` runs WiLoR on a clip and saves the predictions.
- `evaluate.py` compares the labels with the predictions.
- `runs.py` creates run folders and saves each one only once it's complete.
- `models/` downloads WiLoR and runs it on images.
- `video/` decodes video and draws the overlay.

`gpu/` holds the cluster scripts and the GPU environment.

## Privacy

Recordings, labels, model files and results belong in `local/`, which Git
ignores. WiLoR and MANO have their own licenses.
