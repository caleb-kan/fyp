# Music as a Testbed for Visual Perception of Fast Human Motion

As someone plays finger pads faster, what limits how well a camera can time each
hit: the frame rate or the type of camera?

The project has two parts:

- **[Pad hits](#pad-hits)** is the main experiment. It films someone playing a
  MIDI pad controller, which records when each pad was hit and how hard.
  Predictions from video are scored against that recording.
- **[Hand tracking pilot](#hand-tracking-pilot)** is a small first test. It
  measures how accurately [WiLoR](https://rolpotamias.github.io/WiLoR/) tracks a
  fingertip in ordinary video, and whether it gets worse as the finger taps
  faster.

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
this from the repository root.

```sh
uv sync --locked
```

Results go in new folders in `local/runs/`, and no command overwrites an old one.
To redo a step, delete its folder first or use a new name.

The tests also need FFmpeg (`brew install ffmpeg`). They make their own clips.

```sh
uv run python -m unittest
```

## Pad hits

So far the code records, syncs and scores. Nothing predicts hits from video yet.

### 1. Record a take

Connect the pads to the Mac by USB. Keep Full Level off on an Akai MPD218,
because it gives every hit the same velocity.

On an iPhone, use Slo-mo at 1080p and 240 fps. If that isn't listed, choose High
Efficiency in Settings > Camera > Formats. Fix the phone in landscape with all
the pads in view.

1. Start recording the pads and wait until it says `Recording`. Don't touch them
   until the camera is filming.

   ```sh
   caffeinate -i uv run python -m pad_hits record local/runs/take-1-midi --device MPD218
   ```

   `caffeinate` stops the Mac from going to sleep during the take.

2. Start filming.
3. Choose one pad for syncing. Hit it twice, pause, then hit it three more times.
   Leave about half a second between hits and a full second for the pause.
4. Wait a second, then play. Use the sync pad at least 5 times, but keep fast
   rolls to the other pads, so you can tell its hits apart in the video.
5. Wait a second, then repeat step 3 on the same pad.
6. Stop filming, then press Ctrl+C.

Hit the sync pad about as hard as you play, because pads can take longer to
register soft hits. The uneven rhythm matters too. In an even one, a missed hit
could shift the whole take without anyone noticing.

The command saves the take, then tells you if it can't be synced. If a pad
registered an extra hit before, between or after the slow hits, delete that row
from `hits.csv` in the recording's folder. Otherwise record a new take.

It also counts hits on the same pad within 40 ms of each other, which may be one
hit that the pad registered twice. It doesn't remove them.

Copy the video to the Mac with Export Unmodified Original in Photos. An ordinary
export can include the slow motion, which changes when everything happens. Save
it in `local/inputs/`.

### 2. Sync

The phone and the Mac use different clocks, so this step converts the recorded
hits to video time. Play the video in QuickTime Player and note the time it shows
when the first slow hit lands. If it shows 00:02, use 2.

```sh
uv run python -m pad_hits sync local/inputs/take-1.mov local/runs/take-1-midi local/runs/take-1-hits --first-hit 2
```

Click the sync pad, then step to the first frame where the finger touches it.
You do this for the 10 slow hits, then for 5 random hits from the playing. The
first one starts a second or two early, so use S to get close. Press U if you
can't tell.

The slow hits set the clock. A straight line through them corrects both the
offset and any drift between the phone and the Mac. The 5 played hits don't
affect that line, so their distance from it is a fair test of the sync. The
command prints it as the sync error. It saves nothing if a slow hit is more than
10 ms out or the median played hit is.

The sync error can't show a mistake that is the same in every touch, such as
always marking one frame late.

The command also prints the video's real frame rate and the longest gap between
two frames. At 240 fps a normal gap is about 4 ms, so a much longer one means the
phone dropped frames.

`local/runs/take-1-hits/` then holds `hits.csv` with every hit in video time, and
`sync.csv` with the velocity and error of each touch you marked.

### 3. Score

```sh
uv run python -m pad_hits score local/runs/take-1-hits local/runs/take-1-predicted
```

The second folder needs two files. One is a `hits.csv` with `time_s`, `pad` and an
optional `velocity`, where `pad` is the pad's MIDI note number. The other is the
`source.sha256` of the video, which shows that both folders come from one video.

| Result | Meaning |
|---|---|
| `played`, `predicted` | Number of recorded and predicted hits, without the slow hits |
| `hits_per_s` | How fast the playing was |
| `f1_10ms`, `f1_20ms`, `f1_50ms` | F1 score when a prediction must be on the right pad and within 10, 20 or 50 ms |
| `chance_10ms` and so on | The same score after moving the predictions by random amounts, averaged over 200 tries |
| `missed`, `false` | Hits with no prediction and predictions with no hit, within 50 ms |
| `median_early_or_late_ms` | Median timing error, negative if predictions are early |
| `median_error_ms` | Median size of the timing error. Only pairs within 50 ms count, so even guesses score about 25 ms, or less in fast playing |
| `mean_velocity_error` | Average difference in velocity, from 0 to 127 |

Compare each F1 score with its chance score. In fast playing the hits are so
close together that a 50 ms window can match many of them by luck.

## Hand tracking pilot

1. **Record** short clips of one finger tapping between two marks.
2. **Label** the fingertip by hand in 10 frames of each clip.
3. **Track** the hand in every frame with WiLoR on the DoC GPU cluster.
4. **Evaluate** WiLoR by comparing its fingertip with the labels at each speed.

Try all four steps on one practice clip first. Call it `practice-1.mov` and use
that name in place of `slow-1`.

### 1. Record

Put two small marks on a table, 4 cm apart from center to center. Fix the phone
in landscape at an angle that shows both marks and the whole hand. Don't move it
or change the lighting between clips.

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

Copy the clips to the Mac with Export Unmodified Original in Photos. Then trim
each one in QuickTime Player (Edit > Trim), so that it starts and ends midway
between two taps. That way the tap rate is right, the finger covers neither mark
in the first frame and every frame shows tapping. Save it in `local/inputs/`, the
only folder that the commands read videos from. Name it by speed and number, from
`slow-1.mov` to `fastest-3.mov`.

### 2. Label

Watch the clip and count the taps, in slow motion if they're hard to follow.
Label it before looking at any predictions.

```sh
uv run python -m hand_tracking label local/inputs/slow-1.mov local/runs/slow-1-labels --taps 6
```

Do this for every clip, with the number of taps you counted in it. Keep the
`-labels` ending, because step 4 looks for it.

A window asks for the two marks, then the fingertip in 10 frames. Click the
very end of the finger, adjust it in the magnified view and press space. If the
fingertip is blurred, click the middle of the blur, which is where it was
halfway through the exposure. Clicking one end would make fast tapping look less
accurate than it is.

Press U only if you can't find the fingertip, B to go back or Q to stop without
saving.

The frames are picked at random, one from each tenth of the clip, so nobody
chooses easy ones. Three come up twice to show how consistent the clicks are.

### 3. Track

```sh
gpu/track_on_cluster.sh local/inputs/{slow,fast,fastest}-*
```

For the practice clip, use `local/inputs/practice-1.mov` instead.

This uploads the clips, waits for a GPU and saves the results in `local/runs/`.
It then deletes all clips and results from the cluster. If it stops early, they
stay there until the next successful run, so run it again. Clips that already
have results are skipped. Allow up to an hour for all nine clips, plus any time
spent waiting for a GPU, and keep the Mac awake.

Watch `overlay.mp4` in each run to check the predicted hand. The index
fingertip is yellow.

### 4. Evaluate

```sh
uv run python -m hand_tracking evaluate local/runs/pilot {slow,fast,fastest}-{1,2,3}
```

For the practice clip, use `local/runs/practice practice-1` instead.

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

### Predictions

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

### Cluster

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

`pad_hits/` has one file for each command, plus `hits.py` to read, write and check
hits.

- `record.py` records the pads over MIDI.
- `sync.py` converts the hits to video time.
- `score.py` compares predicted hits with the recorded ones.

`hand_tracking/` also has one file for each command, plus code that both parts
share.

- `label.py` shows the frames and records the clicks.
- `track.py` runs WiLoR on a clip and saves the predictions.
- `evaluate.py` compares the labels with the predictions.
- `runs.py` creates run folders and saves each one only once it's complete.
- `models/` downloads WiLoR and runs it on images.
- `video/` decodes video, shows it in a window and draws the overlay.

`gpu/` holds the cluster scripts and the GPU environment.

## Privacy

Recordings, labels, model files and results belong in `local/`, which Git
ignores. WiLoR and MANO have their own licenses.
