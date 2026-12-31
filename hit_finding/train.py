import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from hit_finding.curves import curves_to_hits, find_offset
from hit_finding.instrument import Instrument
from hit_finding.network import HitNetwork, MotionDetector
from hit_finding.recordings import Examples, Parts, Recording, load_recordings
from hit_finding.score import match_hits
from pad_hits.hits import write_hits
from shared.runs import new_run

BATCH = 8
WORKERS = min(12, len(os.sched_getaffinity(0)))  # One for each CPU of the job, at most 12.
LEARNING_RATE = 2e-3
VELOCITY_WEIGHT = 0.05
# Between rounds, measure the offset of every training recording again.
ROUNDS = (0.2, 0.2, 0.6)
OFFSET_S = 120  # Seconds of each training recording used for that.
TOLERANCE_S = 0.05


@torch.inference_mode()
def predict_curves(
    model: nn.Module, recording: Recording, seconds: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the time of each frame, and the hit curves and velocities of every key."""
    model.eval()
    answers = []
    for frames, inside in DataLoader(Parts(recording, seconds), None, num_workers=WORKERS):
        answer = model(frames[None].cuda())[0].sigmoid()
        answers.append(answer[:, :, inside].cpu().numpy())
    curves, velocities = np.concatenate(answers, 2)
    return recording.times[: curves.shape[1]], curves, velocities


def _loss(
    answers: torch.Tensor, curves: torch.Tensor, velocities: torch.Tensor
) -> torch.Tensor:
    near = curves > 0.5
    miss = (answers[:, 1].sigmoid() - velocities)[near].square().sum() / near.sum().clamp(min=1)
    hits = nn.functional.binary_cross_entropy_with_logits(answers[:, 0], curves)
    return hits + VELOCITY_WEIGHT * miss


def train(recordings: list[Recording], steps: int, seed: int) -> HitNetwork:
    instrument = recordings[0].instrument
    torch.manual_seed(seed)
    network = HitNetwork(instrument, recordings[0].step).cuda()
    optimizer = torch.optim.AdamW(network.parameters(), LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    scaler = torch.amp.GradScaler()
    for number, share in enumerate(ROUNDS):
        if number and not instrument.synced:
            for recording in recordings:
                times, curves, _ = predict_curves(network, recording, OFFSET_S)
                recording.offset = find_offset(curves, times, instrument.keys, recording.hits)
            print("Offsets in ms:", *(round(1000 * r.offset) for r in recordings), flush=True)
        network.train()
        examples = Examples(recordings, round(share * steps) * BATCH, seed, number)
        total = 0.0
        loader = DataLoader(examples, BATCH, num_workers=WORKERS, pin_memory=True)
        for step, (frames, curves, velocities) in enumerate(loader, 1):
            loss = _loss(network(frames.cuda()), curves.cuda(), velocities.cuda())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(network.parameters(), 1)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
            if step % 200 == 0:
                print(f"Round {number + 1}, step {step}, loss {total / 200:.5f}", flush=True)
                total = 0.0
    return network


def _predict(
    model: nn.Module, recording: Recording
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Predict a whole recording, with the times moved to match its MIDI."""
    times, curves, velocities = predict_curves(model, recording)
    keys = recording.instrument.keys
    if not recording.instrument.synced:
        recording.offset = find_offset(curves, times, keys, recording.hits)
    return curves, velocities, times - recording.offset, keys


def _best_threshold(
    model: nn.Module, recordings: list[Recording], thresholds: np.ndarray
) -> float:
    counts = np.zeros((len(thresholds), 2))
    for recording in recordings:
        curves = _predict(model, recording)
        for row, threshold in enumerate(thresholds):
            hits = curves_to_hits(*curves, threshold)
            matched = match_hits(recording.hits, hits, TOLERANCE_S)
            counts[row] += 2 * len(matched), len(recording.hits) + len(hits)
    return float(thresholds[np.argmax(counts[:, 0] / counts[:, 1])])


def find_hits(
    output: Path,
    instrument: Instrument,
    fps: int,
    average: bool,
    steps: int,
    seed: int,
    motion: bool,
) -> None:
    """Train, choose the threshold on the validation recordings and find the test hits."""
    validation, test = (
        load_recordings(instrument, split, fps, average) for split in ("valid", "test")
    )
    with new_run(output) as tmp:
        if motion:
            model = MotionDetector(instrument, test[0].step).cuda()
        else:
            model = train(load_recordings(instrument, "train", fps, average), steps, seed)
        torch.save(model.state_dict(), tmp / "model.pt")
        # The picture changes little from one frame to the next, especially at 240 fps.
        lowest = 0.001 if motion else 0.01
        threshold = _best_threshold(model, validation, np.geomspace(lowest, 0.9, 25))
        print(f"Threshold {threshold:.3f}", flush=True)
        for recording in test:
            hits = curves_to_hits(*_predict(model, recording), threshold)
            print(f"{recording.name}: offset {1000 * recording.offset:.0f} ms", flush=True)
            (tmp / recording.name).mkdir()
            write_hits(tmp / recording.name / "played.csv", recording.hits)
            write_hits(tmp / recording.name / "predicted.csv", hits)
