from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from hand_tracking.runs import new_run
from hit_finding.curves import curves_to_hits, find_offset
from hit_finding.network import HitNetwork
from hit_finding.pianovam import SPLITS
from hit_finding.recordings import Examples, Parts, Recording, load_recordings
from hit_finding.score import match_notes
from pad_hits.hits import write_hits

BATCH = 8
WORKERS = 4
LEARNING_RATE = 2e-3
VELOCITY_WEIGHT = 0.05
# Between rounds, measure the offset of every training recording again.
ROUNDS = (0.2, 0.2, 0.6)
OFFSET_S = 120  # Seconds of each training recording used for that.
THRESHOLDS = np.geomspace(0.01, 0.9, 25)
TOLERANCE_S = 0.05


@torch.inference_mode()
def predict_curves(
    network: HitNetwork, recording: Recording, seconds: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the time of each frame, and the hit curves and velocities of every key."""
    network.eval()
    answers = []
    for frames, inside in DataLoader(Parts(recording, seconds), None, num_workers=WORKERS):
        answer = network(frames[None].cuda())[0].float().sigmoid()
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
    torch.manual_seed(seed)
    network = HitNetwork(recordings[0].step).cuda()
    optimizer = torch.optim.AdamW(network.parameters(), LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    scaler = torch.amp.GradScaler()
    for number, share in enumerate(ROUNDS):
        if number:
            for recording in recordings:
                times, curves, _ = predict_curves(network, recording, OFFSET_S)
                recording.offset = find_offset(curves, times, recording.hits)
            print("Offsets in ms:", *(round(1000 * r.offset) for r in recordings), flush=True)
        network.train()
        examples = Examples(recordings, round(share * steps) * BATCH, seed, number)
        total = 0.0
        loader = DataLoader(examples, BATCH, num_workers=WORKERS, pin_memory=True)
        for step, (frames, curves, velocities) in enumerate(loader, 1):
            with torch.autocast("cuda", torch.float16):
                answers = network(frames.cuda())
            loss = _loss(answers.float(), curves.cuda(), velocities.cuda())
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
    network: HitNetwork, recording: Recording
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict a whole recording, with the times moved to match its MIDI."""
    times, curves, velocities = predict_curves(network, recording)
    recording.offset = find_offset(curves, times, recording.hits)
    return curves, velocities, times - recording.offset


def _best_threshold(network: HitNetwork, recordings: list[Recording]) -> float:
    counts = np.zeros((len(THRESHOLDS), 2))
    for recording in recordings:
        curves = _predict(network, recording)
        for row, threshold in enumerate(THRESHOLDS):
            hits = curves_to_hits(*curves, threshold)
            matched = match_notes(recording.hits, hits, TOLERANCE_S)
            counts[row] += 2 * len(matched), len(recording.hits) + len(hits)
    return float(THRESHOLDS[np.argmax(counts[:, 0] / counts[:, 1])])


def find_hits(output: Path, fps: int, steps: int, seed: int) -> None:
    """Train, choose the threshold on the validation recordings and find the test hits."""
    training, validation, test = (load_recordings(split, fps) for split in SPLITS)
    with new_run(output) as tmp:
        network = train(training, steps, seed)
        torch.save(network.state_dict(), tmp / "model.pt")
        threshold = _best_threshold(network, validation)
        print(f"Threshold {threshold:.3f}", flush=True)
        for recording in test:
            hits = curves_to_hits(*_predict(network, recording), threshold)
            print(f"{recording.name}: offset {1000 * recording.offset:.0f} ms", flush=True)
            (tmp / recording.name).mkdir()
            write_hits(tmp / recording.name / "played.csv", recording.hits)
            write_hits(tmp / recording.name / "predicted.csv", hits)
