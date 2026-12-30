"""Turn hits into curves over time that a network can learn, and curves back into hits.

A curve rises to 1 at each hit and falls to 0 within REACH_S on both sides. The heights of the
frames around a hit then tell where it was between them, as in Kong et al. (2021),
https://arxiv.org/abs/2010.01815.
"""

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import find_peaks

from pad_hits.hits import Hit

REACH_S = 0.1
MAX_OFFSET_S = 0.15
# Both were chosen on the validation recordings, so that few wobbles count as extra hits.
SMOOTH_S = 1 / 30
MIN_DIP = 0.1  # How far a curve falls between two hits, as a share of the lower peak.


def hits_to_curves(
    hits: list[Hit], times: np.ndarray, keys: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the curves and the velocity of the nearest hit, both as (keys, frames)."""
    curves = np.zeros((len(keys), len(times)), np.float32)
    velocities = np.zeros_like(curves)
    first, last = times[0] - REACH_S, times[-1] + REACH_S
    for hit in hits:
        if not first < hit.time_s < last:
            continue
        near = slice(*np.searchsorted(times, [hit.time_s - REACH_S, hit.time_s + REACH_S]))
        height = 1 - np.abs(times[near] - hit.time_s) / REACH_S
        key = keys.index(hit.pad)
        closer = height > curves[key, near]
        curves[key, near][closer] = height[closer]
        velocities[key, near][closer] = hit.velocity / 127
    return curves, velocities


def curves_to_hits(
    curves: np.ndarray,
    velocities: np.ndarray,
    times: np.ndarray,
    keys: list[int],
    threshold: float,
) -> list[Hit]:
    """Place a hit at every peak that is high enough."""
    # Smooth over the same time for every instrument, whatever its frame rate.
    weights = np.bartlett(2 * round(SMOOTH_S / np.diff(times).mean()) + 1)
    weights /= weights.sum()
    curves = convolve1d(curves, weights, axis=1, mode="nearest")
    # Phones don't space their frames evenly, so smooth the times in the same way.
    times = convolve1d(times, weights, mode="nearest")
    hits = []
    for key, curve, velocity in zip(keys, curves, velocities, strict=True):
        for frame in find_peaks(curve, height=threshold, prominence=MIN_DIP * curve)[0]:
            before, peak, after = curve[frame - 1 : frame + 2]
            # The hit is at the top of a parabola through these three frames.
            shift = (after - before) / (2 * max(2 * peak - before - after, 1e-6))
            time = float(np.interp(shift, (-1, 0, 1), times[frame - 1 : frame + 2]))
            hits.append(Hit(time, key, max(1, round(127 * float(velocity[frame])))))
    return sorted(hits)


def find_offset(
    curves: np.ndarray, times: np.ndarray, keys: list[int], hits: list[Hit]
) -> float:
    """Return how much later the video is than the MIDI, from where the curves fit best."""
    offsets = np.arange(-MAX_OFFSET_S, MAX_OFFSET_S, 0.001)
    fit = np.zeros(len(offsets))
    for curve, key in zip(curves, keys, strict=True):
        played = np.array(
            [hit.time_s for hit in hits if hit.pad == key and hit.time_s < times[-1]]
        )
        fit += np.interp(played[:, None] + offsets, times, curve).sum(0)
    return float(offsets[np.argmax(fit)])
