from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class Instrument:
    """What finding hits needs to know about the piano or the pads."""

    centers: dict[int, tuple[int, int]]  # Where a finger lands on each key, in pixels.
    width: int
    height: int
    fps: int
    synced: bool  # Whether the hits already have the time of the video.
    folders: Callable[[str], list[Path]]  # The recordings for training or testing.

    @property
    def keys(self) -> list[int]:
        return list(self.centers)

    def weights(self, stride: int) -> np.ndarray:
        """Return how much each cell of a feature map counts for each key, as (cells, keys).

        This reads the map at the center of each key with bilinear interpolation. The map's
        first cell looks at the first pixel, and the next one at the pixel a stride further.
        """
        y, x = np.mgrid[: self.height // stride, : self.width // stride]
        columns = []
        for center_x, center_y in self.centers.values():
            near_x = np.clip(1 - np.abs((center_x - 0.5) / stride - x), 0, 1)
            near_y = np.clip(1 - np.abs((center_y - 0.5) / stride - y), 0, 1)
            columns.append((near_x * near_y).ravel())
        return np.stack(columns, axis=1, dtype=np.float32)
