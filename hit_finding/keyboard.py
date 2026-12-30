import numpy as np

KEYS = range(21, 109)  # MIDI note numbers of the 88 piano keys.
WIDTH, HEIGHT = 832, 128
KEYS_HEIGHT = 96
_WHITE = [key for key in KEYS if key % 12 in (0, 2, 4, 5, 7, 9, 11)]
WHITE_WIDTH = WIDTH // len(_WHITE)


def key_center(key: int) -> tuple[int, int]:
    """Return where a finger usually lands on a key, in pixels of the cropped video."""
    if key in _WHITE:
        return _WHITE.index(key) * WHITE_WIDTH + WHITE_WIDTH // 2, 75
    return _WHITE.index(key - 1) * WHITE_WIDTH + WHITE_WIDTH, 35


def key_weights(stride: int) -> np.ndarray:
    """Return how much each cell of a feature map counts for each key, as (cells, keys).

    This reads the map at the center of each key with bilinear interpolation. The network's
    first cell looks at the first pixel, and the next one at the pixel a stride further.
    """
    y, x = np.mgrid[: HEIGHT // stride, : WIDTH // stride]
    columns = []
    for center_x, center_y in map(key_center, KEYS):
        near_x = np.clip(1 - np.abs((center_x - 0.5) / stride - x), 0, 1)
        near_y = np.clip(1 - np.abs((center_y - 0.5) / stride - y), 0, 1)
        columns.append((near_x * near_y).ravel())
    return np.stack(columns, axis=1, dtype=np.float32)
