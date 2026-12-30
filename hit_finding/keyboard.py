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
