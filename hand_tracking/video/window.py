from collections.abc import Iterator
from contextlib import contextmanager

import cv2
import numpy as np

NAME = "Video"
QUIT = "q"

Point = tuple[float, float]


@contextmanager
def open_window() -> Iterator[None]:
    cv2.namedWindow(NAME, cv2.WINDOW_AUTOSIZE)
    try:
        yield
    finally:
        cv2.destroyAllWindows()


def _is_open() -> bool:
    try:
        return cv2.getWindowProperty(NAME, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:  # macOS raises once the user closes the window.
        return False


def ask(view: np.ndarray, title: str, keys: str) -> Point | str:
    """Show an image until the user clicks it or presses one of the keys."""
    clicks = []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x + 0.5, y + 0.5))

    cv2.setMouseCallback(NAME, on_mouse)
    cv2.setWindowTitle(NAME, f"{title}, Q = quit")
    cv2.imshow(NAME, view)
    while not clicks:
        key = chr(cv2.waitKey(20) & 0xFF).lower()
        if key == QUIT or not _is_open():
            raise RuntimeError("Stopped. Nothing was saved.")
        if key in keys:
            return key
    return clicks[0]
