import math
import signal
import time
from contextlib import suppress
from pathlib import Path

import rtmidi

from hand_tracking.runs import new_run
from pad_hits.hits import Hit, write_hits

NOTE_ON = 0x90
DOUBLE_S = 0.04


def _find_port(midi: rtmidi.MidiIn, device: str) -> int:
    ports = midi.get_ports()
    matches = [number for number, name in enumerate(ports) if device in name]
    if len(matches) != 1:
        found = ", ".join(ports) or "none"
        raise ValueError(f"Expected one MIDI device matching '{device}'. Connected: {found}")
    return matches[0]


def count_doubles(hits: list[Hit]) -> int:
    """Count hits so soon after another on the same pad that they may be one hit."""
    last = {}
    doubles = 0
    for hit in hits:
        doubles += hit.time_s - last.get(hit.pad, -math.inf) < DOUBLE_S
        last[hit.pad] = hit.time_s
    return doubles


def record_hits(output: Path, device: str = "") -> list[Hit]:
    """Record every pad hit until Ctrl+C, with times in seconds from the first hit."""
    hits = []
    stops = []

    def on_message(event: tuple[list[int], float], _: object) -> None:
        # RtMidi counts a gap twice when two pads arrive together, so use the Mac's clock.
        now = time.perf_counter()
        status, *data = event[0]
        if status & 0xF0 == NOTE_ON and data[1]:
            hits.append(Hit(now, *data))

    # Closing the terminal should save the take, as Ctrl+C does. Only note the signal,
    # because a second one could otherwise interrupt the saving.
    for number in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(number, lambda *_: stops.append(True))
    midi = rtmidi.MidiIn()
    with new_run(output) as tmp:
        port = _find_port(midi, device)
        midi.set_callback(on_message)
        midi.open_port(port)
        print("Recording. Press Ctrl+C to stop.")
        shown = 0
        while not stops:
            time.sleep(0.05)
            with suppress(OSError):  # Printing fails once the terminal is gone.
                while shown < len(hits):
                    hit = hits[shown]
                    shown += 1
                    print(f"{shown}. Pad {hit.pad}, velocity {hit.velocity}")
        if not hits:
            raise ValueError("No hits were recorded")
        first = hits[0].time_s
        take = [hit._replace(time_s=hit.time_s - first) for hit in hits]
        write_hits(tmp / "hits.csv", take)
    # python-rtmidi can freeze if it closes the port while on_message runs. So save the
    # take first, then stop the messages and let the last one finish.
    midi.cancel_callback()
    time.sleep(0.05)
    midi.close_port()
    return take
