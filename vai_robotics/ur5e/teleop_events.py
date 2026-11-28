"""Persist low-frequency teleop events without file I/O in the control loop."""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import time


@contextmanager
def teleop_event_log(directory=Path("logs/ur5e")):
    """Yield a non-blocking sink. The caller prints events for the live operator."""
    directory = Path(directory)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now().strftime("teleop-%Y%m%d-%H%M%S-")
        stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                    prefix=prefix, suffix=".log", delete=False)
    except OSError as error:
        print(f"Teleop event log unavailable in {directory}: {error}", file=sys.stderr, flush=True)
        yield lambda message: None
        return

    events = SimpleQueue()
    failed = Event()

    def write_events():
        try:
            with stream:
                while (event := events.get()) is not None:
                    epoch, message = event
                    stamp = datetime.fromtimestamp(epoch).astimezone().isoformat(timespec="milliseconds")
                    stream.write(f"{stamp} {message}\n")
                    stream.flush()
        except (OSError, UnicodeError) as error:
            failed.set()
            print(f"Teleop event log unavailable at {stream.name}: {error}", file=sys.stderr, flush=True)

    def record(message):
        if not failed.is_set():
            events.put((time(), message))

    writer = Thread(target=write_events, name="ur5e-event-log", daemon=True)
    try:
        writer.start()
    except RuntimeError as error:
        stream.close()
        print(f"Teleop event logger could not start: {error}", file=sys.stderr, flush=True)
        yield lambda message: None
        return
    try:
        print(f"Teleop event log · {stream.name}", flush=True)
        yield record
    finally:
        events.put(None)
        writer.join(timeout=1)
        if writer.is_alive():
            print("Teleop event log is still draining. Final entries may be missing.", file=sys.stderr, flush=True)
