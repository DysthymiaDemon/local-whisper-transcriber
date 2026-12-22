"""Run pip in its own Python 3.13 process with pause/resume on a private pipe."""
from __future__ import annotations

import os
import runpy
import sys
import threading


def enable_pause() -> None:
    # Only the pip main thread waits. The reader must always be able to resume it.
    # Enable the function-entry callback only while a pause has been requested.
    monitor = sys.monitoring
    tool = next(i for i in range(6) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, "Meeting Scribe setup")
    main = threading.get_ident()
    running = threading.Event()
    running.set()

    def checkpoint(code, offset):
        if threading.get_ident() == main:
            running.wait()

    monitor.register_callback(tool, monitor.events.PY_START, checkpoint)

    def listen():
        try:
            while command := os.read(0, 1):
                if command == b"P":
                    running.clear()
                    monitor.set_events(tool, monitor.events.PY_START)
                elif command == b"R":
                    monitor.set_events(tool, 0)
                    running.set()
        finally:
            # A closed control pipe must never strand a paused package install.
            running.set()

    threading.Thread(target=listen, name="pip-control", daemon=True).start()


if __name__ == "__main__":
    enable_pause()
    runpy.run_module("pip", run_name="__main__", alter_sys=True)
