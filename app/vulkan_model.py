"""Isolate native Vulkan failures from the GUI and retry interrupted audio on CPU."""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

from model_integrity import load_model_manifest, manifest_entry, managed_model_repo
from win_job import close_job, contain_process
from win_storage import private_runtime_root

STARTUP_SECONDS = 90
WINDOW_SECONDS = 45


def worker_command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, "--vulkan-worker"]
    # The worker needs only the standard library and the extracted app modules.
    entry = "import sys; sys.path.insert(0, sys.argv[1]); import vulkan_worker; sys.exit(vulkan_worker.main())"
    return [sys.executable, "-I", "-S", "-c", entry, str(Path(__file__).resolve().parent)]


class VulkanModel:
    """Keep one worker while the model is loaded. A failure switches this instance to CPU."""

    def __init__(self, folder: Path, threads: int, cpu_factory):
        self._lock = threading.Lock()
        self._job = None
        self._workspace = None
        self.process = None
        self._cpu_factory = cpu_factory
        self._cpu = None
        self.adapter = ""
        self.fallback_reason = ""
        try:
            if os.environ.get("LOCAL_WHISPER_FORCE_CPU", "").strip().lower() in {"1", "true", "yes", "on"}:
                raise RuntimeError("CPU-only mode enabled")
            repo = managed_model_repo(folder)
            if not repo:
                raise RuntimeError("Custom model folders use CPU")
            digest = manifest_entry(load_model_manifest(), repo).get("vulkan_sha256")
            if not digest:
                raise RuntimeError("This model has no approved Vulkan conversion")
            self.process = subprocess.Popen(
                worker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            self._job = contain_process(self.process, 8 * 1024**3)
            if not self._job:
                raise RuntimeError("Could not isolate the Vulkan worker")
            # The parent outlives the worker, even on job termination. Windows
            # keeps loaded DLLs open until that process exits.
            self._workspace = tempfile.TemporaryDirectory(
                prefix="OfflineMeetingTranscriberGPU-", dir=private_runtime_root(), ignore_cleanup_errors=True
            )
            # A cached model can still be loaded when the GUI exits. Stop it
            # before TemporaryDirectory's finalizer tries to remove locked DLLs.
            atexit.register(self._stop_worker)
            setup = dict(folder=str(folder.resolve()), digest=digest, threads=threads, workspace=self._workspace.name)
            self.adapter = self._exchange(setup, b"", STARTUP_SECONDS)["adapter"]
        except Exception as exc:
            self._fallback(exc)

    def _exchange(self, header, data, timeout):
        proc = self.process
        result = []

        def transfer():
            try:
                proc.stdin.write(json.dumps(header).encode("ascii") + b"\n")
                proc.stdin.write(data)
                proc.stdin.flush()
                result.append(proc.stdout.readline(2**20))
            except (OSError, ValueError):
                pass  # Worker crashed or the timeout closed the pipe.

        # Bound writes too. A hung driver can stop the helper reading stdin.
        thread = threading.Thread(target=transfer, name="vulkan-pipe", daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            raise TimeoutError("GPU worker stopped responding")
        if not result or not result[0]:
            raise RuntimeError("GPU worker stopped unexpectedly")
        response = json.loads(result[0])
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def _stop_worker(self):
        proc, self.process = self.process, None
        close_job(self._job)
        self._job = None
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (proc.stdin, proc.stdout):
                try:
                    pipe.close()
                except OSError:
                    pass
        if self._workspace is not None:
            self._workspace.cleanup()
            self._workspace = None

    def close(self):
        with self._lock:
            atexit.unregister(self._stop_worker)
            self._stop_worker()
            self._cpu = None

    def _fallback(self, reason):
        atexit.unregister(self._stop_worker)
        self._stop_worker()
        self.adapter = ""
        self.fallback_reason = f"Using the CPU because AMD Vulkan is unavailable. {str(reason).rstrip('.')}."
        self._cpu = self._cpu_factory()

    def transcribe(self, samples, **kwargs):
        import numpy as np

        with self._lock:
            if self._cpu is None and self.process is not None:
                audio = np.ascontiguousarray(samples, dtype="<f4")
                if not audio.size:
                    return [], None
                try:
                    header = dict(bytes=audio.nbytes, language=kwargs.get("language", "en"))
                    response = self._exchange(header, memoryview(audio).cast("B"), WINDOW_SECONDS)
                    # Exercise the GPU during silent warm-up, but never publish invented words for silence.
                    rows = response["segments"] if audio.any() else []
                    return [SimpleNamespace(**row) for row in rows], None
                except Exception as exc:
                    self._fallback(exc)
            if self._cpu is None:
                raise RuntimeError("The speech model was stopped.")
            return self._cpu.transcribe(samples, **kwargs)
