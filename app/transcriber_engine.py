from __future__ import annotations

import copy
import ctypes
import hashlib
import importlib.metadata
import os
import queue
import re
import tempfile
import threading
import time
import warnings
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from math import ceil, log, pi
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional

import deployment_policy
from model_integrity import (
    FASTER_WHISPER_REQUIRED_MODEL_FILES,
    FASTER_WHISPER_VOCABULARY_FILES,
    OPENVINO_REQUIRED_MODEL_FILES,
    ModelIntegrityError,
    faster_whisper_missing_files,
    load_model_manifest,
    loader_model_dir,
    openvino_missing_files,
    manifest_entry,
    selected_model_repo,
    verify_managed_model,
)
from win_transcript import TranscriptBackupError, TranscriptTarget


MIC_SILENCE_RMS_THRESHOLD = 0.0001
DEFAULT_NOISE_FLOOR = 0.0008
# System audio looks for newly connected playback devices (headset plugged in, Bluetooth on) this often.
LOOPBACK_RESCAN_SECONDS = 2.0
# How long the mixer waits for a slow device's block before mixing the others without it.
LOOPBACK_MIX_WAIT_SECONDS = 0.3
LOOPBACK_MAX_PENDING_BLOCKS = 50
CAPTURE_MODE_MIC = "mic"
CAPTURE_MODE_LOOPBACK = "loopback"
CAPTURE_MODE_MIXED = "mixed"
CAPTURE_SOURCES_MIC = "microphone"
CAPTURE_SOURCES_LOOPBACK = "loopback"


def _model_backend(device: str) -> str:
    device = device.strip().lower()
    if device.startswith("openvino"):
        return "openvino"
    return "vulkan" if device == "vulkan" else "ctranslate2"


def rms_to_meter_percent(rms: float) -> int:
    if rms <= MIC_SILENCE_RMS_THRESHOLD:
        return 0
    return max(0, min(100, int(rms * 5000)))


def microphone_health_message(
    block_count: int, peak_rms: float, chunk_count: int, capture_mode: str = CAPTURE_MODE_MIC
) -> str | None:
    if capture_mode == CAPTURE_MODE_LOOPBACK:
        if block_count <= 0:
            return (
                "No system audio was received. Check that the meeting plays through the selected output device "
                "(or the Windows default output), then try again."
            )
        if peak_rms <= MIC_SILENCE_RMS_THRESHOLD:
            return (
                "System audio looks silent. Check that the meeting is not muted and plays through the selected "
                "output device."
            )
        if chunk_count <= 0:
            return "Audio was received, but no transcription chunk was produced. Record for longer or reduce chunk seconds."
        return None
    if block_count <= 0:
        return (
            "No microphone audio was received. Check Windows microphone permission, make sure the microphone is not "
            "muted, or choose a different input device."
        )
    if peak_rms <= MIC_SILENCE_RMS_THRESHOLD:
        return (
            "Microphone input looks silent. Check Windows input volume/privacy settings, unmute the microphone, "
            "or choose a different input device."
        )
    if chunk_count <= 0:
        return "Audio was received, but no transcription chunk was produced. Record for longer or reduce chunk seconds."
    return None


def preferred_input_sample_rate(sd: Any, device: Optional[int], target_sample_rate: int) -> int:
    try:
        sd.check_input_settings(device=device, channels=1, samplerate=target_sample_rate, dtype="float32")
        return int(target_sample_rate)
    except Exception:
        pass
    try:
        device_info = sd.query_devices(device, "input")
        default_rate = int(float(device_info.get("default_samplerate", target_sample_rate)))
        return default_rate if default_rate > 0 else int(target_sample_rate)
    except Exception:
        return int(target_sample_rate)


def preferred_output_sample_rate(sd: Any, device: Optional[int], target_sample_rate: int) -> int:
    try:
        return int(sd.query_devices(device, "output").get("default_samplerate", target_sample_rate))
    except Exception:
        return int(target_sample_rate)


def is_wasapi_hostapi(sd: Any, device: Optional[int]) -> bool:
    try:
        device_info = sd.query_devices(device)
        hostapis = sd.query_hostapis()
        hostapi_index = int(device_info.get("hostapi", -1))
        if 0 <= hostapi_index < len(hostapis):
            return "wasapi" in str(hostapis[hostapi_index].get("name", "")).lower()
    except Exception:
        return False
    return False


def has_wasapi_output_devices(sd: Any) -> bool:
    try:
        return any(is_wasapi_hostapi(sd, index) and int(device.get("max_output_channels", 0)) > 0 for index, device in enumerate(sd.query_devices()))
    except Exception:
        return False


def _resolve_capture_source_label(source: str, source_index: Optional[int], sd: Any) -> str:
    if source_index is None:
        return source
    try:
        device = sd.query_devices(source_index)
        return f"{source} ({device.get('name', source_index)})"
    except Exception:
        return f"{source} ({source_index})"

def has_wasapi_output_device(device_index: Optional[int]) -> bool:
    if device_index is None or os.name != "nt":
        return False
    try:
        import sounddevice as sd
    except Exception:
        return False
    try:
        return is_wasapi_hostapi(sd, device_index)
    except Exception:
        return False


def default_wasapi_output_device() -> Optional[int]:
    """Index of the Windows default playback device under WASAPI, which loopback capture needs; None if absent.

    sounddevice's own default output usually belongs to MME, so "Default output" must be resolved through the
    WASAPI host API instead.
    """
    if os.name != "nt":
        return None
    try:
        import sounddevice as sd

        for hostapi in sd.query_hostapis():
            if "wasapi" in str(hostapi.get("name", "")).lower():
                index = int(hostapi.get("default_output_device", -1))
                return index if index >= 0 else None
    except Exception:
        return None
    return None


class _PlaybackEndpointError(RuntimeError):
    """A completed scan found missing or ambiguous playback endpoint IDs."""


def loopback_speakers(device_id: str | None) -> list[Any]:
    """Only None requests all outputs. Never substitute a same-name speaker on rescan."""
    import soundcard as sc

    # WASAPI flags a harmless "data discontinuity" whenever playback starts or stops. soundcard adds an "always"
    # filter for it on import, so this one must come after the import to take precedence.
    warnings.filterwarnings("ignore", message="data discontinuity in recording")
    speakers = list(sc.all_speakers())
    if any(not isinstance(s.id, str) or not s.id.strip() for s in speakers):
        raise _PlaybackEndpointError("Missing Windows playback endpoint ID.")
    if device_id is None:
        return speakers
    chosen = [speaker for speaker in speakers if speaker.id == device_id]
    if not device_id or len(chosen) != 1:
        raise _PlaybackEndpointError("Selected WASAPI output is not available for system audio. Choose an output again.")
    return chosen


@contextmanager
def com_initialized() -> Iterator[None]:
    """soundcard talks to WASAPI over COM, which every capture thread must join (multithreaded apartment)."""
    ole32 = ctypes.windll.ole32 if os.name == "nt" else None
    result = ole32.CoInitializeEx(None, 0) if ole32 is not None else -1
    try:
        yield
    finally:
        if result >= 0:
            ole32.CoUninitialize()


def resample_audio(samples: Any, source_rate: int, target_rate: int) -> Any:
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if source_rate == target_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    target_size = max(1, int(round(audio.size * (float(target_rate) / float(source_rate)))))
    source_positions = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    target_positions = np.linspace(0.0, 1.0, num=target_size, endpoint=False)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def first_order_recursive_filter(drive: Any, decay: float, gain: float, previous_output: float) -> tuple[Any, float]:
    """Vectorised y[n] = decay * y[n-1] + gain * drive[n].

    Uses the closed form y[n] = decay^n * (decay * y[-1] + gain * cumsum(drive[k] / decay^k)) over short
    blocks, so decay^-k stays small enough for float64 precision.
    """
    import numpy as np

    drive = np.asarray(drive, dtype=np.float64)
    output = np.empty_like(drive)
    if drive.size == 0:
        return output, float(previous_output)
    if not 0.0 < decay < 1.0:
        state = float(previous_output)
        for index, value in enumerate(drive):
            state = decay * state + gain * float(value)
            output[index] = state
        return output, state
    block = int(max(8, min(512, 20.0 / -log(decay))))
    steps = np.arange(block, dtype=np.float64)
    growth = decay ** steps
    shrink = decay ** -steps
    state = float(previous_output)
    for start in range(0, drive.size, block):
        segment = drive[start : start + block]
        count = segment.size
        values = growth[:count] * (decay * state + gain * np.cumsum(segment * shrink[:count]))
        output[start : start + count] = values
        state = float(values[-1])
    return output, state


class AudioPreprocessor:
    def __init__(
        self,
        sample_rate: int,
        high_pass_hz: float = 80.0,
        dc_decay: float = 0.995,
        gate_ratio: float = 1.3,
        gate_attenuation: float = 0.35,
        noise_floor: float = DEFAULT_NOISE_FLOOR,
        limiter_level: float = 0.98,
    ):
        self.sample_rate = max(1, int(sample_rate))
        self.high_pass_hz = max(1.0, float(high_pass_hz))
        self.dc_decay = float(dc_decay)
        self.gate_ratio = float(gate_ratio)
        self.gate_attenuation = float(gate_attenuation)
        self.noise_floor = float(noise_floor)
        self.limiter_level = float(limiter_level)
        self._dc_prev_input = 0.0
        self._dc_prev_output = 0.0
        self._hp_prev_input = 0.0
        self._hp_prev_output = 0.0
        dt = 1.0 / self.sample_rate
        rc = 1.0 / (2.0 * pi * self.high_pass_hz)
        self._high_pass_alpha = rc / (rc + dt)

    def process(self, samples: Any) -> Any:
        import numpy as np

        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return audio.astype(np.float32, copy=False)

        samples64 = audio.astype(np.float64)
        previous = np.concatenate(([self._dc_prev_input], samples64[:-1]))
        dc_blocked, self._dc_prev_output = first_order_recursive_filter(
            samples64 - previous, self.dc_decay, 1.0, self._dc_prev_output
        )
        self._dc_prev_input = float(samples64[-1])

        previous = np.concatenate(([self._hp_prev_input], dc_blocked[:-1]))
        high_passed, self._hp_prev_output = first_order_recursive_filter(
            dc_blocked - previous, self._high_pass_alpha, self._high_pass_alpha, self._hp_prev_output
        )
        self._hp_prev_input = float(dc_blocked[-1])
        filtered = high_passed.astype(np.float32)

        rms = float(np.sqrt(np.mean(np.square(filtered)))) if filtered.size else 0.0
        self._update_noise_floor(rms)
        filtered = self._apply_soft_gate(filtered, rms)
        filtered = self._apply_soft_limiter(filtered)
        return filtered.astype(np.float32, copy=False)

    def _update_noise_floor(self, rms: float) -> None:
        if rms <= 0.0:
            return
        quiet_ceiling = max(DEFAULT_NOISE_FLOOR * 2.0, self.noise_floor * 1.8)
        if rms <= quiet_ceiling:
            self.noise_floor = (self.noise_floor * 0.95) + (rms * 0.05)

    def _apply_soft_gate(self, samples: Any, rms: float) -> Any:
        threshold = max(DEFAULT_NOISE_FLOOR, self.noise_floor * self.gate_ratio)
        if rms >= threshold or threshold <= 0.0:
            return samples
        attenuation = max(self.gate_attenuation, min(1.0, rms / threshold))
        return samples * attenuation

    def _apply_soft_limiter(self, samples: Any) -> Any:
        import numpy as np

        peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
        if peak <= self.limiter_level:
            return samples
        return np.tanh(samples / self.limiter_level).astype(np.float32) * self.limiter_level


def audio_chunk_has_activity(samples: Any, noise_floor: float = DEFAULT_NOISE_FLOOR) -> bool:
    import numpy as np

    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return False
    rms = float(np.sqrt(np.mean(np.square(audio))))
    peak = float(np.max(np.abs(audio)))
    threshold = max(MIC_SILENCE_RMS_THRESHOLD * 3.0, noise_floor * 1.1)
    return rms >= threshold or peak >= threshold * 2.5


# Untranscribed live audio kept in memory before the oldest chunk is skipped (about 130 MB at 15 s chunks).
MAX_BACKLOG_SECONDS = 1800.0
RAW_CHUNK_QUEUE_SIZE = 8
# After Stop, queued audio is still transcribed for this long; anything left after that is reported, not transcribed.
STOP_DRAIN_TIMEOUT_SECONDS = 60.0


def transcription_queue_limit(chunk_seconds: float, overlap_seconds: float) -> int:
    step = max(0.001, float(chunk_seconds) - float(overlap_seconds))
    return max(2, ceil(MAX_BACKLOG_SECONDS / step))


def audio_chunk_duration_seconds(chunk: "AudioChunk") -> float:
    try:
        sample_count = len(chunk.samples)
    except TypeError:
        sample_count = 0
    if chunk.sample_rate <= 0:
        return 0.0
    return max(0.0, sample_count / float(chunk.sample_rate))


def _force_offline_mode() -> None:
    # Flags plus the Python socket guard, so the engine stays offline even when used without the launcher.
    from offline_guard import enforce_offline

    enforce_offline()


def default_cpu_thread_count(cpu_count: int | None = None) -> int:
    count = os.cpu_count() if cpu_count is None else cpu_count
    if not count or count <= 0:
        return 4
    return max(1, min(8, int(count)))


def effective_cpu_threads(configured_threads: int, device: str) -> int:
    if device.lower() not in ("cpu", "vulkan"):
        return 0
    if configured_threads > 0:
        return int(configured_threads)
    return default_cpu_thread_count()


@dataclass(frozen=True)
class EngineConfig:
    whisper_model_dir: str = r"C:\models\faster-whisper"
    output_file: str = "meeting_transcript.txt"
    sample_rate: int = 16_000
    chunk_seconds: float = 15.0
    overlap_seconds: float = 1.5
    compute_type: str = "int8"
    device: str = "cpu"
    cpu_threads: int = 0
    num_workers: int = 1
    input_device: Optional[int] = None
    capture_mode: str = CAPTURE_MODE_MIC
    system_device_index: Optional[int] = None
    allow_mixed_fallback: bool = False
    language: Optional[str] = "en"
    system_device_id: str | None = None

    @property
    def loopback_id(self) -> str | None:
        # A saved PortAudio index cannot identify a Windows endpoint after a restart.
        # Reserve the empty string for selections that require operator confirmation.
        if self.system_device_index is not None or (
            self.system_device_id is not None and not isinstance(self.system_device_id, str)
        ):
            return ""
        return self.system_device_id

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.sample_rate <= 0:
            errors.append("Sample rate must be positive.")
        if self.chunk_seconds <= 0:
            errors.append("Chunk seconds must be positive.")
        if self.overlap_seconds < 0:
            errors.append("Overlap seconds cannot be negative.")
        if self.overlap_seconds >= self.chunk_seconds:
            errors.append("Overlap seconds must be smaller than chunk seconds.")
        if not self.device:
            errors.append("Whisper device is required.")
        if self.cpu_threads < 0:
            errors.append("CPU threads cannot be negative.")
        if self.num_workers <= 0:
            errors.append("Whisper workers must be positive.")
        capture_mode = str(self.capture_mode or "").strip().lower()
        if capture_mode not in {CAPTURE_MODE_MIC, CAPTURE_MODE_LOOPBACK, CAPTURE_MODE_MIXED}:
            errors.append(
                "Capture mode must be one of mic, loopback, or mixed."
            )
        if capture_mode in {CAPTURE_MODE_LOOPBACK, CAPTURE_MODE_MIXED}:
            if self.loopback_id is None:
                if default_wasapi_output_device() is None:
                    errors.append(
                        "Windows has no default playback device for system audio capture. "
                        "Choose a WASAPI output device under Output."
                    )
            else:
                try:
                    available = [device["id"] for device in list_output_devices()]
                except Exception:
                    available = []
                if not self.loopback_id or available.count(self.loopback_id) != 1:
                    errors.append("Selected WASAPI output is unavailable. Choose a system output again.")
        if capture_mode != CAPTURE_MODE_MIC:
            if os.name != "nt":
                errors.append("Loopback capture requires Windows platform support.")
        try:
            selected_model_repo(self.whisper_model_dir)
            whisper_path = self._validate_folder("Whisper model", self.whisper_model_dir, errors)
            if not whisper_path:
                return errors
            openvino = _model_backend(self.device) == "openvino"
            missing = openvino_missing_files(whisper_path) if openvino else faster_whisper_missing_files(whisper_path)
        except (ModelIntegrityError, deployment_policy.PolicyError) as exc:
            return [*errors, str(exc)]
        if missing:
            if openvino:
                errors.append(
                    "Whisper OpenVINO model is incomplete: expected "
                    f"{', '.join(missing)} in {whisper_path}."
                )
            else:
                errors.append(
                    f"Whisper model is incomplete: expected {', '.join(missing)} in "
                    f"{whisper_path}. Copy a complete CTranslate2 faster-whisper model folder into this path."
                )
        return errors

    @staticmethod
    def _validate_folder(label: str, raw_path: str, errors: list[str]) -> Path | None:
        if not raw_path:
            errors.append(f"{label} path is required.")
            return None
        path = Path(raw_path)
        if not path.exists():
            errors.append(f"{label} path does not exist: {raw_path}")
            return None
        if not path.is_dir():
            errors.append(f"{label} path must be a folder: {raw_path}")
            return None
        return path


@dataclass
class AudioChunk:
    index: int
    start_time: float
    samples: Any
    sample_rate: int
    captured_at: float = field(default_factory=time.monotonic)
    is_final: bool = False


@dataclass
class TranscriptRow:
    id: str
    chunk_index: int
    start: float
    end: float
    text: str
    is_final: bool = False
    updated_at: float = field(default_factory=time.time)


class InputBlockBuffer:
    """Thread-safe queue fed by sounddevice callback; callback work stays tiny."""

    def __init__(self, max_blocks: int = 64):
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max_blocks)
        self.ready = threading.Event()
        self.closed = threading.Event()

    def push_from_callback(self, block: Any) -> None:
        try:
            if hasattr(block, "shape") and hasattr(block, "copy"):
                copied = block.copy()
            else:
                copied = copy.deepcopy(block)
            self._queue.put_nowait(copied)
        except queue.Full:
            # Prefer dropping audio block over blocking PortAudio callback.
            return

    def close(self) -> None:
        """Tell the reader the stream ended; a full queue loses its oldest block rather than the end marker."""
        # The mixer may already have drained this queue when the other input supplies a block.
        self.closed.set()
        while True:
            try:
                self._queue.put_nowait(None)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass

    def pop(self, timeout: float | None = None) -> Any:
        return self._queue.get(timeout=timeout)


class TranscriptStore:
    def __init__(self):
        self.rows: list[TranscriptRow] = []
        self._lock = threading.RLock()
        self._next_row_id = 1

    def add_transcript(self, chunk_index: int, start: float, end: float, text: str) -> TranscriptRow:
        with self._lock:
            row = TranscriptRow(
                id=f"row_{self._next_row_id}",
                chunk_index=chunk_index,
                start=start,
                end=end,
                text=text.strip(),
            )
            self._next_row_id += 1
            self.rows.append(row)
            return row

    def snapshot(self) -> list[TranscriptRow]:
        with self._lock:
            return [copy.copy(row) for row in self.rows]


class DuplicateSuppressor:
    def __init__(self, window_seconds: float = 2.0):
        self.window_seconds = window_seconds
        self._seen: list[tuple[float, str]] = []

    def is_duplicate(self, timestamp: float, text: str) -> bool:
        normalized = self._normalize_text(text)
        if not normalized:
            return True
        self._seen = [
            (seen_at, seen_text)
            for seen_at, seen_text in self._seen
            if timestamp - seen_at <= self.window_seconds
        ]
        for seen_at, seen_text in self._seen:
            if abs(timestamp - seen_at) <= self.window_seconds and seen_text == normalized:
                return True
        self._seen.append((timestamp, normalized))
        return False

    @staticmethod
    def _normalize_text(text: str) -> str:
        cleaned = re.sub(r"[^\w\s]", "", text.lower())
        return re.sub(r"\s+", " ", cleaned).strip()


def transcription_segment_is_usable(segment: Any, text: str) -> bool:
    if not text:
        return False
    no_speech_prob = getattr(segment, "no_speech_prob", None)
    avg_logprob = getattr(segment, "avg_logprob", None)
    compression_ratio = getattr(segment, "compression_ratio", None)
    if no_speech_prob is not None and float(no_speech_prob) > 0.75:
        return False
    if avg_logprob is not None and float(avg_logprob) < -1.2:
        return False
    if compression_ratio is not None and float(compression_ratio) > 2.4:
        return False
    return True


def _transcript_segment(text: str, start: float, end: float) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        start=start,
        end=end,
        no_speech_prob=None,
        avg_logprob=None,
        compression_ratio=None,
    )


SENTENCE_ENDINGS = (".", "?", "!")
MERGE_GAP_SECONDS = 1.0
MERGE_MAX_WORDS = 30


def merge_timestamped_pieces(pieces: list[tuple[str, float, float]]) -> list[SimpleNamespace]:
    """Join OpenVINO's word-level timestamp chunks into sentence-sized transcript rows.

    A row ends at sentence punctuation, at a pause longer than MERGE_GAP_SECONDS, or after MERGE_MAX_WORDS words.
    """
    rows: list[SimpleNamespace] = []
    words: list[str] = []
    row_start = row_end = 0.0
    for text, start, end in pieces:
        if words and (start - row_end > MERGE_GAP_SECONDS or len(words) >= MERGE_MAX_WORDS):
            rows.append(_transcript_segment(" ".join(words), row_start, row_end))
            words = []
        if not words:
            row_start = start
        words.append(text)
        row_end = end
        if text.endswith(SENTENCE_ENDINGS):
            rows.append(_transcript_segment(" ".join(words), row_start, row_end))
            words = []
    if words:
        rows.append(_transcript_segment(" ".join(words), row_start, row_end))
    return rows


def _openvino_cache_dir(model_dir: str, repo_id: str | None, device: str) -> Path | None:
    """Only a verified revision can share compiled blobs across launches."""
    from win_storage import private_runtime_root

    if not repo_id:
        return None
    try:
        base = private_runtime_root()
        revision = manifest_entry(load_model_manifest(), repo_id)["revision"]
        key = (
            repo_id, revision, device,
            importlib.metadata.version("openvino"), importlib.metadata.version("openvino-genai"),
        )
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        # LOCALAPPDATA is the user's private profile directory. Python 3.13 applies
        # a user/admin-only ACL for mode 0700 on Windows. Reject redirected folders.
        cache = base / ("OfflineMeetingTranscriberCache-" + digest)
        if cache.is_symlink() or cache.is_junction() or cache.resolve().is_relative_to(Path(model_dir).resolve()):
            return None
        cache.mkdir(mode=0o700, exist_ok=True)
        if os.name != "nt":
            info = cache.stat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                return None
        return cache
    except (OSError, RuntimeError, ValueError, importlib.metadata.PackageNotFoundError):
        return None  # A cache is optional. Never fall back to the model directory.


class OpenVinoWhisperModel:
    """OpenVINO GenAI Whisper on the Intel GPU, falling back to the OpenVINO CPU device with the same model."""

    def __init__(
        self, model_dir: str, device: str, language: Optional[str] = "en", *, repo_id: str | None = None
    ):
        import openvino_genai as ov_genai

        self.model_dir = model_dir
        self._repo_id = repo_id
        self.language = language
        self.device = device
        self.fallback_reason = ""
        try:
            self.pipeline = self._create_pipeline(ov_genai, device)
        except (ModelIntegrityError, deployment_policy.PolicyError):
            raise
        except Exception as exc:
            if device.upper() == "CPU":
                raise
            self._recheck_model()
            self.fallback_reason = f"OpenVINO {device} unavailable ({exc}); using the CPU instead."
            self.device = "CPU"
            self.pipeline = self._create_pipeline(ov_genai, "CPU")

    def _recheck_model(self) -> None:
        if verify_managed_model(self.model_dir, backend="openvino") != self._repo_id:
            raise ModelIntegrityError("The model folder changed before OpenVINO retry. Reload the model.")

    def _create_pipeline(self, ov_genai: Any, device: str) -> Any:
        cache_dir = _openvino_cache_dir(self.model_dir, self._repo_id, device)
        if cache_dir is not None:
            with loader_model_dir(self.model_dir, self._repo_id, "openvino") as model_dir:
                try:
                    return ov_genai.WhisperPipeline(model_dir, device, CACHE_DIR=str(cache_dir))
                except (TypeError, OSError):
                    self._recheck_model()
        with loader_model_dir(self.model_dir, self._repo_id, "openvino") as model_dir:
            return ov_genai.WhisperPipeline(model_dir, device)

    def transcribe(self, samples: Any, **kwargs: Any) -> tuple[list[Any], Any]:
        language = kwargs.get("language", self.language)
        language_options = {"language": f"<|{language}|>"} if language else {}
        try:
            result = self.pipeline.generate(samples, task="transcribe", return_timestamps=True, **language_options)
        except (TypeError, RuntimeError):
            # Older pipelines may reject timestamp options. Never retry a pinned language in auto mode.
            result = self.pipeline.generate(samples, **language_options)
        try:
            duration = len(samples) / 16000.0
        except Exception:
            duration = 0.0

        pieces = []
        for chunk in getattr(result, "chunks", None) or []:
            text = str(getattr(chunk, "text", "")).strip()
            if not text:
                continue
            start = float(getattr(chunk, "start_ts", 0.0) or 0.0)
            end = float(getattr(chunk, "end_ts", -1.0))
            pieces.append((text, start, end if end >= 0 else duration))
        if pieces:
            return merge_timestamped_pieces(pieces), None

        texts = getattr(result, "texts", None)
        text = (str(texts[0]) if texts else str(result)).strip()
        if not text:
            return [], None
        return [_transcript_segment(text, 0.0, duration)], None


class AtomicTranscriptWriter:
    def __init__(self, path: str, *, replacement: TranscriptTarget | None = None):
        self.path = Path(path)
        # None is create-only, even if the name is taken before our first save.
        self._expected = replacement
        self._lock = threading.RLock()
        self.backup_error: str | None = None
        self._published = False

    def refresh(self, rows: list[TranscriptRow]) -> None:
        with self._lock:
            if self.backup_error:
                # Never recreate a displaced target with a different access list.
                raise OSError(self.backup_error)
            try:
                deployment_policy.check_transcript_path(self.path, new=not self._published)
                self._write_atomic(self.path, rows)
                self._published = True
            except TranscriptBackupError as exc:
                self.backup_error = str(exc)
                raise

    def refresh_with_recovery(self, rows: list[TranscriptRow]) -> Path:
        try:
            self.refresh(rows)
            return self.path
        except Exception:
            return self.write_recovery(rows)

    def write_recovery(self, rows: list[TranscriptRow]) -> Path:
        with self._lock:
            if os.name == "nt":
                from win_storage import private_runtime_root

                # Keep failed saves out of the destination's sharing and sync policy.
                directory = Path(tempfile.mkdtemp(prefix="MeetingScribe-Recovery-", dir=private_runtime_root()))
                recovery = directory / "transcript.recovery.txt"
                self._write_atomic(recovery, rows)
                return recovery
            suffix = self.path.suffix or ".txt"
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            recovery = self.path.with_name(f"{self.path.stem}.{timestamp}.recovery{suffix}")
            index = 1
            while recovery.exists():
                recovery = self.path.with_name(
                    f"{self.path.stem}.{timestamp}-{index}.recovery{suffix}"
                )
                index += 1
            self._write_atomic(recovery, rows)
            return recovery

    @staticmethod
    def _write_rows(handle: Any, rows: list[TranscriptRow]) -> None:
        for row in sorted(rows, key=lambda item: (item.start, item.id)):
            handle.write(f"[{format_timestamp(row.start)}] {row.text}\n")

    def _write_atomic(self, target: Path, rows: list[TranscriptRow]) -> None:
        private = deployment_policy.current().private_transcripts
        target.parent.mkdir(mode=0o700 if private else 0o777, parents=True, exist_ok=True)
        if os.name == "nt":
            from win_transcript import publish

            # Recovery and the first policy-controlled save are always create-only.
            primary = target == self.path
            expected = self._expected if primary and (self._published or not private) else None
            saved = publish(target, expected, lambda handle: self._write_rows(handle, rows))
            if primary:
                self._expected = saved
            return

        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                self._write_rows(handle, rows)
            os.replace(tmp_name, target)
        except BaseException as exc:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except OSError as cleanup:
                raise TranscriptBackupError(f"{exc}. Could not remove {tmp_name}: {cleanup}") from exc
            raise


def format_timestamp(seconds: float) -> str:
    seconds_int = max(0, int(seconds))
    hours = seconds_int // 3600
    minutes = (seconds_int % 3600) // 60
    remaining = seconds_int % 60
    return f"{hours:02d}:{minutes:02d}:{remaining:02d}"


EventHandler = Callable[[str, dict[str, Any]], None]


class MeetingTranscriberEngine:
    def __init__(self, config: EngineConfig):
        self.config = config
        self.store = TranscriptStore()
        self.writer = AtomicTranscriptWriter(config.output_file)
        self.duplicate_suppressor = DuplicateSuppressor(config.overlap_seconds + 0.5)
        self._event_handlers: list[EventHandler] = []
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._loopback_lock = threading.Lock()
        self._loopback_generation = 0
        self._loopback_blocks: dict[str, deque] = {}
        self._threads: list[threading.Thread] = []
        # Recorder -> fan-out hand-off; the fan-out thread never blocks, so this stays near empty.
        self._raw_chunk_queue: queue.Queue[AudioChunk | None] = queue.Queue(maxsize=RAW_CHUNK_QUEUE_SIZE)
        self._transcription_queue: queue.Queue[AudioChunk | None] = queue.Queue(
            maxsize=transcription_queue_limit(config.chunk_seconds, config.overlap_seconds)
        )
        self._skipped_seconds = 0.0
        self._stop_requested_at: float | None = None
        self._pending_transcription_chunks: set[int] = set()
        self._active_transcription_chunk: AudioChunk | None = None
        self._transcript_save_error_reported = False
        self._audio_block_count = 0
        self._audio_peak_rms = 0.0
        self._audio_chunk_count = 0
        self._state_lock = threading.RLock()

    def on_event(self, handler: EventHandler) -> None:
        self._event_handlers.append(handler)

    def start(self) -> None:
        _force_offline_mode()
        errors = self.config.validate()
        if errors:
            raise ValueError("\n".join(errors))
        self._stop_event.clear()
        self._set_paused(False)
        with self._state_lock:
            self._audio_block_count = 0
            self._audio_peak_rms = 0.0
            self._audio_chunk_count = 0
        self._emit("status", {"message": "Loading models"})
        self._emit("log", {"message": "Using local speech detection. ONNX voice activity detection is disabled."})

        self._threads = [
            threading.Thread(target=self._recording_loop, name="recorder", daemon=True),
            threading.Thread(target=self._fanout_loop, name="chunk-fanout", daemon=True),
            threading.Thread(target=self._transcription_loop, name="transcription", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        self._emit("status", {"message": "Recording"})

    def stop(self) -> None:
        self._emit("status", {"message": "Stopping"})
        self._stop_requested_at = time.monotonic()
        self._stop_event.set()
        for thread in self._threads:
            thread.join()
        self._save_transcript_snapshot(final=True)
        with self._state_lock:
            diagnostic = microphone_health_message(
                self._audio_block_count,
                self._audio_peak_rms,
                self._audio_chunk_count,
                str(self.config.capture_mode or "").strip().lower(),
            )
        if diagnostic and not self.store.snapshot():
            self._emit("error", {"message": diagnostic})
        self._emit("status", {"message": "Stopped"})

    def _set_paused(self, paused: bool) -> None:
        with self._loopback_lock:
            if self._pause_event.is_set() == paused:
                return
            if paused:
                self._pause_event.set()
            else:
                self._pause_event.clear()
            self._loopback_generation += 1
            for blocks in self._loopback_blocks.values():
                blocks.clear()

    def pause(self) -> None:
        self._set_paused(True)
        self._emit("status", {"message": "Paused"})

    def resume(self) -> None:
        self._set_paused(False)
        self._emit("status", {"message": "Recording"})

    def _recording_loop(self) -> None:
        try:
            import numpy as np
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover - environment-dependent
            self._emit("error", {"message": f"Audio stack unavailable: {exc}"})
            self._raw_chunk_queue.put(None)
            return

        model_sample_rate = self.config.sample_rate
        capture_mode = str(self.config.capture_mode or "").strip().lower()
        if capture_mode not in {CAPTURE_MODE_MIC, CAPTURE_MODE_LOOPBACK, CAPTURE_MODE_MIXED}:
            capture_mode = CAPTURE_MODE_MIC

        specs = []
        if capture_mode in {CAPTURE_MODE_MIC, CAPTURE_MODE_MIXED}:
            specs.append((CAPTURE_SOURCES_MIC, self.config.input_device))
        if capture_mode in {CAPTURE_MODE_LOOPBACK, CAPTURE_MODE_MIXED}:
            specs.append((CAPTURE_SOURCES_LOOPBACK, self.config.loopback_id))

        if not specs:
            self._emit(
                "error",
                {"message": "No capture source selected. Select microphone, system audio, or mixed capture."},
            )
            self._raw_chunk_queue.put(None)
            return

        chunk_samples = int(self.config.chunk_seconds * model_sample_rate)
        overlap_samples = int(self.config.overlap_seconds * model_sample_rate)
        keep_samples = max(0, overlap_samples)
        step_samples = max(1, chunk_samples - keep_samples)
        chunk_index = 0
        accumulated = np.empty((0,), dtype=np.float32)

        source_queues: dict[str, InputBlockBuffer] = {}
        source_buffers: dict[str, np.ndarray] = {}
        source_rates: dict[str, int] = {}
        source_preprocessors: dict[str, AudioPreprocessor] = {}
        active_sources = {name for name, _ in specs}
        capture_threads: list[threading.Thread] = []
        allow_fallback = self.config.allow_mixed_fallback is True

        def emit_level(level: float) -> None:
            self._emit("level", {"rms": level, "percent": rms_to_meter_percent(level)})

        def emit_chunks() -> None:
            nonlocal accumulated, chunk_index
            while accumulated.size >= chunk_samples:
                start_time = max(
                    0.0,
                    (chunk_index * (chunk_samples - keep_samples)) / model_sample_rate,
                )
                samples = accumulated[:chunk_samples].copy()
                with self._state_lock:
                    self._audio_chunk_count += 1
                if audio_chunk_has_activity(samples, DEFAULT_NOISE_FLOOR):
                    self._emit("log", {"message": f"Audio chunk {chunk_index} captured ({self.config.chunk_seconds:.1f}s)"})
                    self._raw_chunk_queue.put(
                        AudioChunk(
                            chunk_index,
                            start_time,
                            samples,
                            model_sample_rate,
                            captured_at=time.monotonic(),
                        )
                    )
                else:
                    self._emit("log", {"message": f"No speech detected in chunk {chunk_index}"})
                chunk_index += 1
                accumulated = accumulated[chunk_samples - keep_samples :]

        def flush_final() -> None:
            nonlocal accumulated, chunk_index
            if accumulated.size <= model_sample_rate // 2:
                return
            start_time = max(0.0, (chunk_index * (chunk_samples - keep_samples)) / model_sample_rate)
            samples = accumulated.copy()
            accumulated = np.empty((0,), dtype=np.float32)
            with self._state_lock:
                self._audio_chunk_count += 1
            if audio_chunk_has_activity(samples, DEFAULT_NOISE_FLOOR):
                self._emit("log", {"message": f"Final audio chunk {chunk_index} captured"})
                self._raw_chunk_queue.put(
                    AudioChunk(
                        chunk_index,
                        start_time,
                        samples,
                        model_sample_rate,
                        captured_at=time.monotonic(),
                        is_final=True,
                    )
                )
            else:
                self._emit("log", {"message": f"No speech detected in final chunk {chunk_index}"})

        def source_available(name: str) -> bool:
            return name in source_queues and not source_queues[name].closed.is_set()

        def update_active_sources() -> bool:
            nonlocal active_sources
            # Start with every requested input. Only an authorized fallback can shrink this set.
            remaining = {name for name in active_sources if source_available(name)}
            if self._stop_event.is_set():
                return False
            if remaining == active_sources:
                return True
            if capture_mode != CAPTURE_MODE_MIXED:
                return False

            if remaining and allow_fallback:
                active_sources = remaining
                label = "microphone" if CAPTURE_SOURCES_MIC in remaining else "system audio"
                self._emit("log", {"message": f"Mixed fallback active: continuing with {label} only."})
                return True

            self._stop_event.set()
            message = (
                "Mixed capture stopped because a source failed and fallback is disabled. "
                "Switch to loopback/mic mode or enable mixed fallback."
                if remaining else "Both mixed capture sources ended."
            )
            self._emit("error", {"message": message})
            self._emit("fatal", {"source": "capture", "message": message})
            return False

        def mix_to_buffer() -> None:
            nonlocal accumulated
            if len(active_sources) < 2:
                return
            active = list(active_sources)
            max_len = max((source_buffers[name].size for name in active), default=0)
            if max_len <= 0:
                return

            block_len = min(max_len, chunk_samples)
            block = np.zeros(block_len, dtype=np.float32)
            for source_name in active:
                source_audio = source_buffers[source_name]
                take = min(source_audio.size, block_len)
                if take <= 0:
                    continue
                block[:take] += source_audio[:take].astype(np.float32)
                source_buffers[source_name] = source_audio[take:]

            block = np.clip(block, -1.1, 1.1)
            peak = float(np.max(np.abs(block))) if block.size else 0.0
            if peak > 1.0:
                block = np.clip(block / peak, -1.0, 1.0)

            accumulated = np.concatenate([accumulated, block])

        def open_capture_stream(source_name: str, device: int | str | None, source_rate: int, q: InputBlockBuffer) -> None:
            def callback(indata: Any, frames: int, callback_time: Any, status: Any) -> None:
                del frames
                del callback_time
                if status:
                    self._emit("log", {"message": str(status)})
                if not self._pause_event.is_set():
                    q.push_from_callback(indata)

            if source_name == CAPTURE_SOURCES_LOOPBACK:
                if os.name != "nt":
                    raise RuntimeError("Loopback capture requires Windows.")
                record_loopback(device, source_rate, q)
                return

            kwargs: dict[str, Any] = {
                "samplerate": source_rate,
                "channels": 1,
                "dtype": "float32",
                "device": device,
                "callback": callback,
            }

            self._emit("log", {"message": f"Opening {source_name} stream..."})
            with sd.InputStream(**kwargs):
                q.ready.set()
                self._emit(
                    "log",
                    {
                        "message": (
                            f"{source_name} stream opened: {_resolve_capture_source_label(source_name, device, sd)} "
                            f"@ {source_rate} Hz"
                        )
                    },
                )
                self._stop_event.wait()

            q.close()

        def record_loopback(device: str | None, source_rate: int, q: InputBlockBuffer) -> None:
            self._emit("log", {"message": f"Opening {CAPTURE_SOURCES_LOOPBACK} stream..."})
            block_frames = max(1, source_rate // 10)
            # Import before joining COM: soundcard joins COM itself on first import and treats "already joined"
            # (S_FALSE) as an error.
            import soundcard

            device_blocks: dict[str, deque] = {}
            device_threads: dict[str, threading.Thread] = {}
            blocks_lock = self._loopback_lock
            with blocks_lock:
                self._loopback_blocks = device_blocks

            def record_device(device_id: str, name: str) -> None:
                try:
                    with com_initialized():
                        loopback = soundcard.get_microphone(id=device_id, include_loopback=True)
                        # SoundCard can fall back to a name match if an endpoint vanished since the scan.
                        if loopback.id != device_id or not loopback.isloopback:
                            raise RuntimeError("Playback endpoint changed before recording started.")
                        while not self._stop_event.is_set():
                            with blocks_lock:
                                if device_id not in device_blocks:
                                    return
                                generation = self._loopback_generation
                            if self._pause_event.is_set():
                                self._stop_event.wait(0.05)
                                continue
                            # SoundCard can retain part of a frame block between reads. Reopen
                            # after a transition so neither that tail nor the device backlog survives.
                            with loopback.recorder(samplerate=source_rate, blocksize=block_frames) as recorder:
                                self._emit("log", {"message": f"System audio: listening to {name} @ {source_rate} Hz"})
                                while not self._stop_event.is_set():
                                    block = np.asarray(recorder.record(numframes=block_frames), dtype=np.float32)
                                    with blocks_lock:
                                        if device_id not in device_blocks:
                                            return  # Retired while the native read was in progress.
                                        if generation != self._loopback_generation or self._stop_event.is_set():
                                            break
                                        # Some meeting apps play voices on one side only.
                                        device_blocks[device_id].append(block.mean(axis=1))
                except Exception as exc:
                    # Unplugged mid-meeting: the other devices carry on, and the rescan picks it up if it returns.
                    if not self._stop_event.is_set():
                        self._emit("log", {"message": f"System audio: stopped listening to {name} ({exc})"})

            missing_output = False

            def listen_to_new_devices(first_scan: bool) -> None:
                nonlocal missing_output
                try:
                    speakers = loopback_speakers(device)
                except Exception as exc:
                    if first_scan:
                        raise
                    if device is None or not isinstance(exc, _PlaybackEndpointError):
                        return  # A failed enumeration tells us nothing about existing recorders.
                    if not missing_output:
                        self._emit("log", {"message": "Selected output unavailable. Reconnect it or choose another output."})
                    speakers = []
                missing_output = device is not None and not speakers
                # Removing a queue discards buffered audio and retires its producer.
                # Wait for the old thread to exit before reusing a reconnected ID.
                active_ids = {speaker.id for speaker in speakers}
                with blocks_lock:
                    for device_id in device_blocks.keys() - active_ids:
                        del device_blocks[device_id]
                for speaker in speakers:
                    device_id = str(speaker.id)
                    running = device_threads.get(device_id)
                    if running is not None and running.is_alive():
                        continue
                    with blocks_lock:
                        device_blocks[device_id] = deque(maxlen=LOOPBACK_MAX_PENDING_BLOCKS)
                    thread = threading.Thread(
                        target=record_device,
                        args=(device_id, str(speaker.name)),
                        name=f"capture-loopback-{len(device_threads)}",
                        daemon=True,
                    )
                    device_threads[device_id] = thread
                    thread.start()
                if first_scan and not speakers:
                    self._emit("log", {"message": "System audio: no playback device yet; waiting for headset or speakers."})

            try:
                # The whole scan-and-mix loop stays in COM: soundcard reads device names and ids through COM.
                with com_initialized():
                    listen_to_new_devices(first_scan=True)
                    q.ready.set()
                    next_scan = time.monotonic() + LOOPBACK_RESCAN_SECONDS
                    waiting_since: float | None = None
                    while not self._stop_event.is_set():
                        now = time.monotonic()
                        if now >= next_scan:
                            listen_to_new_devices(first_scan=False)
                            next_scan = now + LOOPBACK_RESCAN_SECONDS
                        with blocks_lock:
                            live = [device_id for device_id in device_blocks if device_threads[device_id].is_alive()]
                            pending = [blocks for blocks in device_blocks.values() if blocks]
                            # Mix once every live device has its next block, or after a short wait so one stalled
                            # device cannot hold up the rest. Idle devices deliver silence, so they add nothing.
                            all_ready = all(device_blocks[device_id] for device_id in live)
                            waited = waiting_since is not None and now - waiting_since >= LOOPBACK_MIX_WAIT_SECONDS
                            if pending and (all_ready or waited):
                                mixed = sum(blocks.popleft() for blocks in pending)
                                q.push_from_callback(np.clip(mixed, -1.0, 1.0))
                                waiting_since = None
                                continue
                        if pending and waiting_since is None:
                            waiting_since = now
                        time.sleep(0.01)
            finally:
                # Retire every output even if a later device failed to start and the mic continues.
                q.close()
                with blocks_lock:
                    device_blocks.clear()
                for thread in device_threads.values():
                    if thread.is_alive():
                        thread.join(timeout=1.0)

        def run_capture(source_name: str, device: int | str | None, source_rate: int, q: InputBlockBuffer) -> None:
            # A capture thread that dies silently leaves recording waiting forever on an empty queue.
            try:
                open_capture_stream(source_name, device, source_rate, q)
            except Exception as exc:
                if not q.closed.is_set():
                    q.close()
                self._emit("error", {"message": f"{source_name} capture failed: {exc}"})

        for source_name, source_device in specs:
            try:
                if source_name == CAPTURE_SOURCES_LOOPBACK:
                    # SoundCard converts all outputs to a common rate. The default only supplies that rate.
                    source_rate = preferred_output_sample_rate(sd, default_wasapi_output_device(), model_sample_rate)
                else:
                    source_rate = preferred_input_sample_rate(sd, source_device, model_sample_rate)
                source_queues[source_name] = InputBlockBuffer()
                source_buffers[source_name] = np.empty((0,), dtype=np.float32)
                source_rates[source_name] = source_rate
                source_preprocessors[source_name] = AudioPreprocessor(source_rate)

                thread = threading.Thread(
                    target=run_capture,
                    args=(source_name, source_device, source_rate, source_queues[source_name]),
                    name=f"capture-{source_name}",
                    daemon=True,
                )
                thread.start()
                capture_threads.append(thread)
            except Exception as exc:
                source_queues.pop(source_name, None)
                self._emit("error", {"message": f"{source_name} could not be started: {exc}"})

        try:
            if not source_queues and capture_mode != CAPTURE_MODE_MIXED:
                self._emit("error", {"message": "No active capture sources started."})
            if not update_active_sources():
                return

            # A started thread can still fail while opening its stream. Keep peer audio in the
            # bounded input queues until the selected streams have opened or fallback is approved.
            while capture_mode == CAPTURE_MODE_MIXED and not all(
                source_queues[name].ready.is_set() for name in active_sources
            ):
                if self._stop_event.wait(0.02) or not update_active_sources():
                    return

            while not self._stop_event.is_set():
                for source_name in active_sources:
                    source_queue = source_queues[source_name]
                    # A busy input must not keep us draining its queue after its peer has closed.
                    while not self._stop_event.is_set() and all(source_available(name) for name in active_sources):
                        try:
                            block = source_queue.pop(timeout=0.02)
                        except queue.Empty:
                            break
                        if block is None:
                            del source_queues[source_name]
                            break

                        samples = np.asarray(block, dtype=np.float32).reshape(-1)
                        cleaned = source_preprocessors[source_name].process(samples)
                        level = float(np.sqrt(np.mean(np.square(cleaned)))) if cleaned.size else 0.0
                        with self._state_lock:
                            self._audio_block_count += 1
                            self._audio_peak_rms = max(self._audio_peak_rms, level)
                        emit_level(level)
                        source_buffers[source_name] = np.concatenate(
                            [
                                source_buffers[source_name],
                                resample_audio(cleaned, source_rates[source_name], model_sample_rate),
                            ]
                        )

                if not update_active_sources():
                    break

                if capture_mode == CAPTURE_MODE_MIXED and len(active_sources) >= 2:
                    mix_to_buffer()
                    emit_chunks()
                elif active_sources:
                    source_name = next(iter(active_sources))
                    while source_buffers[source_name].size >= step_samples and not self._stop_event.is_set():
                        take = min(source_buffers[source_name].size, step_samples)
                        segment = source_buffers[source_name][:take]
                        source_buffers[source_name] = source_buffers[source_name][take:]
                        accumulated = np.concatenate([accumulated, segment.astype(np.float32)])
                        emit_chunks()
                else:
                    break

                if not any(source_buffers.get(name, np.empty((0,), dtype=np.float32)).size for name in active_sources):
                    time.sleep(0.02)

            if self._stop_event.is_set():
                flush_final()
        except Exception as exc:  # pragma: no cover - environment-dependent
            self._emit("error", {"message": f"Recording failed: {exc}"})
        finally:
            self._stop_event.set()
            for thread in capture_threads:
                thread.join(timeout=0.5)
            self._raw_chunk_queue.put(None)



    def _fanout_loop(self) -> None:
        while True:
            chunk = self._raw_chunk_queue.get()
            if chunk is None:
                self._emit("status", {"message": "Finishing transcription"})
                self._enqueue_for_transcription(None)
                return
            with self._state_lock:
                self._pending_transcription_chunks.add(chunk.index)
            self._enqueue_for_transcription(chunk)
            self._emit_transcription_lag(active=True)

    def _enqueue_for_transcription(self, item: AudioChunk | None) -> None:
        """Queue without ever blocking the recorder: past the backlog limit the oldest chunk is skipped."""
        while True:
            try:
                self._transcription_queue.put_nowait(item)
                return
            except queue.Full:
                pass
            try:
                dropped = self._transcription_queue.get_nowait()
            except queue.Empty:
                continue
            if not isinstance(dropped, AudioChunk):
                continue
            skipped = max(0.0, audio_chunk_duration_seconds(dropped) - self.config.overlap_seconds)
            with self._state_lock:
                self._pending_transcription_chunks.discard(dropped.index)
                self._skipped_seconds += skipped
                total_skipped = self._skipped_seconds
            minutes = MAX_BACKLOG_SECONDS / 60
            self._emit(
                "warning",
                {
                    "message": (
                        f"Transcription fell {minutes:.0f} min behind, so {skipped:.0f} s of the oldest "
                        f"untranscribed audio was skipped ({total_skipped:.0f} s skipped so far)."
                    ),
                    "skipped_seconds": total_skipped,
                },
            )

    def _queued_audio_seconds(self) -> float:
        total = 0.0
        with self._transcription_queue.mutex:
            queued_items = list(self._transcription_queue.queue)
        for item in queued_items:
            if isinstance(item, AudioChunk):
                total += audio_chunk_duration_seconds(item)
        return total

    def _emit_transcription_lag(self, active: bool, current_chunk: AudioChunk | None = None) -> None:
        chunks: list[AudioChunk] = []
        with self._transcription_queue.mutex:
            chunks.extend(
                item for item in self._transcription_queue.queue if isinstance(item, AudioChunk)
            )
        with self._state_lock:
            active_chunk = self._active_transcription_chunk
        if active_chunk is not None:
            chunks.append(active_chunk)
        if current_chunk is not None:
            chunks.append(current_chunk)
        behind_seconds = 0.0
        if chunks:
            oldest = min(chunk.captured_at for chunk in chunks)
            behind_seconds = max(0.0, time.monotonic() - oldest)
        self._emit("lag", {"behind_seconds": behind_seconds, "active": active and behind_seconds > 0})

    def _save_transcript_snapshot(self, final: bool = False) -> Path | None:
        rows = self.store.snapshot()
        try:
            self.writer.refresh(rows)
            return self.writer.path
        except Exception as exc:
            if final:
                try:
                    recovery_path = self.writer.write_recovery(rows)
                except Exception as recovery_exc:
                    self._emit(
                        "error",
                        {
                            "message": (
                                f"Transcript save failed: {exc}. "
                                f"Recovery transcript save also failed: {recovery_exc}"
                            )
                        },
                    )
                    return None
                self._emit(
                    "error",
                    {
                        "message": (
                            f"Transcript save failed: {exc}. "
                            f"Recovery transcript saved to {recovery_path}"
                        )
                    },
                )
                return recovery_path
            if not self._transcript_save_error_reported or isinstance(exc, TranscriptBackupError):
                self._transcript_save_error_reported = True
                self._emit(
                    "error",
                    {
                        "message": (
                            f"Transcript save failed: {exc}. "
                            "Continuing transcription in memory; close apps syncing or opening the transcript file."
                        )
                    },
                )
            return None

    def _transcription_loop(self) -> None:
        try:
            if not whisper_model_is_loaded(self.config):
                self._emit("log", {"message": "Loading Whisper model..."})
            model = self._load_whisper_model()
            fallback = getattr(model, "fallback_reason", "")
            if fallback:
                self._emit("model_fallback", {"message": fallback})
            self._emit("log", {"message": "Whisper model ready"})
        except Exception as exc:
            # Without a model nothing can be transcribed; stop capturing instead of queueing audio forever.
            self._stop_event.set()
            self._emit("error", {"message": f"Whisper model load failed: {exc}"})
            self._emit("fatal", {"message": f"Whisper model load failed: {exc}"})
            return

        untranscribed_seconds = 0.0
        while True:
            chunk = self._transcription_queue.get()
            if chunk is None:
                if untranscribed_seconds > 0:
                    self._emit(
                        "warning",
                        {
                            "message": (
                                f"Stopped after {STOP_DRAIN_TIMEOUT_SECONDS:.0f} s of catch-up: "
                                f"{untranscribed_seconds:.0f} s of recorded audio was not transcribed."
                            ),
                            "untranscribed_seconds": untranscribed_seconds,
                        },
                    )
                self._emit("lag", {"behind_seconds": 0.0, "active": False})
                return
            stop_at = self._stop_requested_at
            if stop_at is not None and time.monotonic() - stop_at > STOP_DRAIN_TIMEOUT_SECONDS:
                # Stop must not wait without limit for a long backlog: drain the rest without transcribing it.
                untranscribed_seconds += max(0.0, audio_chunk_duration_seconds(chunk) - self.config.overlap_seconds)
                with self._state_lock:
                    self._pending_transcription_chunks.discard(chunk.index)
                continue
            try:
                with self._state_lock:
                    self._active_transcription_chunk = chunk
                self._emit_transcription_lag(active=True, current_chunk=chunk)
                self._emit("log", {"message": f"Transcribing chunk {chunk.index}..."})
                started_at = time.monotonic()
                segment_count = 0
                segments, _info = model.transcribe(
                    chunk.samples,
                    language=self.config.language,
                    vad_filter=False,
                    word_timestamps=False,
                    beam_size=1,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.4,
                )
                if getattr(model, "fallback_reason", "") != fallback:
                    fallback = model.fallback_reason
                    self._emit("model_fallback", {"message": fallback})
                for segment in segments:
                    text = getattr(segment, "text", "").strip()
                    if not transcription_segment_is_usable(segment, text):
                        continue
                    start = chunk.start_time + float(getattr(segment, "start", 0.0))
                    end = chunk.start_time + float(getattr(segment, "end", start))
                    if self.duplicate_suppressor.is_duplicate(start, text):
                        continue
                    row = self.store.add_transcript(chunk.index, start, end, text)
                    segment_count += 1
                    self._save_transcript_snapshot(final=False)
                    self._emit("transcript", {"row": row})
                if segment_count == 0:
                    self._emit("log", {"message": f"No speech detected in chunk {chunk.index}"})
                elapsed = time.monotonic() - started_at
                behind_after = max(0.0, time.monotonic() - chunk.captured_at)
                self._emit(
                    "log",
                    {
                        "message": (
                            f"Chunk {chunk.index} transcribed in {elapsed:.1f}s; "
                            f"{behind_after:.1f}s behind realtime"
                        )
                    },
                )
            except Exception as exc:  # pragma: no cover - environment-dependent
                self._emit("error", {"message": f"Transcription failed for chunk {chunk.index}: {exc}"})
            finally:
                with self._state_lock:
                    self._active_transcription_chunk = None
                    self._pending_transcription_chunks.discard(chunk.index)
                self._emit_transcription_lag(active=True)

    def _load_whisper_model(self) -> Any:
        return load_whisper_model(self.config)

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        for handler in list(self._event_handlers):
            try:
                handler(event_type, payload)
            except Exception:
                continue


_model_cache: dict[tuple[Any, ...], Any] = {}
_warmed_models: set[tuple[Any, ...]] = set()
# Approved repo id each cached model was verified as, or None for a custom folder that was not checked.
_verified_models: dict[tuple[Any, ...], str | None] = {}
# Disposal only. A configured path can become ambiguous or point elsewhere after a successful load.
_model_unload_keys: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_model_cache_lock = threading.Lock()


def _model_selection(config: EngineConfig) -> tuple[Any, ...]:
    device = config.device.strip()
    return (
        Path(config.whisper_model_dir).absolute(),
        device.lower(),
        config.compute_type,
        effective_cpu_threads(config.cpu_threads, device),
        config.num_workers,
    )


def _model_cache_key(config: EngineConfig) -> tuple[Any, ...]:
    # Apply policy before resolving a path or looking up any cached instance.
    repo = selected_model_repo(config.whisper_model_dir)
    folder, *settings = _model_selection(config)
    return (
        str(folder.resolve()),
        *settings,
        # A setup junction can make a previously custom folder managed without changing its resolved path.
        repo,
    )


def load_whisper_model(config: EngineConfig) -> Any:
    """Return the loaded model for this config, loading it only once per app session.

    Loading distil-large-v3.5 takes about 10 seconds on a laptop CPU, so the GUI preloads it at start-up
    and every recording or file job reuses the same instance.
    """
    _force_offline_mode()
    key = _model_cache_key(config)
    with _model_cache_lock:
        model = _model_cache.get(key)
        if model is None:
            # Every fresh load re-checks a setup-managed model against the approved digests (TM-004). A failed
            # check raises before the model files are parsed.
            backend = _model_backend(config.device)
            repo_id = verify_managed_model(config.whisper_model_dir, backend=backend)
            if repo_id != key[-1]:
                raise ModelIntegrityError("The model folder changed during verification. Reload the model.")
            model = _create_whisper_model(config, backend, repo_id)
            _model_cache[key] = model
            _verified_models[key] = repo_id
        _model_unload_keys[_model_selection(config)] = key
        return model


def verified_model_repo(config: EngineConfig) -> str | None:
    """Approved repo id the loaded model was verified as; None when it came from an unchecked custom folder."""
    with _model_cache_lock:
        return _verified_models.get(_model_cache_key(config))


def preload_whisper_model(config: EngineConfig) -> Any:
    """Load the model and run one short silent transcription so the first real chunk is not slowed by warm-up."""
    import numpy as np

    model = load_whisper_model(config)
    key = _model_cache_key(config)
    with _model_cache_lock:
        if key in _warmed_models:
            return model
    segments, _info = model.transcribe(
        np.zeros(16_000, dtype=np.float32),
        language=config.language,
        vad_filter=False,
        beam_size=1,
        condition_on_previous_text=False,
    )
    list(segments)
    with _model_cache_lock:
        _warmed_models.add(key)
    return model


def whisper_model_is_loaded(config: EngineConfig) -> bool:
    with _model_cache_lock:
        return _model_cache_key(config) in _model_cache


def unload_whisper_model(config: EngineConfig) -> bool:
    """Drop the cached model so its memory (and GPU memory for OpenVINO) is released. Returns True if one was loaded."""
    import gc

    with _model_cache_lock:
        key = _model_unload_keys.get(_model_selection(config))
        if key is None:
            return False
        # Multiple configured paths can have shared this instance through cache hits.
        for selection, loaded_key in list(_model_unload_keys.items()):
            if loaded_key == key:
                del _model_unload_keys[selection]
        model = _model_cache.pop(key, None)
        _warmed_models.discard(key)
        _verified_models.pop(key, None)
    unloaded = model is not None
    if key[1] == "vulkan" and unloaded:
        model.close()
    del model
    gc.collect()
    return unloaded


def clear_whisper_model_cache() -> None:
    with _model_cache_lock:
        for key, model in _model_cache.items():
            if key[1] == "vulkan":
                model.close()
        _model_cache.clear()
        _warmed_models.clear()
        _verified_models.clear()
        _model_unload_keys.clear()


def _create_whisper_model(config: EngineConfig, backend: str, repo_id: str | None) -> Any:
    if not Path(config.whisper_model_dir).is_dir():
        raise FileNotFoundError(f"Whisper model folder not found: {config.whisper_model_dir}")
    device = config.device.strip()
    if backend == "vulkan":
        from vulkan_model import VulkanModel

        def load_cpu():
            # A device can fail hours after preload. Recheck before opening the CPU files.
            cpu_repo = verify_managed_model(config.whisper_model_dir, backend="ctranslate2")
            if cpu_repo != repo_id:
                raise ModelIntegrityError("The model folder changed before CPU fallback. Reload the model.")
            cpu = replace(config, device="cpu", compute_type="int8")
            return _create_whisper_model(cpu, "ctranslate2", cpu_repo)

        return VulkanModel(Path(config.whisper_model_dir), effective_cpu_threads(config.cpu_threads, device), load_cpu)
    if backend == "openvino":
        _, _, openvino_device = device.partition(":")
        return OpenVinoWhisperModel(
            config.whisper_model_dir, openvino_device or "GPU", config.language, repo_id=repo_id
        )

    from faster_whisper import WhisperModel

    model_kwargs: dict[str, Any] = {
        "device": device,
        "compute_type": config.compute_type,
        "local_files_only": True,
    }
    cpu_threads = effective_cpu_threads(config.cpu_threads, device)
    if cpu_threads > 0:
        model_kwargs["cpu_threads"] = cpu_threads
    if config.num_workers > 0:
        model_kwargs["num_workers"] = config.num_workers
    with loader_model_dir(config.whisper_model_dir, repo_id, backend) as model_dir:
        return WhisperModel(model_dir, **model_kwargs)


def list_input_devices() -> list[dict[str, Any]]:
    try:
        import sounddevice as sd
    except Exception:
        return []
    devices = []
    try:
        hostapis = sd.query_hostapis()
    except Exception:
        hostapis = []
    for index, device in enumerate(sd.query_devices()):
        if int(device.get("max_input_channels", 0)) > 0:
            hostapi_index = int(device.get("hostapi", -1))
            hostapi_name = ""
            default_wasapi = False
            if 0 <= hostapi_index < len(hostapis):
                hostapi_name = str(hostapis[hostapi_index].get("name", ""))
                default_wasapi = (
                    "wasapi" in hostapi_name.lower() and hostapis[hostapi_index].get("default_input_device") == index
                )
            devices.append(
                {
                    "index": index,
                    "name": device.get("name", f"Input {index}"),
                    "hostapi": hostapi_name,
                    "default_wasapi": default_wasapi,
                    "channels": device.get("max_input_channels", 0),
                    "default_samplerate": device.get("default_samplerate"),
                }
            )
    return devices


def list_output_devices() -> list[dict[str, str]]:
    """Use the same Windows endpoint IDs for discovery, validation and capture."""
    if os.name != "nt":
        return []
    import soundcard  # Import before joining COM, as in record_loopback.

    with com_initialized():
        return [{"id": speaker.id, "name": speaker.name} for speaker in loopback_speakers(None)]
