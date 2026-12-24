from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import ssl
import stat
import subprocess
import sys
import threading
import tempfile
import time
import ctypes
from contextlib import contextmanager
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

# pythonw.exe starts .pyw files without console streams; tqdm expects writable streams.
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from app_config import append_error_log, application_root, error_log_root, source_root
import deployment_policy
import model_integrity
import openai_models
import model_picker
import vulkan_assets
from model_integrity import (
    MODEL_MANIFEST_FILE,
    MODEL_SOURCE_FILE,
    faster_whisper_missing_files,
    file_sha256,
    openvino_missing_files,
    read_model_source_details,
    write_model_source,
)


REQUIRED_IMPORTS: dict[str, str] = {
    "PySide6": "PySide6",
    "sounddevice": "sounddevice",
    "soundcard": "soundcard",
    "faster-whisper": "faster_whisper",
    "av": "av",
    "huggingface_hub": "huggingface_hub",
    "truststore": "truststore",
}

DEFAULT_MODEL_DIRS = ("faster-whisper",)
OPTIONAL_MODEL_DIRS: tuple[str, ...] = ()
MODEL_DIRS = DEFAULT_MODEL_DIRS + OPTIONAL_MODEL_DIRS
MODEL_GUIDES: dict[str, str] = {
    "openai-turbo": "OpenAI Whisper Large V3 Turbo, converted locally for faster-whisper on CPU.\n",
    "openai-small-en": "OpenAI Whisper Small English, converted locally for faster-whisper on CPU.\n",
    "faster-whisper": (
        "Default CPU setup downloads distil-whisper/distil-large-v3.5-ct2 here (about 1.5 GB).\n\n"
        "Required files:\n"
        "- model.bin\n"
        "- config.json\n"
        "- tokenizer.json\n"
        "- vocabulary.json or vocabulary.txt\n"
        "- preprocessor_config.json (for 128 mel-bin models such as distil-large-v3.5)\n\n"
        "Source model: distil-whisper/distil-large-v3.5-ct2\n"
    ),
    "openvino-whisper": (
        "Intel GPU setup downloads OpenVINO/whisper-large-v3-turbo-int8-ov here.\n\n"
        "Model size: 828 MB. Requires OpenVINO 2026.1 or newer.\n\n"
        "Required files include OpenVINO IR XML/BIN files and tokenizer files.\n\n"
        "Setup replaces a stale default model in place using the temporary "
        "models/.openvino-whisper.rollback folder and restores it if replacement fails.\n\n"
        "Source model: OpenVINO/whisper-large-v3-turbo-int8-ov\n"
    ),
}
SETUP_MARKER = ".setup_complete"
IMPORTANT_MESSAGE_SECONDS = 5
LAUNCH_COUNTDOWN_FONT_SIZE = 30
RUNTIME_DIR = ".runtime"
PACKAGE_DIR = "site-packages"
# Records which Python built site-packages; compiled wheels for one version do not import on another.
PACKAGE_PYTHON_FILE = "site-packages-python.txt"
RUNTIME_ENV = "LOCAL_WHISPER_RUNTIME_ROOT"
RUNTIME_APP_FOLDER_ENV = "LOCAL_WHISPER_RUNTIME_APP_FOLDER_NAME"
RUNTIME_APP_FOLDER_NAME = "OfflineMeetingTranscriberRuntime"
OPENVINO_MODEL_CONFIG_SIGNATURE = {
    "d_model": 1280,
    "encoder_layers": 32,
    "decoder_layers": 4,
    "num_mel_bins": 128,
}
APP_PUBLISHER = "Ameen Khan"
APP_VERSION = "local"
BASE_REQUIREMENTS_FILE = "requirements.txt"
# OpenVINO model-converter telemetry: never needed here, and left out of the lock files.
UNWANTED_PACKAGE_PATTERNS = ("openvino_telemetry", "openvino_telemetry-*.dist-info")
FASTER_WHISPER_ALLOW_PATTERNS = (
    "model.bin",
    "config.json",
    "tokenizer.json",
    "vocabulary.*",
    "preprocessor_config.json",
)
NPM_DOTS5_SPINNER_FRAMES = ("⠋", "⠙", "⠚", "⠞", "⠖", "⠦", "⠴", "⠲", "⠳", "⠓")
HF_OFFLINE_ENV_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
HF_PROGRESS_ENV_VARS = ("HF_HUB_DISABLE_PROGRESS_BARS", "HF_HUB_DISABLE_TELEMETRY")
CA_BUNDLE_ENV = "LOCAL_WHISPER_CA_BUNDLE"
TLS_CERT_ENV_VARS = ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE")
CA_BUNDLE_FILENAMES = ("company-ca.pem", "corporate-ca.pem", "ca-bundle.pem")
WINDOWS_CA_BUNDLE_NAME = "windows-ca-bundle.pem"
SETUP_CPU_LIMIT_PERCENT = 25
JobObjectCpuRateControlInformation = 15
JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1
JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4
PROCESS_TERMINATE = 0x0001
PROCESS_SET_QUOTA = 0x0100
INSTALL_LOG_FILE_NAME = "install_log.txt"
SETUP_PROGRESS_STYLE = "Setup.Horizontal.TProgressbar"
DETAIL_PROGRESS_STYLE = "Detail.Horizontal.TProgressbar"
COMPLETE_PROGRESS_STYLE = "Complete.Horizontal.TProgressbar"
STEP_WEIGHTS = {
    "Checking Python runtime": 2,
    "Preparing app folders": 2,
    "Checking Python packages": 3,
    "Installing Python packages": 40,
    "Downloading AI models": 50,
    "Checking local model folders": 1,
    "Finishing setup": 1,
    "Launching transcriber": 1,
}
MODEL_DOWNLOAD_POLL_SECONDS = 0.25

BOOTSTRAP_STEPS = [
    "Checking Python runtime",
    "Preparing app folders",
    "Checking Python packages",
    "Installing Python packages",
    "Downloading AI models",
    "Checking local model folders",
    "Finishing setup",
    "Launching transcriber",
]


class BootstrapStatus(StrEnum):
    READY = "ready"
    MISSING = "missing"


class StepState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    WARNING = "warning"
    ERROR = "error"


class GpuVendor(StrEnum):
    NVIDIA = "nvidia"
    INTEL = "intel"
    AMD = "amd"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PipProgressEvent:
    phase: str
    detail: str
    progress_percent: int | None = None
    raw_line: str = ""


@dataclass(frozen=True)
class CliDownloadStatus:
    progress_percent: int
    current_bytes: int
    total_bytes: int
    current_text: str
    total_text: str
    speed_text: str = ""
    eta_text: str = ""


@dataclass
class StepDiagnostic:
    name: str
    state: StepState = StepState.PENDING
    detail: str = ""
    command: str = ""
    last_output: str = ""
    error: str = ""
    start_time: float | None = None
    end_time: float | None = None


@dataclass(frozen=True)
class PipInstallResult:
    code: int
    command: str
    recent_output: list[str]


@dataclass(frozen=True)
class ModelDownloadSpec:
    name: str
    repo_id: str
    target_subdir: str
    approx_size: str = ""
    # Used by packaging/lock_models.py only. Setup takes the exact file list from the resulting manifest.
    allow_patterns: tuple[str, ...] | None = None
    vulkan: bool = False


@dataclass(frozen=True)
class SpeechBackend:
    key: str
    label: str
    requirements_file: str = ""
    imports: Mapping[str, str] | None = None
    minimum_versions: Mapping[str, str] | None = None
    model_downloads: tuple[ModelDownloadSpec, ...] = ()
    config_overrides: Mapping[str, Any] | None = None
    note: str = ""


class JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("ControlFlags", ctypes.c_uint32),
        ("CpuRate", ctypes.c_uint32),
    ]


DEFAULT_MODEL_DOWNLOADS = (
    ModelDownloadSpec(
        name="faster-whisper",
        repo_id="distil-whisper/distil-large-v3.5-ct2",
        target_subdir="models/faster-whisper",
        approx_size="1.5 GB",
        allow_patterns=FASTER_WHISPER_ALLOW_PATTERNS,
    ),
)

OPENVINO_MODEL_DOWNLOADS = (
    ModelDownloadSpec(
        name="openvino-whisper",
        repo_id="OpenVINO/whisper-large-v3-turbo-int8-ov",
        target_subdir="models/openvino-whisper",
        approx_size="828 MB",
    ),
)

CPU_BACKEND = SpeechBackend(
    key="cpu-only",
    label="CPU faster-whisper",
    model_downloads=DEFAULT_MODEL_DOWNLOADS,
    config_overrides={"whisper_model_dir": "models/faster-whisper", "device": "cpu", "compute_type": "int8"},
    note="Uses the distil-large-v3.5 model on the CPU.",
)
INTEL_OPENVINO_BACKEND = SpeechBackend(
    key="intel-openvino",
    label="Intel OpenVINO WhisperPipeline",
    requirements_file="requirements-openvino.txt",
    imports={
        "openvino": "openvino",
        "openvino-genai": "openvino_genai",
        "openvino-tokenizers": "openvino_tokenizers",
    },
    minimum_versions={
        "openvino": "2026.1.0",
        "openvino-genai": "2026.1.0",
        "openvino-tokenizers": "2026.1.0",
    },
    model_downloads=OPENVINO_MODEL_DOWNLOADS,
    config_overrides={
        "whisper_model_dir": "models/openvino-whisper",
        "device": "openvino:GPU",
        "compute_type": "int8",
        # Measured on an i5-1345U Iris Xe: each chunk costs about 2.5 s on the GPU whatever its length (Whisper
        # pads to 30 s). 8 s gives text about 2 s sooner than 10 s with the same accuracy; 6 s and shorter add
        # repeated and cut-off words at chunk edges.
        "chunk_seconds": 8.0,
        "overlap_seconds": 1.0,
    },
    note=(
        "Uses OpenVINO GenAI WhisperPipeline on Intel GPU with "
        "the 828 MB OpenVINO Whisper large-v3-turbo INT8 model. "
        "Requires OpenVINO 2026.1 or newer. Setup replaces a stale default model "
        "in place using temporary models/.openvino-whisper.rollback."
    ),
)


def openai_backend(name: str, checkpoint: openai_models.Checkpoint, size: str, *, vulkan=False) -> SpeechBackend:
    target = f"models/{name}"
    key = name.replace("openai-", "vulkan-") if vulkan else name
    return SpeechBackend(
        key=key, label=model_picker.OPTIONS[key].name,
        imports={"ctranslate2": "ctranslate2", "tokenizers": "tokenizers", "numpy": "numpy"},
        model_downloads=(ModelDownloadSpec(name, checkpoint.model_id, target, size, vulkan=vulkan),),
        config_overrides={"whisper_model_dir": target, "device": "vulkan" if vulkan else "cpu",
                          "compute_type": "float16" if vulkan else "int8"},
        note=("Installs the verified NuGet Vulkan runtime and converts one OpenAI download for GPU and CPU."
              if vulkan else "Downloads the official OpenAI checkpoint and converts it on this PC."),
    )


TURBO_BACKEND = openai_backend("openai-turbo", openai_models.TURBO, "1.62 GB")
SMALL_BACKEND = openai_backend("openai-small-en", openai_models.SMALL, "484 MB")
VULKAN_TURBO = openai_backend("openai-turbo", openai_models.TURBO, "1.66 GB", vulkan=True)
VULKAN_SMALL = openai_backend("openai-small-en", openai_models.SMALL, "523 MB", vulkan=True)
MODEL_CHOICES = (VULKAN_TURBO, VULKAN_SMALL, TURBO_BACKEND, SMALL_BACKEND, CPU_BACKEND, INTEL_OPENVINO_BACKEND)


def setup_install_summary(package_root: Path | None = None) -> str:
    package_lines = "\n".join(f"- {package}" for package in setup_package_list(package_root))
    model_lines = "\n".join(f"- {model}" for model in setup_model_list())
    engine_note = ""
    if backend_active():
        backend = active_backend()
        engine_note = f"\nSpeech engine: {backend.label}\n{backend.note}\n"
    return (
        "Install Meeting Scribe?\n"
        "Local Windows App\n"
        f"Publisher: {APP_PUBLISHER}\n"
        f"Version: {APP_VERSION}\n\n"
        f"Allow about {model_picker.OPTIONS[active_backend().key].setup_space} during setup, including temporary files.\n\n"
        f"{engine_note}"
        "Models to install locally:\n"
        f"{model_lines}\n\n"
        "Python packages to install locally:\n"
        f"{package_lines}\n\n"
        "Install location:\n"
        f"- App files, config, models and transcripts are in {application_root()}\n"
        "- Python dependencies: app runtime folder"
    )


def setup_model_list() -> list[str]:
    return [f"{spec.repo_id} -> {spec.target_subdir.replace('/', os.sep)}" for spec in active_model_downloads()]


def setup_model_size_hint() -> str:
    sizes = [spec.approx_size for spec in active_model_downloads() if spec.approx_size]
    return "Estimated model download: " + (" + ".join(sizes) if sizes else "shown when download starts")


def requirement_input_paths(package_root: Path | None = None) -> list[Path]:
    """Human-edited requirement files for this install: the base list plus the active backend's list."""
    resources = resource_root(package_root or installer_source_root())
    paths = [resources / BASE_REQUIREMENTS_FILE]
    backend = active_backend()
    if backend.requirements_file:
        paths.append(resources / backend.requirements_file)
    return paths


def requirement_lock_path(requirements_path: Path) -> Path:
    """requirements.txt -> requirements.lock.txt, written by packaging/lock_requirements.py."""
    return requirements_path.with_name(requirements_path.stem + ".lock.txt")


def setup_package_list(package_root: Path | None = None) -> list[str]:
    packages: list[str] = []
    for requirements_path in requirement_input_paths(package_root):
        if not requirements_path.exists():
            continue
        for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith(("#", "-")):
                packages.append(line)
    return packages or ["Python package requirements"]


FORCE_CPU_ENV = "LOCAL_WHISPER_FORCE_CPU"
_gpu_names_cache: list[str] | None = None


def enumerate_display_adapters(user32: Any | None = None) -> list[str]:
    """Display adapter names from the Win32 API. No PowerShell or WMI, so it works on locked-down laptops."""
    if sys.platform != "win32" and user32 is None:
        return []

    class DISPLAY_DEVICEW(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("DeviceName", ctypes.c_wchar * 32),
            ("DeviceString", ctypes.c_wchar * 128),
            ("StateFlags", ctypes.c_uint32),
            ("DeviceID", ctypes.c_wchar * 128),
            ("DeviceKey", ctypes.c_wchar * 128),
        ]

    try:
        user32 = user32 or ctypes.WinDLL("user32")
        names: list[str] = []
        index = 0
        while index < 32:
            device = DISPLAY_DEVICEW()
            device.cb = ctypes.sizeof(device)
            if not user32.EnumDisplayDevicesW(None, index, ctypes.byref(device), 0):
                break
            name = str(device.DeviceString).strip()
            if name and name not in names:
                names.append(name)
            index += 1
        return names
    except Exception:
        return []


def detect_windows_gpu_names() -> list[str]:
    global _gpu_names_cache
    if _gpu_names_cache is not None:
        return list(_gpu_names_cache)
    names = enumerate_display_adapters()
    _gpu_names_cache = list(names)
    return names


def detect_gpu_vendors_from_names(names: Iterable[str]) -> list[GpuVendor]:
    vendors: list[GpuVendor] = []
    seen: set[GpuVendor] = set()
    for raw_name in names:
        name = raw_name.lower()
        vendor = GpuVendor.UNKNOWN
        if any(marker in name for marker in ("nvidia", "geforce", "quadro", "rtx", "gtx")):
            vendor = GpuVendor.NVIDIA
        elif any(marker in name for marker in ("intel", "iris", "arc graphics")):
            vendor = GpuVendor.INTEL
        elif any(marker in name for marker in ("amd", "radeon")):
            vendor = GpuVendor.AMD
        if vendor != GpuVendor.UNKNOWN and vendor not in seen:
            vendors.append(vendor)
            seen.add(vendor)
    return vendors


def detect_gpu_vendors() -> list[GpuVendor]:
    return detect_gpu_vendors_from_names(detect_windows_gpu_names())


_install_backend: SpeechBackend | None = None


def choose_default_backend(vendors: Iterable[GpuVendor] | None = None) -> SpeechBackend:
    """Select the engine family. The picker also considers verified local models."""
    if os.environ.get(FORCE_CPU_ENV, "").strip().lower() in {"1", "true", "yes", "on"}:
        return CPU_BACKEND
    vendors = list(detect_gpu_vendors() if vendors is None else vendors)
    if GpuVendor.INTEL in vendors:
        return INTEL_OPENVINO_BACKEND
    if GpuVendor.AMD in vendors:
        pc = model_picker.detect_hardware(detect_windows_gpu_names(), False)
        key, _ = model_picker.recommendation(pc)
        if pc.amd_gpu:
            return next(b for b in MODEL_CHOICES if b.key == key)
    return CPU_BACKEND


def configured_backend(root: Path) -> SpeechBackend | None:
    """A user-specified path is kept outside installer management."""
    folder = _configured_model_dir(root)
    if folder is None:
        return CPU_BACKEND
    repo = model_integrity.selected_model_repo(folder, root)
    matches = [b for b in MODEL_CHOICES if b.model_downloads[0].repo_id == repo]
    for backend in matches:
        if config_uses_backend(root, backend):
            return backend
    # Older CPU configs may have no explicit device.
    return next((b for b in matches if not b.model_downloads[0].vulkan), None)


def set_install_backend(backend: SpeechBackend | None) -> None:
    """Pin the backend that setup installs and checks for this run (None = work it out again)."""
    global _install_backend
    _install_backend = backend


def active_backend() -> SpeechBackend:
    return _install_backend if _install_backend is not None else CPU_BACKEND


def backend_active() -> bool:
    return active_backend() is not CPU_BACKEND


def _config_selects_repo(root: Path, repo_id: str) -> bool:
    folder = _configured_model_dir(root)
    try:
        return folder is not None and model_integrity.selected_model_repo(folder, root) == repo_id
    except (model_integrity.ModelIntegrityError, deployment_policy.PolicyError):
        return False  # The picker can still switch away from a conflicting folder.


def config_uses_backend(root: Path, backend: SpeechBackend) -> bool:
    if not backend.config_overrides:
        return False
    try:
        raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    device = str(raw.get("device", "")) if isinstance(raw, dict) else ""
    return (device.lower() == str(backend.config_overrides.get("device", "")).lower()
            and _config_selects_repo(root, backend.model_downloads[0].repo_id))


def config_uses_default_cpu_model(root: Path) -> bool:
    """True when config.json still points at the default CPU model folder on the CPU device."""
    try:
        raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(raw, dict) or str(raw.get("device", "cpu")).lower() != "cpu":
        return False
    return _config_selects_repo(root, DEFAULT_MODEL_DOWNLOADS[0].repo_id)


def runtime_required_imports() -> dict[str, str]:
    required = dict(REQUIRED_IMPORTS)
    if backend_active():
        required.update(dict(active_backend().imports or {}))
    return required


def runtime_required_minimum_versions() -> dict[str, str]:
    if not backend_active():
        return {}
    return dict(active_backend().minimum_versions or {})


def active_model_downloads() -> tuple[ModelDownloadSpec, ...]:
    return active_backend().model_downloads


def active_model_dirs() -> tuple[str, ...]:
    names = list(MODEL_DIRS)
    for spec in active_model_downloads():
        if spec.name not in names:
            names.append(spec.name)
    return tuple(names)


def pip_requirement_paths(root: Path, package_root: Path | None = None) -> list[Path]:
    """Hash-locked files pip installs from. Every package, including transitive ones, is pinned and hashed."""
    del root
    return [requirement_lock_path(path) for path in requirement_input_paths(package_root)]


def pip_install_command(root: Path, package_root: Path | None = None) -> list[str]:
    cmd = [
        sys.executable,
        "-I",
        str(Path(__file__).with_name("setup_pip.py")),
        "install",
        "--no-input",
        "--no-cache-dir",
        "--progress-bar",
        "on",
        "--upgrade",
        # Supply-chain guard: only the exact wheels recorded in the lock files, nothing built from source,
        # and no dependency resolution beyond the lock.
        "--require-hashes",
        "--only-binary=:all:",
        "--no-deps",
        "--target",
        str(local_package_dir(root)),
    ]
    for requirements_path in pip_requirement_paths(root, package_root):
        cmd.extend(["-r", str(requirements_path)])
    return cmd


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "0s"
    seconds = max(0, int(seconds))
    minutes, remaining = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {remaining}s"
    if minutes:
        return f"{minutes}m {remaining}s"
    return f"{remaining}s"


def format_clock_duration(seconds: float | None) -> str:
    seconds = max(0, int(seconds or 0))
    minutes, remaining = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{remaining:02d}"
    return f"{minutes}:{remaining:02d}"


def format_bytes(value: int | float | None) -> str:
    size = max(0.0, float(value or 0))
    units = ("B", "KB", "MB", "GB", "TB")
    index = 0
    while size >= 1024 and index < len(units) - 1:
        size /= 1024
        index += 1
    if index == 0:
        return f"{int(size)} B"
    if size >= 100 or size.is_integer():
        return f"{int(size)} {units[index]}"
    return f"{size:.1f} {units[index]}"


def format_model_download_status(
    filename: str,
    downloaded_bytes: int,
    total_bytes: int | None,
    elapsed_seconds: float,
) -> str:
    current = format_bytes(downloaded_bytes)
    elapsed = format_clock_duration(elapsed_seconds)
    if total_bytes and total_bytes > 0:
        return f"{filename} \u2022 {current} / {format_bytes(total_bytes)} \u2022 {elapsed} elapsed"
    return f"{filename} \u2022 {current} downloaded \u2022 {elapsed} elapsed"


def _model_files(folder: Path) -> Iterable[Path]:
    """Check staging and rollback entries before progress or recovery probes them."""
    deployment_policy.check_local_path(folder, "model folder")
    for path in folder.rglob("*"):
        if model_integrity.checked_model_file(path).is_file():
            yield path


def folder_size_bytes(folder: Path) -> int:
    total = 0
    for path in _model_files(folder):
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def largest_file_name(folder: Path, fallback: str) -> str:
    largest_name = fallback
    largest_size = -1
    for path in _model_files(folder):
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > largest_size:
            largest_size = size
            largest_name = path.name
    return largest_name


def _metadata_size(value: Any) -> int | None:
    if isinstance(value, Mapping):
        size = value.get("size")
    else:
        size = getattr(value, "size", None)
    return int(size) if isinstance(size, (int, float)) and size > 0 else None


def model_info_total_size(info: Any) -> int | None:
    total = 0
    found = False
    for sibling in getattr(info, "siblings", []) or []:
        size = getattr(sibling, "size", None)
        if not isinstance(size, (int, float)) or size <= 0:
            size = _metadata_size(getattr(sibling, "lfs", None))
        if isinstance(size, (int, float)) and size > 0:
            total += int(size)
            found = True
    return total if found else None


def fetch_model_repo_size(repo_id: str, root: Path | None = None) -> int | None:
    try:
        configure_download_tls(root)
        from huggingface_hub import HfApi

        # Public models only: never send a cached Hugging Face token from this laptop.
        info = HfApi().model_info(repo_id, files_metadata=True, token=False)
    except Exception:
        return None
    return model_info_total_size(info)


def estimate_model_download_sizes(
    specs: tuple[ModelDownloadSpec, ...] = DEFAULT_MODEL_DOWNLOADS,
    root: Path | None = None,
) -> dict[str, int | None]:
    return {spec.name: fetch_model_repo_size(spec.repo_id, root) for spec in specs}


def total_known_size(sizes: Mapping[str, int | None]) -> int | None:
    values = [size for size in sizes.values() if isinstance(size, int) and size > 0]
    return sum(values) if values and len(values) == len(sizes) else None


def weighted_overall_progress(states: Mapping[str, StepState], progress: Mapping[str, int]) -> int:
    total_weight = sum(STEP_WEIGHTS.values())
    weighted = 0.0
    for step in BOOTSTRAP_STEPS:
        weight = STEP_WEIGHTS[step]
        state = states.get(step, StepState.PENDING)
        if state in (StepState.DONE, StepState.WARNING):
            step_progress = 100
        elif state == StepState.RUNNING:
            step_progress = max(0, min(100, int(progress.get(step, 0))))
        elif int(progress.get(step, 0)) > 0:
            step_progress = max(0, min(100, int(progress.get(step, 0))))
        else:
            step_progress = 0
        weighted += weight * (step_progress / 100)
    return max(0, min(100, int(weighted / total_weight * 100)))


def install_log_path(root: Path | str | None = None) -> Path:
    app_root = Path(root).expanduser().resolve() if root else application_root()
    log_root = error_log_root(app_root)
    log_root.mkdir(parents=True, exist_ok=True)
    return log_root / INSTALL_LOG_FILE_NAME


def _append_log_details(lines: list[str], details: Mapping[str, Any] | Iterable[str] | str | None) -> None:
    if not details:
        return
    lines.append("details:")
    if isinstance(details, Mapping):
        for key, value in details.items():
            if isinstance(value, (list, tuple)):
                lines.append(f"  {key}:")
                for item in value:
                    lines.append(f"    {item}")
            else:
                lines.append(f"  {key}: {value}")
    elif isinstance(details, str):
        lines.append(details)
    else:
        for item in details:
            lines.append(f"  {item}")


def reset_install_log(root: Path | str | None = None, message: str = "Setup started") -> Path:
    app_root = Path(root).expanduser().resolve() if root else application_root()
    log_path = install_log_path(app_root)
    lines = [
        "=" * 72,
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"app_root: {app_root}",
        f"message: {message}",
        "",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path


def append_install_log(
    root: Path | str | None,
    context: str,
    message: str,
    details: Mapping[str, Any] | Iterable[str] | str | None = None,
) -> Path:
    app_root = Path(root).expanduser().resolve() if root else application_root()
    log_path = install_log_path(app_root)
    lines = [
        "-" * 72,
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"context: {context}",
        f"message: {message}",
    ]
    _append_log_details(lines, details)
    lines.append("")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    return log_path


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SIZE_UNIT_RE = re.compile(
    r"(?P<current>\d+(?:\.\d+)?)\s*(?P<current_unit>[KMGTPE]?i?B|[KMGTPE]?B|[KMGTPE])?"
    r"\s*/\s*"
    r"(?P<total>\d+(?:\.\d+)?)\s*(?P<total_unit>[KMGTPE]?i?B|[KMGTPE]?B|[KMGTPE])",
    re.IGNORECASE,
)
_UNIT_FACTORS = {
    "": 1.0,
    "B": 1.0,
    "K": 1024.0,
    "KB": 1024.0,
    "KIB": 1024.0,
    "M": 1024.0**2,
    "MB": 1024.0**2,
    "MIB": 1024.0**2,
    "G": 1024.0**3,
    "GB": 1024.0**3,
    "GIB": 1024.0**3,
    "T": 1024.0**4,
    "TB": 1024.0**4,
    "TIB": 1024.0**4,
    "P": 1024.0**5,
    "PB": 1024.0**5,
    "PIB": 1024.0**5,
    "E": 1024.0**6,
    "EB": 1024.0**6,
    "EIB": 1024.0**6,
}


def _clean_cli_progress_line(line: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", line).strip()


def _unit_factor(unit: str | None, fallback: str | None = None) -> float:
    normalized = (unit or fallback or "").upper()
    return _UNIT_FACTORS.get(normalized, 1.0)


def _format_cli_size_text(value: str, unit: str | None, fallback: str | None = None) -> str:
    number = value.rstrip("0").rstrip(".") if "." in value else value
    normalized = (unit or fallback or "B").upper()
    if normalized in {"K", "KB", "KIB"}:
        normalized = "KB"
    elif normalized in {"M", "MB", "MIB"}:
        normalized = "MB"
    elif normalized in {"G", "GB", "GIB"}:
        normalized = "GB"
    elif normalized in {"T", "TB", "TIB"}:
        normalized = "TB"
    elif normalized in {"P", "PB", "PIB"}:
        normalized = "PB"
    elif normalized in {"E", "EB", "EIB"}:
        normalized = "EB"
    return f"{number} {normalized}"


def parse_cli_download_percent(line: str) -> int | None:
    clean = _clean_cli_progress_line(line)
    percent = re.search(r"(?<![\d.])(\d{1,3})\s*%", clean)
    if percent:
        return max(0, min(100, int(percent.group(1))))

    status = parse_cli_download_status(clean)
    if status is not None:
        return status.progress_percent

    size = _SIZE_UNIT_RE.search(clean)
    if not size:
        return None
    total_unit = size.group("total_unit")
    current_unit = size.group("current_unit") or total_unit
    current = float(size.group("current")) * _unit_factor(current_unit, total_unit)
    total = float(size.group("total")) * _unit_factor(total_unit)
    if total <= 0:
        return None
    return max(0, min(100, int((current / total) * 100)))


def parse_cli_download_status(line: str) -> CliDownloadStatus | None:
    clean = _clean_cli_progress_line(line)
    size = _SIZE_UNIT_RE.search(clean)
    if not size:
        return None

    total_unit = size.group("total_unit")
    current_unit = size.group("current_unit") or total_unit
    current = float(size.group("current")) * _unit_factor(current_unit, total_unit)
    total = float(size.group("total")) * _unit_factor(total_unit)
    if total <= 0:
        return None

    progress = max(0, min(100, int((current / total) * 100)))
    speed_text = ""
    speed = re.search(
        r"(?P<speed>\d+(?:\.\d+)?)\s*(?P<unit>[KMGTPE]?i?B|[KMGTPE]?B|[KMGTPE])\s*/\s*s",
        clean,
        re.IGNORECASE,
    )
    if speed:
        speed_text = f"{speed.group('speed')} {speed.group('unit').upper()}/s"

    eta_text = ""
    eta = re.search(r"\beta\s+(?P<eta>\d+:\d{2}(?::\d{2})?)", clean, re.IGNORECASE)
    if eta is None:
        eta = re.search(r"<(?P<eta>\d+:\d{2}(?::\d{2})?)", clean)
    if eta:
        eta_text = eta.group("eta")

    return CliDownloadStatus(
        progress_percent=progress,
        current_bytes=int(current),
        total_bytes=int(total),
        current_text=_format_cli_size_text(size.group("current"), current_unit, total_unit),
        total_text=_format_cli_size_text(size.group("total"), total_unit),
        speed_text=speed_text,
        eta_text=eta_text,
    )


def format_cli_download_detail(filename: str, status: CliDownloadStatus) -> str:
    parts = [f"{status.current_text} / {status.total_text}"]
    if status.speed_text:
        parts.append(status.speed_text)
    if status.eta_text:
        parts.append(f"ETA {status.eta_text}")
    prefix = filename or "Package download"
    return f"{prefix} - {' - '.join(parts)}"


def is_live_download_progress(event: PipProgressEvent) -> bool:
    return event.phase == "Downloading package" and parse_cli_download_status(event.raw_line) is not None


def cli_download_progress_event(line: str, phase: str, detail_prefix: str = "") -> PipProgressEvent | None:
    clean = _clean_cli_progress_line(line)
    if not clean:
        return None
    progress = parse_cli_download_percent(clean)
    if progress is None:
        return None
    detail = clean
    if detail_prefix and detail_prefix not in detail:
        detail = f"{detail_prefix}: {detail}"
    return PipProgressEvent(phase, detail, progress, line)


def iter_cli_progress_output(stream) -> Iterable[str]:
    if not hasattr(stream, "read"):
        for line in stream:
            yield line.rstrip("\r\n")
        return

    buffer: list[str] = []
    while True:
        char = stream.read(1)
        if char == "":
            break
        if char in ("\r", "\n"):
            if buffer:
                yield "".join(buffer).rstrip()
                buffer = []
        else:
            buffer.append(char)
    if buffer:
        yield "".join(buffer).rstrip()


def build_step_tooltip(diagnostic: StepDiagnostic, now: float | None = None) -> str:
    current = time.time() if now is None else now
    elapsed_end = diagnostic.end_time if diagnostic.end_time is not None else current
    started = diagnostic.start_time if diagnostic.start_time is not None else elapsed_end
    lines = [
        diagnostic.name,
        f"Status: {diagnostic.state.value}",
        f"Elapsed: {format_duration(elapsed_end - started)}",
    ]
    if diagnostic.detail:
        lines.append(f"Detail: {diagnostic.detail}")
    if diagnostic.command:
        lines.append(f"Command: {diagnostic.command}")
    if diagnostic.last_output:
        lines.append(f"Last output: {diagnostic.last_output}")
    if diagnostic.error:
        lines.append(f"Error: {diagnostic.error}")
    return "\n".join(lines)


class PipInstallProgressTracker:
    def __init__(self, start_time: float | None = None) -> None:
        self.start_time = time.time() if start_time is None else start_time
        self.event_count = 0
        self.progress = 0
        self.installing_started = False
        self.installing_message = ""

    def record(self, event: PipProgressEvent, now: float | None = None) -> tuple[int, str]:
        self.event_count += 1
        current = time.time() if now is None else now
        if event.phase == "Install complete" or (event.progress_percent == 100 and event.phase != "Downloading package"):
            self.progress = 100
        elif event.phase == "Installing packages" and event.progress_percent == 0:
            self.installing_started = True
            self.installing_message = event.raw_line.strip() or f"Installing collected packages: {event.detail}"
            self.progress = max(self.progress, 80)
        elif event.phase == "Downloading package" and event.progress_percent is not None:
            download_progress = max(8, min(78, int(event.progress_percent * 0.78)))
            self.progress = max(self.progress, download_progress)
        elif event.progress_percent is not None:
            self.progress = max(self.progress, event.progress_percent)
        else:
            cap = 92 if self.installing_started else 95
            self.progress = min(cap, max(self.progress + 3, 8 + self.event_count * 4))

        elapsed = current - self.start_time
        if event.phase == "Downloading package" and event.progress_percent is not None and event.detail:
            eta = event.detail
        elif self.progress >= 100:
            eta = "ETA complete"
        elif self.installing_started:
            eta = self.installing_message or "Installing collected packages..."
        elif self.event_count < 3 or self.progress < 10:
            eta = "ETA estimating..."
        else:
            remaining = elapsed * ((100 - self.progress) / self.progress)
            eta = f"ETA ~{format_duration(remaining)}"
        return self.progress, f"Elapsed {format_duration(elapsed)} | {eta}"


class PipProgressParser:
    def __init__(self) -> None:
        self.install_total = 0
        self.current_download = ""

    def parse(self, line: str) -> PipProgressEvent:
        stripped = line.strip()
        if not stripped:
            return PipProgressEvent("Running pip", "", None, line)

        download_status = parse_cli_download_status(stripped)
        if download_status is not None and self.current_download:
            return PipProgressEvent(
                "Downloading package",
                format_cli_download_detail(self.current_download, download_status),
                download_status.progress_percent,
                line,
            )

        download_progress = cli_download_progress_event(stripped, "Downloading package")
        if download_progress is not None:
            return download_progress

        already = re.match(r"Requirement already satisfied:\s+(.+?)(?:\s+in\s+.+)?$", stripped)
        if already:
            return PipProgressEvent("Already installed", already.group(1), 100, line)

        collecting = re.match(r"Collecting\s+(.+)$", stripped)
        if collecting:
            return PipProgressEvent("Resolving package", collecting.group(1), None, line)

        downloading = re.match(r"Downloading\s+(.+)$", stripped)
        if downloading:
            detail = downloading.group(1)
            self.current_download = re.sub(r"\s+\([^)]*\)\s*$", "", detail).strip()
            return PipProgressEvent("Downloading package", detail, 0, line)

        installing = re.match(r"Installing collected packages:\s+(.+)$", stripped)
        if installing:
            packages = [item.strip() for item in installing.group(1).split(",") if item.strip()]
            self.install_total = len(packages)
            return PipProgressEvent("Installing packages", ", ".join(packages[:5]), 0, line)

        installed = re.match(r"Successfully installed\s+(.+)$", stripped)
        if installed:
            packages = [item.strip() for item in installed.group(1).split() if item.strip()]
            detail = f"{len(packages)} packages installed" if packages else "Packages installed"
            return PipProgressEvent("Install complete", detail, 100, line)

        if re.search(r"\d+(\.\d+)?/\d+(\.\d+)?\s+[kMG]?B", stripped):
            return PipProgressEvent("Downloading package", stripped, None, line)

        return PipProgressEvent("Running pip", stripped, None, line)


class ToolTip:
    def __init__(self, widget, text_callback: Callable[[], str]) -> None:
        self.widget = widget
        self.text_callback = text_callback
        self.tip = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)
        widget.bind("<Motion>", self.move)

    def show(self, event=None) -> None:
        del event
        if self.tip is not None:
            return
        text = self.text_callback()
        if not text:
            return
        import tkinter as tk

        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        label = tk.Label(
            self.tip,
            text=text,
            justify="left",
            background="#ffffe0",
            relief="solid",
            borderwidth=1,
            font=("Segoe UI", 9),
            padx=6,
            pady=4,
        )
        label.pack()
        self.move()

    def move(self, event=None) -> None:
        del event
        if self.tip is None:
            return
        x = self.widget.winfo_pointerx() + 14
        y = self.widget.winfo_pointery() + 12
        self.tip.wm_geometry(f"+{x}+{y}")

    def hide(self, event=None) -> None:
        del event
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


def runtime_root() -> Path:
    return application_root()


def installer_source_root() -> Path:
    return source_root()


def _path_contains(parent: Path, child: Path) -> bool:
    try:
        resolved_parent = parent.expanduser().resolve()
        resolved_child = child.expanduser().resolve()
    except OSError:
        return False
    return resolved_child == resolved_parent or resolved_parent in resolved_child.parents


def is_onedrive_path(path: Path) -> bool:
    for env_name in ("OneDrive", "OneDriveCommercial", "OneDriveConsumer"):
        env_value = os.environ.get(env_name)
        if env_value and _path_contains(Path(env_value), path):
            return True
    return any("onedrive" in part.lower() for part in path.expanduser().parts)


def local_runtime_dir(root: Path) -> Path:
    configured = os.environ.get(RUNTIME_ENV)
    if not is_onedrive_path(root):
        return Path(configured).expanduser().resolve() if configured else root / RUNTIME_DIR

    # Previous releases could move the entire synced .runtime into either
    # the default or an overridden location, including its Python marker.
    # Use a sibling so no files from that tree become importable.
    local = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    folder = os.environ.get(RUNTIME_APP_FOLDER_ENV, RUNTIME_APP_FOLDER_NAME)
    error = "Choose a private runtime folder outside OneDrive and the previous runtime."
    if not configured and (not folder or Path(folder).name != folder):
        raise ValueError(error)
    previous = Path(configured).expanduser() if configured else local / folder
    if (not previous.is_absolute() or previous.drive.startswith("\\\\")
            or not previous.name or ".." in previous.parts or is_onedrive_path(previous)):
        raise ValueError(error)
    sibling = previous.with_name(previous.name + "V2")
    for path in (sibling, sibling / PACKAGE_DIR, sibling / PACKAGE_PYTHON_FILE):
        if path.is_symlink() or path.is_junction():
            raise ValueError(error)
    runtime = sibling.resolve()
    if (runtime.is_relative_to(root.resolve()) or is_onedrive_path(runtime)
            or runtime.is_relative_to(previous.resolve())
            or runtime.is_relative_to((local / RUNTIME_APP_FOLDER_NAME).resolve())):
        raise ValueError(error)
    return runtime


def local_package_dir(root: Path) -> Path:
    return local_runtime_dir(root) / PACKAGE_DIR


def current_package_python() -> str:
    return f"{sys.implementation.cache_tag}-{'64' if sys.maxsize > 2**32 else '32'}bit"


def package_python_matches(root: Path) -> bool:
    marker = local_runtime_dir(root) / PACKAGE_PYTHON_FILE
    try:
        return marker.read_text(encoding="utf-8").strip() == current_package_python()
    except OSError:
        return False


def write_package_python_marker(root: Path) -> None:
    marker = local_runtime_dir(root) / PACKAGE_PYTHON_FILE
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(current_package_python() + "\n", encoding="utf-8")


def discard_packages_from_other_python(root: Path) -> bool:
    """Remove site-packages built by another Python (e.g. 3.12 before the move to 3.13) so pip starts clean."""
    package_dir = local_package_dir(root)
    if package_python_matches(root) or not package_dir.exists():
        return False
    shutil.rmtree(package_dir, ignore_errors=True)
    return True


def app_source_dir(root: Path | None = None) -> Path:
    base = (root or installer_source_root()).resolve()
    candidate = base / "app"
    return candidate if candidate.is_dir() else base


def resource_root(root: Path | None = None) -> Path:
    base = (root or installer_source_root()).resolve()
    candidate = base / "resources"
    return candidate if candidate.is_dir() else base


def missing_imports(required: Mapping[str, str] = REQUIRED_IMPORTS) -> list[str]:
    missing: list[str] = []
    for label, module_name in required.items():
        try:
            if importlib.util.find_spec(module_name) is None:
                missing.append(label)
        except ModuleNotFoundError:
            missing.append(label)
    return missing


def missing_runtime_imports(root: Path, required: Mapping[str, str] = REQUIRED_IMPORTS) -> list[str]:
    if getattr(sys, "frozen", False):
        return missing_imports(required)

    package_path = local_package_dir(root)
    if not package_path.exists() or not package_python_matches(root):
        return list(required.keys())

    minimum_versions = runtime_required_minimum_versions()
    # The reviewed conversion hashes depend on the exact serializer and numeric runtime.
    exact_versions = {}
    if active_backend() in (SMALL_BACKEND, TURBO_BACKEND):
        lock = resource_root() / "requirements.lock.txt"
        for package, version in re.findall(r"^([\w-]+)==(\S+)", lock.read_text(encoding="utf-8"), re.M):
            if package in active_backend().imports:
                exact_versions[package] = version
    probe = f"""
import importlib.metadata as metadata
import importlib.util
import json
import sys
from packaging.version import InvalidVersion, Version

required = {json.dumps(dict(required))}
minimum_versions = {json.dumps(minimum_versions)}
exact_versions = {json.dumps(exact_versions)}
missing = [label for label, module in required.items() if importlib.util.find_spec(module) is None]
for label, expected in exact_versions.items():
    if label in required and label not in missing:
        try:
            if metadata.version(label) != expected:
                missing.append(label)
        except metadata.PackageNotFoundError:
            missing.append(label)
for label, minimum in minimum_versions.items():
    if label not in required or label in missing:
        continue
    try:
        installed = metadata.version(label)
        if Version(installed) < Version(minimum):
            missing.append(label)
    except (metadata.PackageNotFoundError, InvalidVersion):
        missing.append(label)
print(json.dumps(missing))
sys.exit(1 if missing else 0)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, sys.argv[1])\n" + probe, str(package_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    # The probe exits 0 (all present) or 1 (some missing). Anything else, or no JSON, means the
    # probe itself crashed, so nothing can be trusted as installed.
    output = result.stdout.strip()
    if result.returncode not in (0, 1) or not output:
        return list(required.keys())
    try:
        parsed = json.loads(output.splitlines()[-1])
    except json.JSONDecodeError:
        return list(required.keys())
    if not isinstance(parsed, list):
        return list(required.keys())
    return [item for item in parsed if isinstance(item, str)]


def apply_backend_config(config_path: Path, backend: SpeechBackend | None = None) -> None:
    backend = backend or active_backend()
    if not backend.config_overrides:
        return
    raw = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    if not isinstance(raw, dict):
        raise ValueError("Cannot update model settings. The configuration must be a JSON object.")
    if backend is not INTEL_OPENVINO_BACKEND and str(raw.get("device", "")).startswith("openvino"):
        if (raw.get("chunk_seconds"), raw.get("overlap_seconds")) in ((8, 1), (5, 0.5), (10, 1)):
            raw.update(chunk_seconds=15.0, overlap_seconds=1.5)
    raw.update(backend.config_overrides)
    if backend in (SMALL_BACKEND, VULKAN_SMALL, CPU_BACKEND):
        raw["language"] = "en"
    fd, tmp = tempfile.mkstemp(dir=config_path.parent, prefix=".config-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(raw, handle, indent=2)
            handle.write("\n")
        os.replace(tmp, config_path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def migrate_backend_config(config_path: Path, backend: SpeechBackend | None = None) -> bool:
    backend = backend or active_backend()
    if backend.key != "intel-openvino" or not backend.config_overrides:
        return False
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(raw, dict):
        return False
    if raw.get("whisper_model_dir") != "models/openvino-whisper":
        return False

    changed = False
    if raw.get("compute_type") == "fp16":
        raw["compute_type"] = backend.config_overrides["compute_type"]
        changed = True
    try:
        # Earlier generated Intel defaults; anything else was set by the user and is kept.
        uses_old_chunks = (float(raw.get("chunk_seconds")), float(raw.get("overlap_seconds"))) in {
            (5.0, 0.5),
            (10.0, 1.0),
        }
    except (TypeError, ValueError):
        uses_old_chunks = False
    if uses_old_chunks:
        raw["chunk_seconds"] = backend.config_overrides["chunk_seconds"]
        raw["overlap_seconds"] = backend.config_overrides["overlap_seconds"]
        changed = True
    if changed:
        config_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    return changed


def remove_unwanted_packages(package_dir: Path) -> list[str]:
    """Delete packages the app must never ship (see EXCLUDED_PACKAGES in packaging/lock_requirements.py).

    Installs made before openvino-telemetry was left out of the lock still have it; OpenVINO works without it.
    """
    removed: list[str] = []
    if not package_dir.is_dir():
        return removed
    for pattern in UNWANTED_PACKAGE_PATTERNS:
        for path in package_dir.glob(pattern):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
            removed.append(path.name)
    return removed


def ensure_portable_layout(root: Path, template_root: Path | None = None) -> Path:
    local_runtime_dir(root).mkdir(parents=True, exist_ok=True)
    remove_unwanted_packages(local_package_dir(root))
    models = root / "models"
    for name in active_model_dirs():
        model_dir = models / name
        if not _distinct_model_location(root, name):
            continue
        model_dir.mkdir(parents=True, exist_ok=True)
        guide = model_integrity.checked_model_file(model_dir / "README_MODEL_FILES.txt")
        if not guide.exists():
            guide.write_text(MODEL_GUIDES[name], encoding="utf-8")
    (root / "transcripts").mkdir(parents=True, exist_ok=True)

    config_path = root / "config.json"
    created_config = False
    if not config_path.exists():
        template_path = resource_root(template_root or root) / "config.template.json"
        if template_path.exists():
            config_path.write_text(template_path.read_text(encoding="utf-8"), encoding="utf-8")
        else:
            config_path.write_text(
                json.dumps(
                    {
                        "whisper_model_dir": "models/faster-whisper",
                        "output_file": "transcripts/meeting_transcript.txt",
                        "sample_rate": 16000,
                        "chunk_seconds": 15.0,
                        "overlap_seconds": 1.5,
                        "compute_type": "int8",
                        "device": "cpu",
                        "cpu_threads": 0,
                        "num_workers": 1,
                        "language": "en",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        created_config = True
    if backend_active():
        backend = active_backend()
        if created_config:
            # Use the selected engine when preparing a new layout.
            apply_backend_config(config_path, backend)
        elif config_uses_backend(root, backend):
            migrate_backend_config(config_path, backend)
    return config_path


def _distinct_model_location(root: Path, name: str) -> bool:
    try:
        return model_integrity.managed_model_repo(root / "models" / name, root) == model_integrity.SETUP_MODEL_REPOS[name]
    except model_integrity.ModelIntegrityError:
        return False  # Skip conflicting candidates when inspecting other models.


def _model_folder_ready(root: Path, name: str) -> bool:
    return _distinct_model_location(root, name) and _model_folder_ready_at(root / "models" / name, name)


def _openvino_model_matches_expected(folder: Path) -> bool:
    if openvino_missing_files(folder):
        return False
    try:
        digest = model_manifest_entry(OPENVINO_MODEL_DOWNLOADS[0].repo_id)["files"].get("config.json")
    except (OSError, ValueError, RuntimeError):
        return False
    if not isinstance(digest, str):
        return False
    raw = model_integrity.read_model_metadata(folder / "config.json", expected_sha256=digest)
    if raw is None:
        return False
    return all(raw.get(key) == expected for key, expected in OPENVINO_MODEL_CONFIG_SIGNATURE.items())


def _model_folder_ready_at(folder: Path, name: str) -> bool:
    deployment_policy.check_local_path(folder, "model folder")
    if name in ("faster-whisper", "openai-turbo", "openai-small-en"):
        return folder.is_dir() and not faster_whisper_missing_files(folder)
    if name == "openvino-whisper":
        return _openvino_model_matches_expected(folder)
    return False


def read_model_source(folder: Path) -> str | None:
    return read_model_source_details(folder)[0]


def load_model_manifest(package_root: Path | None = None) -> dict[str, Any]:
    """Approved model revisions and file digests, written by packaging/lock_models.py."""
    return model_integrity.load_model_manifest(resource_root(package_root))


def model_manifest_entry(repo_id: str) -> dict[str, Any]:
    return model_integrity.manifest_entry(load_model_manifest(), repo_id)


def verify_model_digests(folder: Path, repo_id: str) -> list[str]:
    """Problems found comparing the model files in folder with the approved digests; empty when every file matches."""
    return model_integrity.verify_files(folder, model_manifest_entry(repo_id))


def _backend_input_problems(folder: Path | None, spec: ModelDownloadSpec, entry: dict[str, Any]) -> list[str]:
    backend = "openvino" if spec.name == "openvino-whisper" else "ctranslate2"
    try:
        model_integrity.check_backend_inputs(folder, spec.repo_id, entry, "vulkan" if spec.vulkan else backend)
    except model_integrity.ModelIntegrityError as exc:
        return [str(exc)]
    return []


def verify_install_files(folder: Path, spec: ModelDownloadSpec, *, staging: bool = False) -> list[str]:
    entry = model_manifest_entry(spec.repo_id)
    problems = _backend_input_problems(None if staging else folder, spec, entry)
    if not problems:
        problems = verify_model_digests(folder, spec.repo_id)
    if spec.vulkan and not problems:
        return vulkan_assets.verify_vulkan(folder, entry)
    return problems


def _configured_model_dir(root: Path) -> Path | None:
    try:
        raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = raw.get("whisper_model_dir") if isinstance(raw, dict) else None
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else root / path


def model_needs_upgrade(root: Path, spec: ModelDownloadSpec) -> bool:
    """True when a complete default model folder is not the approved model revision and must be downloaded again.

    That is a folder with a missing, unreadable or foreign MODEL_SOURCE.json (including an older default model
    such as small.en), or the right model whose files do not match the approved digests. The app refuses to load
    such a folder (TM-004), so it is repaired, never kept. Only the default folder is ever replaced; a custom model
    path in config.json is left alone.
    """
    target = root / spec.target_subdir
    configured = _configured_model_dir(root)
    try:
        if configured is not None and model_integrity.selected_model_repo(configured, root) != spec.repo_id:
            return False
        expected = model_integrity.managed_model_repo(target, root)
    except (model_integrity.ModelIntegrityError, deployment_policy.PolicyError):
        return True
    if not _model_folder_ready_at(target, spec.name):
        return False
    repo_id, revision = read_model_source_details(target)
    # Same location-based rule the engine applies before loading: the folder decides the model, not the marker.
    if repo_id is None or repo_id != expected:
        # Older default CPU model, or a marker removed or changed after setup: setup cannot vouch for these files.
        return True
    entry = model_manifest_entry(spec.repo_id)
    # An extra loader input can make an otherwise unchanged model unusable.
    if _backend_input_problems(target, spec, entry):
        return True
    approved = entry["revision"]
    if revision == approved:
        return False
    # Marker written before revisions were pinned: check the files once and record the revision if they match.
    if verify_model_digests(target, spec.repo_id):
        return True
    write_model_source(target, spec.repo_id, approved)
    return False


def model_upgrades_available(root: Path) -> list[ModelDownloadSpec]:
    return [spec for spec in active_model_downloads() if model_needs_upgrade(root, spec)]


def can_keep_current_model(root: Path) -> bool:
    """True when the app would load the current default model, so setup may offer to keep it."""
    return not model_upgrades_available(root)


def model_folder_status(root: Path, include_optional: bool = False) -> dict[str, BootstrapStatus]:
    status: dict[str, BootstrapStatus] = {}
    model_names = active_model_dirs() if include_optional else tuple(spec.name for spec in active_model_downloads())
    for name in model_names:
        ready = _model_folder_ready(root, name)
        status[name] = BootstrapStatus.READY if ready else BootstrapStatus.MISSING
    return status


def missing_model_setup_message(missing_models: list[str]) -> str:
    joined = "\n".join(missing_models)
    return (
        "Setup stopped because required local AI model files are missing after download.\n\n"
        "Missing model folders:\n"
        f"{joined}\n\n"
        "Recording cannot start until these model folders contain the expected files."
    )


def setup_error_card_message(message: str) -> str:
    if "Vulkan runtime from NuGet unavailable" in message:
        return "Could not install the NuGet Vulkan runtime. Choose the OpenAI CPU option or retry."
    if "403" in message and "model download" in message.lower():
        return "The model host denied access (HTTP 403). Choose another model or contact IT."
    if "CERTIFICATE_VERIFY_FAILED" in message.upper():
        return (
            "Your corporate network is intercepting HTTPS, so the model download certificate cannot be verified.\n\n"
            "Save your IT-approved proxy certificate as company-ca.pem in the installation folder, "
            "then click Retry this step."
        )
    for line in message.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return "Setup failed. See details below."


def find_local_ca_bundle(root: Path | None = None) -> Path | None:
    configured = os.environ.get(CA_BUNDLE_ENV)
    if configured:
        candidate = Path(configured).expanduser()
        return candidate.resolve() if candidate.is_file() else None

    roots: list[Path] = []
    if root is not None:
        roots.extend([error_log_root(root), root, root.parent])
    else:
        roots.append(error_log_root())

    seen: set[Path] = set()
    for base in roots:
        resolved_base = base.expanduser().resolve()
        if resolved_base in seen:
            continue
        seen.add(resolved_base)
        for filename in CA_BUNDLE_FILENAMES:
            candidate = resolved_base / filename
            if candidate.is_file():
                return candidate.resolve()
    return None


def read_certifi_bundle_pem() -> str:
    try:
        import certifi

        return Path(certifi.where()).read_text(encoding="utf-8")
    except Exception:
        return ""


def build_windows_ca_bundle_pem(
    base_pem: str,
    enum_certificates: Callable[[str], Iterable[tuple[bytes, str, Any]]] | None = None,
    der_to_pem: Callable[[bytes], str] | None = None,
) -> str:
    enum_certificates = enum_certificates or getattr(ssl, "enum_certificates", None)
    der_to_pem = der_to_pem or ssl.DER_cert_to_PEM_cert
    if enum_certificates is None:
        return base_pem

    parts: list[str] = [base_pem.rstrip(), ""]
    seen: set[str] = set()
    for store_name in ("ROOT", "CA"):
        try:
            certificates = enum_certificates(store_name)
        except Exception:
            continue
        for cert_bytes, encoding, _trust in certificates:
            if encoding != "x509_asn":
                continue
            try:
                pem = der_to_pem(cert_bytes).strip()
            except Exception:
                continue
            if pem and pem not in seen:
                seen.add(pem)
                parts.append(pem)
    return "\n".join(part for part in parts if part) + "\n"


def ensure_windows_ca_bundle(root: Path | None = None) -> Path | None:
    if root is None:
        return None
    base_pem = read_certifi_bundle_pem()
    combined_pem = build_windows_ca_bundle_pem(base_pem)
    if not combined_pem.strip():
        return None
    bundle = local_runtime_dir(root) / WINDOWS_CA_BUNDLE_NAME
    bundle.parent.mkdir(parents=True, exist_ok=True)
    current = bundle.read_text(encoding="utf-8") if bundle.exists() else None
    if current != combined_pem:
        bundle.write_text(combined_pem, encoding="utf-8")
    return bundle


def configure_download_tls(root: Path | None = None) -> None:
    try:
        import truststore

        truststore.inject_into_ssl()
    except Exception:
        pass

    bundle = find_local_ca_bundle(root)
    if bundle is None:
        bundle = ensure_windows_ca_bundle(root)
    if bundle is None:
        return
    for name in TLS_CERT_ENV_VARS:
        os.environ.setdefault(name, str(bundle))


@contextmanager
def online_huggingface_download_env(root: Path | None = None):
    previous = {name: os.environ.get(name) for name in HF_OFFLINE_ENV_VARS + HF_PROGRESS_ENV_VARS + TLS_CERT_ENV_VARS}
    try:
        for name in HF_OFFLINE_ENV_VARS:
            os.environ.pop(name, None)
        for name in HF_PROGRESS_ENV_VARS:
            os.environ[name] = "1"
        configure_download_tls(root)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class CliDownloadProgressStream:
    def __init__(
        self,
        on_event: Callable[[PipProgressEvent], None],
        phase: str,
        detail_prefix: str = "",
        wrapped=None,
        progress_mapper: Callable[[PipProgressEvent], PipProgressEvent] | None = None,
    ) -> None:
        self.on_event = on_event
        self.phase = phase
        self.detail_prefix = detail_prefix
        self.wrapped = wrapped
        self.progress_mapper = progress_mapper
        self.buffer: list[str] = []
        self.encoding = getattr(wrapped, "encoding", "utf-8")
        self.errors = getattr(wrapped, "errors", "replace")

    def write(self, value: str) -> int:
        if self.wrapped is not None:
            self.wrapped.write(value)
        for char in value:
            if char in ("\r", "\n"):
                self.emit_buffer()
            else:
                self.buffer.append(char)
        return len(value)

    def flush(self) -> None:
        self.emit_buffer()
        if self.wrapped is not None:
            self.wrapped.flush()

    def isatty(self) -> bool:
        return True

    def writable(self) -> bool:
        return True

    def emit_buffer(self) -> None:
        if not self.buffer:
            return
        line = "".join(self.buffer).rstrip()
        self.buffer = []
        event = cli_download_progress_event(line, self.phase, self.detail_prefix)
        if event is None:
            return
        if self.progress_mapper is not None:
            event = self.progress_mapper(event)
        self.on_event(event)


@contextmanager
def redirect_cli_download_progress(
    on_event: Callable[[PipProgressEvent], None],
    phase: str,
    detail_prefix: str = "",
    progress_mapper: Callable[[PipProgressEvent], PipProgressEvent] | None = None,
):
    previous_stdout = sys.stdout
    previous_stderr = sys.stderr
    stream = CliDownloadProgressStream(on_event, phase, detail_prefix, previous_stderr, progress_mapper)
    try:
        sys.stdout = CliDownloadProgressStream(on_event, phase, detail_prefix, previous_stdout, progress_mapper)
        sys.stderr = stream
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = previous_stdout
        sys.stderr = previous_stderr


def _model_folder_preview(folder: Path, limit: int = 12) -> str:
    deployment_policy.check_local_path(folder, "model folder")
    if not folder.exists():
        return "<folder does not exist>"
    entries = []
    for item in sorted(folder.iterdir(), key=lambda path: path.name.lower()):
        suffix = "/" if model_integrity.checked_model_file(item).is_dir() else ""
        entries.append(f"{item.name}{suffix}")
        if len(entries) >= limit:
            break
    return ", ".join(entries) if entries else "<empty>"


def model_download_staging_dir(root: Path, spec: ModelDownloadSpec) -> Path:
    runtime_root = local_runtime_dir(root).resolve()
    staging = runtime_root / "model-downloads" / spec.name
    deployment_policy.check_local_path(staging, "model staging folder")
    staging = staging.resolve()
    if not staging.is_relative_to(runtime_root):
        raise RuntimeError(f"Unsafe model download staging path: {staging}")
    return staging


def prepare_model_download_staging_dir(root: Path, spec: ModelDownloadSpec) -> Path:
    staging = model_download_staging_dir(root, spec)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    return staging


def model_rollback_path(target: Path) -> Path:
    rollback = target.parent / f".{target.name}.rollback"
    deployment_policy.check_local_path(rollback, "model rollback folder")
    return rollback


MODEL_ROLLBACK_REMOVE_ATTEMPTS = 5
MODEL_ROLLBACK_REMOVE_RETRY_SECONDS = 0.5


def _clear_readonly_and_retry(function: Callable[..., Any], path: str, _error: BaseException) -> None:
    os.chmod(path, stat.S_IWRITE)
    function(path)


def remove_model_rollback(rollback: Path) -> bool:
    """Delete a rollback folder; True once it is gone.

    OneDrive, Defender or File Explorer can briefly hold a handle on the folder after its files are deleted,
    which makes Windows refuse the final rmdir with WinError 5. Retry a few times, then give up quietly:
    the caller decides whether a leftover folder matters.
    """
    for attempt in range(MODEL_ROLLBACK_REMOVE_ATTEMPTS):
        if not rollback.exists():
            return True
        try:
            shutil.rmtree(rollback, onexc=_clear_readonly_and_retry)
        except OSError:
            if attempt + 1 < MODEL_ROLLBACK_REMOVE_ATTEMPTS:
                time.sleep(MODEL_ROLLBACK_REMOVE_RETRY_SECONDS)
    return not rollback.exists()


def _folder_has_files(folder: Path) -> bool:
    return any(_model_files(folder))


def clear_stale_model_rollback(spec: ModelDownloadSpec, target: Path) -> None:
    """Remove a rollback folder left by an earlier run when it holds nothing that still needs recovering.

    That is an empty folder (its files were deleted but the folder itself was locked), or any folder once the
    target holds the complete approved model recorded by setup. Otherwise the rollback may be the only good copy
    of the model, so setup stops and leaves it alone.
    """
    rollback = model_rollback_path(target)
    if not rollback.exists():
        return
    leftover = not _folder_has_files(rollback)
    if not leftover and _model_folder_ready_at(target, spec.name):
        repo_id, revision = read_model_source_details(target)
        leftover = repo_id == spec.repo_id and revision == model_manifest_entry(spec.repo_id)["revision"]
    if not leftover:
        raise RuntimeError(f"Model rollback folder already exists: {rollback}")
    if not remove_model_rollback(rollback):
        raise RuntimeError(
            f"Could not remove the leftover model rollback folder {rollback} because Windows reports it is in use.\n"
            "Close File Explorer windows showing the models folder, pause OneDrive syncing, then open the app again."
        )


def _copy_approved_files(staging: Path, target: Path, names: Iterable[str]) -> None:
    """Copy only regular files from one approved directory, without importing staging metadata."""
    deployment_policy.check_local_path(staging, "model folder")
    if staging.is_symlink() or staging.is_junction():
        raise RuntimeError(f"Unexpected link in model staging: {staging}")
    target.mkdir()
    for name in names:
        source = staging / name
        if Path(name).name != name or not stat.S_ISREG(model_integrity.checked_model_file(source).lstat().st_mode):
            raise RuntimeError(f"Expected a regular model file: {name}")
        shutil.copyfile(source, target / name)


def _check_model_target(target: Path, spec: ModelDownloadSpec) -> None:
    if model_integrity.managed_model_repo(target, target.parent.parent) != spec.repo_id:
        raise model_integrity.ModelIntegrityError(f"Unexpected installation folder for {spec.repo_id}: {target}")


def copy_staged_model_to_target(staging: Path, target: Path, spec: ModelDownloadSpec) -> None:
    _check_model_target(target, spec)
    entry = model_manifest_entry(spec.repo_id)
    rollback = model_rollback_path(target)
    if rollback.exists():
        raise RuntimeError(f"Model rollback folder already exists: {rollback}")

    had_target = target.exists()
    if had_target:
        target.replace(rollback)
    try:
        _copy_approved_files(staging, target, entry["files"])
        if spec.vulkan:
            _copy_approved_files(staging / "vulkan", target / "vulkan", (*vulkan_assets.LIBRARIES, "ggml.bin"))
        guide_text = MODEL_GUIDES.get(spec.name)
        if guide_text:
            (target / "README_MODEL_FILES.txt").write_text(guide_text, encoding="utf-8")
        if not _model_folder_ready_at(target, spec.name):
            raise RuntimeError(f"Copied model failed validation in {target}")
        problems = verify_install_files(target, spec)
        if problems:
            raise RuntimeError(f"Installed model failed verification: {problems[:5]}")
        write_model_source(target, spec.repo_id, entry["revision"])
    except BaseException:
        if target.exists():
            shutil.rmtree(target)
        if had_target and rollback.exists():
            rollback.replace(target)
        raise


def verify_downloaded_model(
    root: Path,
    spec: ModelDownloadSpec,
    staging: Path | None = None,
    returned_path: str | list[Any] | None = None,
) -> None:
    folder = staging or root / spec.target_subdir
    if _model_folder_ready_at(folder, spec.name):
        return
    target = root / spec.target_subdir
    raise RuntimeError(
        "Model download did not produce expected files for "
        f"{spec.repo_id}.\n"
        f"Staging folder: {folder}\n"
        f"Final target folder: {target}\n"
        f"snapshot_download returned: {returned_path}\n"
        f"Staging top-level files: {_model_folder_preview(folder)}\n"
        f"Final target top-level files: {_model_folder_preview(target)}"
    )


class _DiscardWriter:
    def write(self, value: str) -> int:
        return len(value)

    def flush(self) -> None:
        pass


def _byte_progress_tqdm_class(byte_bars: list[Any], checkpoint) -> type | None:
    """A tqdm class for snapshot_download that records its byte progress bar instead of drawing it.

    snapshot_download builds one shared byte bar (unit "B") from tqdm_class and every file download, hf_xet
    included, updates it as bytes arrive. It also uses the class for its file-count bar, so this stays a real
    tqdm subclass. None when tqdm is not installed; progress then falls back to the staging folder size.
    """
    try:
        from tqdm import tqdm
    except ImportError:
        return None

    class ByteProgressTqdm(tqdm):
        def __init__(self, *args, **kwargs):
            # pythonw has no stderr, and nothing should be drawn anyway.
            kwargs["file"] = _DiscardWriter()
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            if self.unit == "B":
                byte_bars.append(self)

        def update(self, n=1):
            checkpoint()
            return super().update(n)

    return ByteProgressTqdm


def download_snapshot_with_progress(
    spec: ModelDownloadSpec,
    staging: Path,
    total_bytes: int | None,
    base_progress: int,
    end_progress: int,
    on_event,
    downloader: Callable[..., str],
    checkpoint=lambda: None,
) -> str:
    result: dict[str, Any] = {}
    byte_bars: list[Any] = []
    byte_bar_class = _byte_progress_tqdm_class(byte_bars, checkpoint)

    def worker() -> None:
        try:
            entry = model_manifest_entry(spec.repo_id)
            kwargs: dict[str, Any] = {
                "repo_id": spec.repo_id,
                # Pinned commit from resources/model_manifest.json, never the moving main branch.
                "revision": entry["revision"],
                "allow_patterns": list(entry["files"]),
                "local_dir": str(staging),
                "local_files_only": False,
                "force_download": True,
                # Public models only: never send a cached Hugging Face token from this laptop.
                "token": False,
            }
            if byte_bar_class is not None:
                kwargs["tqdm_class"] = byte_bar_class
            checkpoint()
            result["path"] = downloader(**kwargs)
        except BaseException as exc:  # pragma: no cover - propagated below
            result["error"] = exc

    def downloaded_bytes() -> int:
        # hf_xet writes files in large bursts, so the staging folder can sit still for minutes while bytes arrive.
        # The byte counter huggingface_hub keeps for the whole snapshot shows the real progress.
        counted = max((int(bar.n) for bar in byte_bars), default=0)
        return max(counted, folder_size_bytes(staging))

    thread = threading.Thread(target=worker, name=f"download-{spec.name}", daemon=True)
    started = time.time()
    thread.start()

    while thread.is_alive():
        checkpoint()
        downloaded = downloaded_bytes()
        elapsed = time.time() - started
        filename = largest_file_name(staging, spec.repo_id)
        progress = None
        total = total_bytes or max((int(bar.total or 0) for bar in byte_bars), default=0)
        if total > 0:
            local_percent = max(0, min(100, int((min(downloaded, total) / total) * 100)))
            progress = base_progress + int(((end_progress - base_progress) * local_percent) / 100)
        detail = format_model_download_status(filename, downloaded, total or None, elapsed)
        on_event(PipProgressEvent("Downloading model", detail, progress, detail))
        thread.join(MODEL_DOWNLOAD_POLL_SECONDS)

    thread.join()
    if "error" in result:
        raise result["error"]

    downloaded = folder_size_bytes(staging)
    elapsed = time.time() - started
    filename = largest_file_name(staging, spec.repo_id)
    detail = format_model_download_status(filename, downloaded, total_bytes, elapsed)
    on_event(PipProgressEvent("Downloading model", detail, end_progress, detail))
    return str(result.get("path", ""))


def reusable_model(root: Path, spec: ModelDownloadSpec) -> bool:
    """Validate the selected folder even when config still points to another model."""
    target = root / spec.target_subdir
    if not _model_folder_ready(root, spec.name):
        return False
    repo, revision = read_model_source_details(target)
    approved = model_manifest_entry(spec.repo_id)["revision"]
    if repo != spec.repo_id or revision not in (None, approved) or verify_install_files(target, spec):
        return False
    if revision is None:
        write_model_source(target, spec.repo_id, approved)
    return True


def stage_openai_model(root: Path, spec: ModelDownloadSpec, staging: Path, on_event, wait_if_paused=lambda: None) -> str:
    checkpoint = openai_models.CHECKPOINTS[spec.repo_id]
    entry = model_manifest_entry(spec.repo_id)
    if entry["revision"] != checkpoint.digest:
        raise RuntimeError("OpenAI checkpoint does not match the approved revision.")
    # Download + conversion coexist until validation. Copy to the app may be on another volume.
    output_bytes = 820_000_000 if checkpoint is openai_models.TURBO else 250_000_000
    if spec.vulkan:
        output_bytes += checkpoint.size + 60_000_000
    peak = max(checkpoint.size + output_bytes, 2 * output_bytes if root.drive == staging.drive else 0)
    if (shutil.disk_usage(staging).free < peak
            or shutil.disk_usage(root).free < output_bytes):
        raise RuntimeError(f"Insufficient disk space for {spec.repo_id}. Free space or choose another model.")
    configure_download_tls(root)
    last = -1

    def report(count: int) -> None:
        nonlocal last
        wait_if_paused()
        percent = int(80 * count / checkpoint.size)
        if percent != last:
            last = percent
            detail = f"{count / 1e6:,.0f} of {checkpoint.size / 1e6:,.0f} MB from OpenAI"
            on_event(PipProgressEvent("Downloading model", detail, last, detail))

    source = staging / (checkpoint.name + ".pt")
    try:
        if spec.vulkan:
            detail = "Installing verified Whisper.net Vulkan runtime from NuGet (39 MB)..."
            on_event(PipProgressEvent("Preparing AMD GPU", detail, 0, detail))
            try:
                vulkan_assets.install_runtime(staging, find_local_ca_bundle(root), checkpoint=wait_if_paused)
            except SetupClosed:
                raise
            except Exception as exc:
                raise RuntimeError(f"Vulkan runtime from NuGet unavailable. Choose a CPU model or retry. {exc}") from exc
        wait_if_paused()
        openai_models.download(checkpoint, source, report, find_local_ca_bundle(root))
        detail = "Checking SHA-256 and converting Whisper on this PC..."
        on_event(PipProgressEvent("Converting model", detail, 85, detail))
        recipe = resource_root(installer_source_root()) / (checkpoint.name + ".zlib")
        openai_models.convert(checkpoint, source, staging, recipe, entry["recipe_sha256"],
                              vulkan=spec.vulkan, wait_if_paused=wait_if_paused)
    finally:
        source.unlink(missing_ok=True)
    return str(staging)


def download_default_models(root: Path, on_event, downloader: Callable[..., str] | None = None,
                            *, checkpoint=lambda: None) -> list[str]:
    package_path = local_package_dir(root)
    if package_path.exists() and str(package_path) not in sys.path:
        sys.path.insert(0, str(package_path))
    downloaded: list[str] = []
    model_downloads = active_model_downloads()
    total = len(model_downloads)
    for index, spec in enumerate(model_downloads, start=1):
        checkpoint()
        target = root / spec.target_subdir
        _check_model_target(target, spec)
        clear_stale_model_rollback(spec, target)
        target.mkdir(parents=True, exist_ok=True)
        base_progress = int(((index - 1) / total) * 100)
        if reusable_model(root, spec):
            on_event(
                PipProgressEvent(
                    "Model ready",
                    f"{spec.repo_id} already exists in {target}",
                    int((index / total) * 100),
                    f"skip {spec.repo_id}",
                )
            )
            continue

        detail = f"{spec.repo_id} -> {target}"
        on_event(PipProgressEvent("Downloading model", detail, base_progress, detail))
        staging = prepare_model_download_staging_dir(root, spec)
        end_progress = int((index / total) * 100)
        direct = spec.repo_id in openai_models.CHECKPOINTS
        if direct:
            try:
                returned_path = stage_openai_model(root, spec, staging, on_event, checkpoint)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        else:
            if downloader is None:
                with online_huggingface_download_env(root):
                    from huggingface_hub import snapshot_download
                downloader = snapshot_download
            total_bytes = fetch_model_repo_size(spec.repo_id, root)
            if total_bytes:
                size_detail = f"{spec.repo_id} download size: {format_bytes(total_bytes)}"
                on_event(PipProgressEvent("Model size", size_detail, base_progress, size_detail))
            else:
                size_detail = f"{spec.repo_id} download size unavailable; showing elapsed time"
                on_event(PipProgressEvent("Model size unavailable", size_detail, None, size_detail))

            with online_huggingface_download_env(root):
                returned_path = download_snapshot_with_progress(
                    spec,
                    staging,
                    total_bytes,
                    base_progress,
                    end_progress,
                    on_event,
                    downloader,
                    checkpoint,
                )
        checkpoint()
        verify_downloaded_model(root, spec, staging, returned_path)
        check_detail = f"Checking {spec.repo_id} files against approved digests"
        on_event(PipProgressEvent("Verifying model", check_detail, end_progress, check_detail))
        problems = verify_install_files(staging, spec, staging=True)
        if problems:
            shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(
                f"Downloaded {spec.repo_id} does not match the approved model files, so it was not installed.\n"
                + "\n".join(problems[:10])
            )
        # Finish the replace/rollback transaction as a unit once it starts.
        checkpoint()
        copy_staged_model_to_target(staging, target, spec)
        if direct:
            shutil.rmtree(staging, ignore_errors=True)
        downloaded.append(spec.name)
        rollback = model_rollback_path(target)
        if not remove_model_rollback(rollback):
            # The new model is installed and recorded; the next run removes the folder once nothing holds it.
            detail = f"{detail} (old model folder {rollback} is in use and will be removed on the next start)"
        on_event(PipProgressEvent("Model downloaded", detail, end_progress, detail))
    return downloaded


def create_startup_splash():
    import tkinter as tk
    from tkinter import ttk

    splash = tk.Tk()
    splash.title("Starting Meeting Scribe")
    splash.geometry("420x170")
    splash.resizable(False, False)
    splash.configure(bg="#f7f7f7")

    width = 420
    height = 170
    screen_width = splash.winfo_screenwidth()
    screen_height = splash.winfo_screenheight()
    left = int((screen_width - width) / 2)
    top = int((screen_height - height) / 2)
    splash.geometry(f"{width}x{height}+{left}+{top}")

    title = tk.Label(
        splash,
        text="Meeting Scribe",
        font=("Segoe UI", 14, "bold"),
        bg="#f7f7f7",
        fg="#1f1f1f",
    )
    title.pack(fill="x", padx=24, pady=(22, 8))

    status = tk.StringVar(value="Starting...")
    status_label = tk.Label(
        splash,
        textvariable=status,
        font=("Segoe UI", 10),
        bg="#f7f7f7",
        fg="#333333",
        anchor="w",
    )
    status_label.pack(fill="x", padx=24, pady=(0, 12))

    progress = ttk.Progressbar(splash, mode="indeterminate")
    progress.pack(fill="x", padx=24, pady=(0, 18))
    progress.start(12)

    splash.update_idletasks()
    splash.update()
    return splash, status


def update_startup_splash(splash, status, message: str) -> None:
    if splash is None:
        return
    status.set(message)
    splash.update_idletasks()
    splash.update()


def close_startup_splash(splash) -> None:
    if splash is not None:
        splash.destroy()


def launch_gui(root: Path, splash=None, splash_status=None) -> int:
    # The app runs in this process after setup: it must not keep setup's CPU cap.
    release_setup_cpu_cap()
    os.chdir(root)
    os.environ["LOCAL_WHISPER_APP_ROOT"] = str(root)
    os.environ["LOCAL_WHISPER_SOURCE_ROOT"] = str(installer_source_root())
    # Setup is over: from here on nothing may reach the network.
    from offline_guard import enforce_offline

    enforce_offline()

    if splash is None:
        try:
            splash, splash_status = create_startup_splash()
        except Exception:
            splash = None
            splash_status = None
    update_startup_splash(splash, splash_status, "Checking local app files...")

    app_dir = str(app_source_dir())
    package_dir = str(local_package_dir(root))
    if package_dir not in sys.path:
        sys.path.insert(0, package_dir)
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    try:
        update_startup_splash(splash, splash_status, "Loading audio and AI components...")
        from meeting_transcriber_gui import main

        update_startup_splash(splash, splash_status, "Opening transcriber window...")
    finally:
        close_startup_splash(splash)
    return main()


def apply_windows_cpu_limit(
    process: subprocess.Popen,
    percent: int = SETUP_CPU_LIMIT_PERCENT,
    platform_name: str | None = None,
    kernel32: Any | None = None,
) -> bool:
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name != "win32":
        return False

    process_handle = getattr(process, "_handle", None)
    if process_handle is None:
        return False

    kernel32 = kernel32 or ctypes.WinDLL("kernel32", use_last_error=True)
    job_handle = _cpu_capped_job_for(kernel32, int(process_handle), percent)
    if not job_handle:
        return False
    setattr(process, "_cpu_limit_job_handle", job_handle)
    return True


def _cpu_capped_job_for(kernel32: Any, process_handle: int, percent: int) -> Any | None:
    """Put a process into a new job object with a CPU hard cap; the job handle, or None if Windows refused."""
    job_handle = None
    try:
        job_handle = kernel32.CreateJobObjectW(None, None)
        if not job_handle:
            return None
        if not _set_job_cpu_limit(job_handle, percent, kernel32):
            kernel32.CloseHandle(job_handle)
            return None
        assigned = kernel32.AssignProcessToJobObject(job_handle, process_handle)
        if not assigned:
            kernel32.CloseHandle(job_handle)
            return None
        return job_handle
    except Exception:
        if job_handle:
            try:
                kernel32.CloseHandle(job_handle)
            except Exception:
                pass
        return None


def _set_job_cpu_limit(job_handle: Any, percent: int, kernel32: Any | None = None) -> bool:
    """At 100% disable rate control but keep the job so the user can lower the limit again."""
    if not 0 < percent <= 100:
        return False
    try:
        kernel32 = kernel32 or ctypes.WinDLL("kernel32", use_last_error=True)
        info = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
        if percent < 100:
            info.ControlFlags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
            info.CpuRate = max(1, int(percent)) * 100
        return bool(
            kernel32.SetInformationJobObject(
                job_handle,
                JobObjectCpuRateControlInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
        )
    except Exception:
        return False


SETUP_CPU_JOB: dict[str, Any] = {"handle": None, "kernel32": None}


def apply_setup_cpu_cap(
    percent: int = SETUP_CPU_LIMIT_PERCENT,
    platform_name: str | None = None,
    kernel32: Any | None = None,
) -> bool:
    """Cap this setup process at percent of total CPU while it installs.

    Windows puts processes started from here (pip) into the same job, so the cap covers the whole install:
    package install, model download, digest checks and the model copy. Returns False when Windows refuses,
    for example when an older Windows does not allow nested jobs; pip then gets its own cap instead.
    """
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name != "win32" or SETUP_CPU_JOB["handle"]:
        return bool(SETUP_CPU_JOB["handle"])
    kernel32 = kernel32 or ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        # A real handle, not GetCurrentProcess()'s -1 pseudo handle, which ctypes would pass as a 32-bit int.
        process_handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, os.getpid())
    except Exception:
        return False
    if not process_handle:
        return False
    try:
        job_handle = _cpu_capped_job_for(kernel32, int(process_handle), percent)
    finally:
        try:
            kernel32.CloseHandle(process_handle)
        except Exception:
            pass
    if not job_handle:
        return False
    SETUP_CPU_JOB["handle"] = job_handle
    SETUP_CPU_JOB["kernel32"] = kernel32
    return True


def setup_cpu_cap_active() -> bool:
    return bool(SETUP_CPU_JOB["handle"])


def release_setup_cpu_cap() -> bool:
    """Remove the setup CPU cap. A process cannot leave its job, but a job without rate control limits nothing."""
    job_handle = SETUP_CPU_JOB["handle"]
    if not job_handle:
        return False
    kernel32 = SETUP_CPU_JOB["kernel32"]
    released = _set_job_cpu_limit(job_handle, 100, kernel32)
    try:
        (kernel32 or ctypes.WinDLL("kernel32", use_last_error=True)).CloseHandle(job_handle)
    except Exception:
        pass
    SETUP_CPU_JOB["handle"] = None
    SETUP_CPU_JOB["kernel32"] = None
    return released


def close_windows_cpu_limit(process: subprocess.Popen, kernel32: Any | None = None) -> None:
    job_handle = getattr(process, "_cpu_limit_job_handle", None)
    if not job_handle:
        return
    try:
        kernel32 = kernel32 or ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle(job_handle)
    except Exception:
        pass
    try:
        delattr(process, "_cpu_limit_job_handle")
    except Exception:
        pass


ACTIVE_PIP_PROCESSES: set[subprocess.Popen] = set()
_pip_job_lock = threading.Lock()


def change_setup_cpu_limit(percent: int) -> bool:
    if setup_cpu_cap_active():
        return _set_job_cpu_limit(SETUP_CPU_JOB["handle"], percent, SETUP_CPU_JOB["kernel32"])
    # When Windows refused the shared job, pip alone owns the limit. Its worker
    # can finish and close the handle while a mouse event is being delivered.
    with _pip_job_lock:
        for process in ACTIVE_PIP_PROCESSES:
            handle = getattr(process, "_cpu_limit_job_handle", None)
            if handle:
                return _set_job_cpu_limit(handle, percent)
    return False


class SetupClosed(Exception):
    """The user closed the setup window while work was paused."""


class SetupControl:
    """Coordinate the UI, setup worker and optional pip child without suspending Tk."""

    def __init__(self):
        self._running = threading.Event()
        self._running.set()
        self.closed = False
        self.limit = SETUP_CPU_LIMIT_PERCENT

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def checkpoint(self) -> None:
        self._running.wait()
        if self.closed:
            raise SetupClosed()

    def close(self) -> None:
        self.closed = True
        self._running.set()

    def select(self, percent: int) -> bool:
        if percent and percent != self.limit:
            if not change_setup_cpu_limit(percent):
                return False
            self.limit = percent
        # Keep the last real CPU limit throughout a pause. Zero is a slider
        # position, never a rate passed to the job containing the UI.
        if self.paused != (percent == 0):
            with _pip_job_lock:
                for process in ACTIVE_PIP_PROCESSES:
                    if not self._signal_pip(process, pause=percent == 0):
                        return False
                if percent:
                    self._running.set()
                else:
                    self._running.clear()
        return True

    @staticmethod
    def _signal_pip(process, *, pause: bool) -> bool:
        try:
            process.stdin.write("P" if pause else "R")
            process.stdin.flush()
            return True
        except (OSError, ValueError):
            return process.poll() is not None


def terminate_active_pip() -> None:
    """Stop pip when the user closes setup, so it does not keep writing to site-packages."""
    for process in list(ACTIVE_PIP_PROCESSES):
        try:
            if process.poll() is None:
                process.terminate()
        except Exception:
            pass


def run_pip_install(root: Path, on_event, package_root: Path | None = None,
                    cpu_percent: int = SETUP_CPU_LIMIT_PERCENT, *,
                    control: SetupControl | None = None) -> PipInstallResult:
    package_root = package_root or installer_source_root()
    if discard_packages_from_other_python(root):
        detail = f"Removed packages installed by a different Python; reinstalling for {current_package_python()}"
        on_event(PipProgressEvent("Clean install", detail, None, detail))
    local_package_dir(root).mkdir(parents=True, exist_ok=True)
    cmd = pip_install_command(root, package_root)
    command = subprocess.list2cmdline(cmd)
    on_event(PipProgressEvent("Running command", command, 0, command))
    if control:
        control.checkpoint()
    process = subprocess.Popen(
        cmd,
        cwd=str(package_root),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    with _pip_job_lock:
        ACTIVE_PIP_PROCESSES.add(process)
        cpu_limited = not setup_cpu_cap_active() and apply_windows_cpu_limit(process, cpu_percent)
        if control and control.paused:
            control._signal_pip(process, pause=True)
    assert process.stdout is not None
    parser = PipProgressParser()
    recent_output: deque[str] = deque(maxlen=25)
    try:
        if cpu_limited:
            detail = f"Package install CPU limit: {cpu_percent}% of total CPU"
            on_event(PipProgressEvent("CPU limit", detail, None, detail))
        for line in iter_cli_progress_output(process.stdout):
            stripped = line.rstrip()
            recent_output.append(stripped)
            on_event(parser.parse(stripped))
        code = process.wait()
        if control:
            control.checkpoint()
    finally:
        with _pip_job_lock:
            ACTIVE_PIP_PROCESSES.discard(process)
            close_windows_cpu_limit(process)
            if getattr(process, "stdin", None):
                process.stdin.close()
    if code == 0:
        write_package_python_marker(root)
    return PipInstallResult(code, command, list(recent_output))


def write_setup_error_log(
    root: Path,
    context: str,
    message: str,
    command: str = "",
    recent_output: list[str] | None = None,
) -> Path:
    return append_error_log(
        root,
        context,
        message,
        {
            "command": command,
            "recent_output": recent_output or [],
        },
    )


def needs_setup(root: Path, required: Mapping[str, str] | None = None) -> bool:
    required = required or runtime_required_imports()
    ensure_portable_layout(root, installer_source_root())
    models_missing = any(value == BootstrapStatus.MISSING for value in model_folder_status(root).values())
    return bool(missing_runtime_imports(root, required)) or models_missing or not (root / SETUP_MARKER).exists()


SETUP_BUTTON_LIGHT = "#DCEBFA"
SETUP_BUTTON_TEXT = "#1E3A5F"
SETUP_BUTTON_HOVER = "#24508F"
SETUP_BUTTON_HOVER_TEXT = "#FFFFFF"


def style_setup_button(button) -> None:
    """Light-blue buttons that turn dark blue on hover, matching the Meeting Scribe app."""

    def set_colors(background: str, foreground: str) -> None:
        if str(button.cget("state")) != "disabled":
            button.config(bg=background, fg=foreground)

    button.config(
        bg=SETUP_BUTTON_LIGHT,
        fg=SETUP_BUTTON_TEXT,
        activebackground=SETUP_BUTTON_HOVER,
        activeforeground=SETUP_BUTTON_HOVER_TEXT,
        relief="flat",
        borderwidth=0,
        highlightthickness=0,
        padx=10,
        pady=5,
        cursor="hand2",
        font=("Segoe UI", 10),
    )
    button.bind("<Enter>", lambda _event: set_colors(SETUP_BUTTON_HOVER, SETUP_BUTTON_HOVER_TEXT), add="+")
    button.bind("<Leave>", lambda _event: set_colors(SETUP_BUTTON_LIGHT, SETUP_BUTTON_TEXT), add="+")


def run_bootstrap(*, show_setup: bool = False) -> int:
    root = runtime_root()
    package_root = installer_source_root()
    splash = None
    splash_status = None
    try:
        splash, splash_status = create_startup_splash()
        update_startup_splash(splash, splash_status, "Preparing local app folder...")
    except Exception:
        splash = None
        splash_status = None

    try:
        deployment_policy.check_local_path(root, "transcriber installation")
        for name in model_integrity.SETUP_MODEL_REPOS:
            deployment_policy.check_local_path(root / "models" / name, "model folder")
        return _run_bootstrap(root, package_root, splash, splash_status, show_setup)
    except deployment_policy.PolicyError as exc:
        from tkinter import messagebox

        messagebox.showerror("Meeting Scribe policy", str(exc), parent=splash)
        close_startup_splash(splash)
        return 1


def _run_bootstrap(root: Path, package_root: Path, splash, splash_status, show_setup: bool) -> int:
    try:
        current = configured_backend(root)
    except (model_integrity.ModelIntegrityError, deployment_policy.PolicyError) as exc:
        from tkinter import messagebox

        messagebox.showwarning("Choose a managed model", str(exc), parent=splash)
        current = CPU_BACKEND
        show_setup = True
    custom_model = current is None
    if custom_model:
        raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
        current = INTEL_OPENVINO_BACKEND if str(raw.get("device", "")).lower().startswith("openvino") else CPU_BACKEND
    set_install_backend(current)
    ensure_portable_layout(root, package_root)
    update_startup_splash(splash, splash_status, "Checking Python packages...")
    required_imports = runtime_required_imports()
    missing_packages = missing_runtime_imports(root, required_imports)
    update_startup_splash(splash, splash_status, "Checking default AI models...")
    setup_missing = not (root / SETUP_MARKER).exists()
    models_missing = not custom_model and any(value == BootstrapStatus.MISSING for value in model_folder_status(root).values())
    repairs = not custom_model and bool(model_upgrades_available(root))
    if not (show_setup or missing_packages or setup_missing or models_missing or repairs):
        update_startup_splash(splash, splash_status, "Dependencies ready.")
        return launch_gui(root, splash, splash_status)

    pc = model_picker.detect_hardware(
        detect_windows_gpu_names(), os.environ.get(FORCE_CPU_ENV, "").strip().lower() in {"1", "true", "yes", "on"}
    )
    installed = None
    if not custom_model:
        for candidate in (current, *(b for b in MODEL_CHOICES if b is not current)):
            if candidate is INTEL_OPENVINO_BACKEND and not pc.intel_gpu:
                continue
            if candidate.model_downloads[0].vulkan and not pc.amd_gpu:
                continue
            if reusable_model(root, candidate.model_downloads[0]):
                installed = candidate.key
                break
        recommended, _ = model_picker.recommendation(pc, installed)
        set_install_backend(next(b for b in MODEL_CHOICES if b.key == recommended))
    close_startup_splash(splash)

    install_log_file = reset_install_log(root, setup_install_summary(package_root))
    append_install_log(root, "Setup", "Installer opened", {"install_log": str(install_log_file)})

    import tkinter as tk
    from tkinter import messagebox, ttk

    window = tk.Tk()
    window.title("Meeting Scribe Setup")
    window.geometry(f"{min(930, window.winfo_screenwidth()-40)}x{min(700, window.winfo_screenheight()-85)}")
    window.minsize(740, 565)
    window.configure(bg="#f7f7f7")

    style = ttk.Style(window)
    style.theme_use("clam")
    style.configure(SETUP_PROGRESS_STYLE, troughcolor="#e1e1e1", background="#2d6cdf")
    style.configure(DETAIL_PROGRESS_STYLE, troughcolor="#e1e1e1", background="#4f9cff")
    style.configure(COMPLETE_PROGRESS_STYLE, troughcolor="#e1e1e1", background="#2e7d32")

    step_states = {step: StepState.PENDING for step in BOOTSTRAP_STEPS}
    spinner_frames = list(NPM_DOTS5_SPINNER_FRAMES)
    spinner_index = 0
    current_step = BOOTSTRAP_STEPS[0]
    detail_progress_value = tk.IntVar(value=0)
    overall_progress_value = tk.IntVar(value=0)
    package_detail = tk.StringVar(value=setup_install_summary(package_root))
    command_detail = tk.StringVar(value="")
    eta_detail = tk.StringVar(value="")
    final_message_active = tk.BooleanVar(value=False)
    ui_thread = threading.current_thread()
    step_diagnostics = {step: StepDiagnostic(step) for step in BOOTSTRAP_STEPS}
    step_progress_values = {step: 0 for step in BOOTSTRAP_STEPS}
    tooltip_refs = []
    pip_tracker: dict[str, PipInstallProgressTracker | None] = {"value": None}
    install_button_ref: dict[str, Any] = {"value": None}

    def log_install(context: str, message: str, details: Mapping[str, Any] | Iterable[str] | str | None = None) -> None:
        try:
            append_install_log(root, context, message, details)
        except Exception:
            pass

    title = tk.Label(
        window,
        text="Meeting Scribe",
        font=("Segoe UI", 18, "bold"),
        anchor="w",
        bg="#f7f7f7",
        fg="#1f1f1f",
    )
    title.pack(fill="x", padx=24, pady=(22, 4))

    summary = tk.Label(
        window,
        text=(
            "First-time setup checks local prerequisites. Future launches open "
            "the transcriber immediately."
        ),
        wraplength=800,
        justify="left",
        anchor="w",
        bg="#f7f7f7",
        fg="#333333",
    )
    summary.pack(fill="x", padx=24, pady=(0, 18))

    overall_bar = ttk.Progressbar(
        window,
        maximum=100,
        variable=overall_progress_value,
        style=SETUP_PROGRESS_STYLE,
    )
    overall_bar.pack(fill="x", padx=24, pady=(0, 20))

    body = tk.Frame(window, bg="#f7f7f7")
    body.pack(fill="both", expand=True, padx=24, pady=(0, 16))

    task_frame = tk.Frame(body, bg="#f7f7f7")
    task_frame.pack(side="left", fill="both", expand=False, padx=(0, 24))

    detail_frame = tk.Frame(body, bg="#ffffff", highlightbackground="#dddddd", highlightthickness=1)
    detail_frame.pack(side="right", fill="both", expand=True)

    task_labels: dict[str, tk.Label] = {}
    for step in BOOTSTRAP_STEPS:
        row = tk.Label(
            task_frame,
            text=f"○ {step}",
            font=("Segoe UI", 10),
            anchor="w",
            width=34,
            bg="#f7f7f7",
            fg="#222222",
        )
        row.pack(fill="x", pady=3)
        task_labels[step] = row
        tooltip_refs.append(ToolTip(row, lambda name=step: build_step_tooltip(step_diagnostics[name])))

    task_frame.pack_forget()
    overall_bar.pack_forget()
    install_frame = tk.Frame(detail_frame, bg="white")
    install_frame.pack(fill="both", expand=True)
    install_button_row = tk.Frame(install_frame, bg="white")
    install_button_row.pack(side="bottom", fill="x", padx=16, pady=(4, 12))
    selection_detail = tk.StringVar()
    selection_label = tk.Label(install_frame, textvariable=selection_detail, font=("Segoe UI", 9),
                               bg="#f1f5fa", fg="#233854", justify="left", anchor="w", padx=12, pady=7)
    selection_label.pack(side="bottom", fill="x", padx=16, pady=5)
    selection_label.bind("<Configure>", lambda e: selection_label.configure(wraplength=max(250, e.width - 30)))
    install_content = tk.Frame(install_frame, bg="white")
    install_content.pack(side="top", fill="both", expand=True)

    def selection_changed(backend):
        set_install_backend(backend)
        spec = backend.model_downloads[0]
        packages = ", ".join(setup_package_list(package_root))
        if custom_model:
            description = "Keep custom model"
        else:
            available = model_picker.already_installed(backend.key, installed)
            download = "Already installed" if available else f"{spec.approx_size} download"
            info = model_picker.OPTIONS[backend.key]
            description = f"{download}   ·   {info.model_size} on disk   ·   {spec.target_subdir}"
            if not available:
                description += f"\nAllow about {info.setup_space} for setup including temporary files."
                if spec.repo_id in openai_models.CHECKPOINTS:
                    description += (" Includes the NuGet GPU runtime and CPU fallback." if spec.vulkan
                                    else " This model requires no connection to Hugging Face.")
        selection_detail.set(f"{description}\nPackages: {packages}\nInstall path: {root}")

    if custom_model:
        selection_changed(active_backend())
    model_picker.build_picker(install_content, pc, MODEL_CHOICES, installed, selection_changed, custom_model)
    summary.configure(text="Downloads start when you click Install. Transcription runs offline.  •  Publisher: " + APP_PUBLISHER)
    if repairs:
        title.configure(text="Meeting Scribe   ·   Repair speech model")

    progress_frame = tk.Frame(detail_frame, bg="#ffffff")
    progress_frame.columnconfigure(0, weight=1)
    progress_frame.rowconfigure(4, weight=1)

    detail_title = tk.Label(
        progress_frame,
        text="Preparing setup",
        font=("Segoe UI", 14, "bold"),
        anchor="w",
        bg="#ffffff",
        fg="#1f1f1f",
    )
    detail_title.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 6))

    def readonly_text(parent, height: int, font: tuple[str, int], foreground: str, wrap: str = "word") -> tk.Text:
        widget = tk.Text(
            parent,
            height=height,
            wrap=wrap,
            font=font,
            bg="#ffffff",
            fg=foreground,
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            padx=0,
            pady=0,
        )
        widget.configure(state="disabled", cursor="arrow", takefocus=False)
        return widget

    command_text = readonly_text(
        progress_frame,
        height=3,
        font=("Cascadia Mono", 9),
        foreground="#505050",
        wrap="char",
    )
    command_text.grid(row=1, column=0, sticky="ew", padx=18, pady=(0, 10))

    detail_bar = ttk.Progressbar(
        progress_frame,
        maximum=100,
        variable=detail_progress_value,
        style=DETAIL_PROGRESS_STYLE,
    )
    detail_bar.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 12))
    detail_bar_mode = {"indeterminate": False}

    eta_label = tk.Label(
        progress_frame,
        textvariable=eta_detail,
        font=("Segoe UI", 9),
        anchor="w",
        justify="left",
        bg="#ffffff",
        fg="#666666",
    )
    eta_label.grid(row=3, column=0, sticky="ew", padx=18, pady=(0, 8))

    package_text = readonly_text(
        progress_frame,
        height=3,
        font=("Segoe UI", 10),
        foreground="#222222",
        wrap="word",
    )
    package_text.grid(row=4, column=0, sticky="nsew", padx=18, pady=(0, 6))

    from setup_speed import SetupSpeedSlider

    control = SetupControl()

    def change_cpu_limit(percent: int) -> bool:
        was_paused = control.paused
        changed = control.select(percent)
        if changed and was_paused != control.paused:
            message = "Setup paused" if control.paused else "Setup resumed"
            log_install(current_step, message)
            append_details_log(message)
            if detail_bar_mode["indeterminate"]:
                if control.paused:
                    detail_bar.stop()
                else:
                    detail_bar.start(12)
            render_steps()
        else:
            log_install(current_step, "CPU limit change", {"percent": percent, "applied": changed})
        return changed

    cpu_slider = SetupSpeedSlider(progress_frame, change_cpu_limit)

    def show_cpu_slider() -> None:
        cpu_slider.grid(row=6, column=0, sticky="ew", padx=18, pady=(0, 8))

    def start_setup_cpu_cap() -> None:
        if not apply_setup_cpu_cap(control.limit):
            return
        detail = f"Setup CPU limit: {control.limit}% of total CPU"
        log_install(BOOTSTRAP_STEPS[0], "CPU limit", {"detail": detail})
        show_cpu_slider()

    button_row = tk.Frame(progress_frame, bg="#ffffff")
    button_row.grid(row=7, column=0, sticky="ew", padx=18, pady=(0, 14))

    details_button = tk.Button(button_row, text="Show install log", width=16)
    details_button.pack(side="left")

    launch_now_button = tk.Button(button_row, text="Launch now", width=14, state="disabled")

    details_frame = tk.Frame(progress_frame, bg="#ffffff")
    details_text = tk.Text(
        details_frame,
        height=4,
        wrap="word",
        font=("Cascadia Mono", 9),
        bg="#ffffff",
        fg="#333333",
        relief="solid",
        borderwidth=1,
        highlightthickness=0,
        padx=6,
        pady=4,
    )
    details_scroll = ttk.Scrollbar(details_frame, orient="vertical", command=details_text.yview)
    details_text.configure(yscrollcommand=details_scroll.set, state="disabled", cursor="arrow")
    details_scroll.pack(side="right", fill="y")
    details_text.pack(side="left", fill="both", expand=True)

    error_frame = tk.Frame(detail_frame, bg="#ffffff")
    error_title = tk.Label(
        error_frame,
        text="Setup needs attention",
        font=("Segoe UI", 14, "bold"),
        anchor="w",
        bg="#ffffff",
        fg="#b00020",
    )
    error_title.pack(fill="x", padx=18, pady=(18, 8))
    error_message = tk.Label(
        error_frame,
        text="",
        font=("Segoe UI", 10),
        anchor="nw",
        justify="left",
        bg="#ffffff",
        fg="#222222",
        wraplength=500,
    )
    error_message.pack(fill="x", padx=18, pady=(0, 12))
    error_detail_text = tk.Text(
        error_frame,
        height=9,
        wrap="word",
        font=("Cascadia Mono", 9),
        bg="#ffffff",
        fg="#333333",
        relief="solid",
        borderwidth=1,
        highlightthickness=0,
        padx=6,
        pady=4,
    )
    error_detail_text.configure(state="disabled", cursor="arrow", takefocus=False)
    error_detail_text.pack(fill="both", expand=True, padx=18, pady=(0, 12))
    error_button_row = tk.Frame(error_frame, bg="#ffffff")
    error_button_row.pack(fill="x", padx=18, pady=(0, 18))
    retry_button = tk.Button(error_button_row, text="Retry this step", width=16)
    retry_button.pack(side="left")
    copy_details_button = tk.Button(error_button_row, text="Copy details", width=14)
    copy_details_button.pack(side="left", padx=(8, 0))
    open_error_log_button = tk.Button(error_button_row, text="Open error_log.txt", width=16)
    open_error_log_button.pack(side="right")
    choose_again = tk.Button(error_frame, text="Choose another model")
    error_state: dict[str, Any] = {"step": "", "details": "", "log_path": ""}

    def set_text(widget: tk.Text, value: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    details_log_state = {"live_progress": False}

    def append_details_log(line: str, replace_last: bool = False) -> None:
        if not line:
            return
        text = line.rstrip()
        if not text:
            return
        details_text.configure(state="normal")
        insert_index = "end"
        if replace_last:
            if details_log_state["live_progress"]:
                details_text.delete("live_progress_start", "end-1c")
                insert_index = "live_progress_start"
            else:
                details_text.mark_set("live_progress_start", "end-1c")
                details_text.mark_gravity("live_progress_start", "left")
                insert_index = "live_progress_start"
            details_log_state["live_progress"] = True
        else:
            details_log_state["live_progress"] = False
        details_text.insert(insert_index, text + "\n")
        details_text.see("end")
        details_text.configure(state="disabled")

    def toggle_details_log() -> None:
        if details_frame.winfo_ismapped():
            details_frame.grid_remove()
            progress_frame.rowconfigure(5, weight=0)
            details_button.config(text="Show install log")
        else:
            progress_frame.rowconfigure(5, weight=2)
            details_frame.grid(row=5, column=0, sticky="nsew", padx=18, pady=(0, 8))
            details_button.config(text="Hide install log")

    details_button.config(command=toggle_details_log)

    def set_detail_bar_indeterminate(active: bool) -> None:
        if active and not detail_bar_mode["indeterminate"]:
            detail_bar.stop()
            detail_bar.configure(mode="indeterminate")
            if not control.paused:
                detail_bar.start(12)
            detail_bar_mode["indeterminate"] = True
        elif not active and detail_bar_mode["indeterminate"]:
            detail_bar.stop()
            detail_bar.configure(mode="determinate")
            detail_bar_mode["indeterminate"] = False

    def set_command_text(value: str) -> None:
        command_detail.set(value)
        set_text(command_text, value)
        step_diagnostics[current_step].last_output = value

    def run_on_ui(callback):
        if threading.current_thread() is ui_thread:
            return callback()
        control.checkpoint()
        done = threading.Event()
        result = {}

        def wrapped() -> None:
            if control.paused:
                # The user may have paused between the worker's check and
                # this UI turn. Leave the slider visible and responsive.
                window.after(100, wrapped)
                return
            try:
                result["value"] = callback()
            except Exception as exc:  # pragma: no cover - defensive UI bridge
                result["error"] = exc
            finally:
                done.set()

        try:
            window.after(0, wrapped)
        except tk.TclError as exc:
            raise RuntimeError("Setup window was closed.") from exc
        while not done.wait(0.25):
            if control.closed:
                raise SetupClosed()
        if "error" in result:
            raise result["error"]
        return result.get("value")

    sensitive_install_phase = {"active": False}

    def set_sensitive_install_phase(active: bool) -> None:
        sensitive_install_phase["active"] = active

    def short_error_cause(message: str) -> str:
        return setup_error_card_message(message)

    def copy_error_details() -> None:
        window.clipboard_clear()
        window.clipboard_append(error_state.get("details", ""))

    def open_error_log_file() -> None:
        log_path = str(error_state.get("log_path", ""))
        if log_path and Path(log_path).is_file():
            os.startfile(log_path)
        else:
            messagebox.showwarning("Error log not found", "error_log.txt was not found for this failure.")

    def show_progress_pane() -> None:
        error_frame.pack_forget()
        progress_frame.pack(fill="both", expand=True)

    def show_error_card(step: str, message: str, log_path: Path | str = "", details: str = "") -> None:
        detail_text = details or message
        if log_path:
            detail_text = f"{detail_text}\n\nError details saved to {log_path}"
        error_state.update({"step": step, "details": detail_text, "log_path": str(log_path)})

        def apply() -> None:
            progress_frame.pack_forget()
            error_message.config(text=short_error_cause(message))
            set_text(error_detail_text, detail_text)
            error_frame.pack(fill="both", expand=True)
            if not custom_model and step in BOOTSTRAP_STEPS[3:6]:
                choose_again.pack(before=error_detail_text, anchor="w", padx=18, pady=(0, 10))
            else:
                choose_again.pack_forget()
            retry_button.config(state="normal")
            copy_details_button.config(state="normal")
            open_error_log_button.config(state="normal" if log_path else "disabled")
            window.update_idletasks()

        run_on_ui(apply)

    def retry_failed_step() -> None:
        step = str(error_state.get("step") or current_step)

        def reset_failed_steps() -> None:
            try:
                start_index = BOOTSTRAP_STEPS.index(step)
            except ValueError:
                start_index = 0
            for reset_step in BOOTSTRAP_STEPS[start_index:]:
                step_states[reset_step] = StepState.PENDING
                step_progress_values[reset_step] = 0
            show_progress_pane()
            set_detail_bar_indeterminate(False)
            detail_progress_value.set(0)
            eta_detail.set("")
            hide_launch_now_button()
            render_steps()

        run_on_ui(reset_failed_steps)
        run_on_ui(start_setup_cpu_cap)
        threading.Thread(target=lambda: run_setup_flow(step), name="setup-retry", daemon=True).start()

    def on_close_setup() -> None:
        if sensitive_install_phase["active"]:
            if not messagebox.askyesno(
                "Setup still running",
                "Package or model install is in progress. Closing now can leave a half-installed setup.\n\nClose anyway?",
            ):
                return
        terminate_active_pip()
        control.close()
        window.destroy()

    def return_to_picker():
        error_frame.pack_forget()
        task_frame.pack_forget()
        overall_bar.pack_forget()
        install_frame.pack(fill="both", expand=True)
        for button in install_button_row.winfo_children():
            button.config(state="normal")
        for step in BOOTSTRAP_STEPS:
            step_states[step] = StepState.PENDING
            step_progress_values[step] = 0
        overall_progress_value.set(0)
        selection_changed(active_backend())

    choose_again.config(command=return_to_picker)
    retry_button.config(command=retry_failed_step)
    copy_details_button.config(command=copy_error_details)
    open_error_log_button.config(command=open_error_log_file)
    window.protocol("WM_DELETE_WINDOW", on_close_setup)

    def hide_launch_now_button() -> None:
        launch_now_button.config(state="disabled")
        launch_now_button.pack_forget()

    def render_steps() -> None:
        symbol = "Ⅱ" if control.paused else spinner_frames[spinner_index % len(spinner_frames)]
        overall_progress_value.set(weighted_overall_progress(step_states, step_progress_values))
        for step, label in task_labels.items():
            state = step_states[step]
            if state == StepState.DONE:
                label.config(text=f"✓ {step}", fg="#2e7d32")
            elif state == StepState.WARNING:
                label.config(text=f"! {step}", fg="#a66a00")
            elif state == StepState.ERROR:
                label.config(text=f"× {step}", fg="#b00020")
            elif state == StepState.RUNNING:
                label.config(text=f"{symbol} {step}", fg="#1f6feb")
            else:
                label.config(text=f"○ {step}", fg="#555555")
        if control.paused:
            detail_title.config(text="Setup paused")
        elif step_states.get(current_step) == StepState.RUNNING:
            detail_title.config(text=f"{symbol} {current_step}")
        elif not final_message_active.get():
            detail_title.config(text=current_step)

    def tick_spinner() -> None:
        nonlocal spinner_index
        if not control.paused:
            spinner_index += 1
            render_steps()
        if not final_message_active.get():
            window.after(90, tick_spinner)

    def set_step(step: str, state: StepState, detail: str = "", progress: int | None = None) -> None:
        nonlocal current_step
        log_details = {"state": state.value}
        if progress is not None:
            log_details["progress_percent"] = progress
        log_install(step, detail or step, log_details)

        def apply() -> None:
            nonlocal current_step
            current_step = step
            step_states[step] = state
            diagnostic = step_diagnostics[step]
            diagnostic.state = state
            if diagnostic.start_time is None and state == StepState.RUNNING:
                diagnostic.start_time = time.time()
            if state in (StepState.DONE, StepState.WARNING, StepState.ERROR):
                diagnostic.end_time = time.time()
            if detail:
                diagnostic.detail = detail
            if state == StepState.ERROR:
                diagnostic.error = detail
            detail_title.config(text=step)
            append_details_log(f"{step}: {state.value}" + (f" - {detail}" if detail else ""))
            if detail:
                package_detail.set(detail)
                set_text(package_text, detail)
            if progress is not None:
                set_detail_bar_indeterminate(False)
                detail_progress_value.set(progress)
                step_progress_values[step] = progress
            elif state == StepState.DONE:
                step_progress_values[step] = 100
            render_steps()
            window.update_idletasks()

        run_on_ui(apply)

    def important_message(step: str, message: str) -> None:
        set_step(step, StepState.RUNNING, message, None)
        def apply_message() -> None:
            set_command_text(message)

        run_on_ui(apply_message)
        time.sleep(IMPORTANT_MESSAGE_SECONDS)
        control.checkpoint()

    def update_from_pip(event: PipProgressEvent) -> None:
        control.checkpoint()
        log_install(
            BOOTSTRAP_STEPS[3],
            event.phase,
            {
                "detail": event.detail,
                "progress_percent": event.progress_percent,
                "raw_line": event.raw_line,
            },
        )

        def apply_event() -> None:
            set_command_text(event.phase)
            if event.phase == "CPU limit":
                show_cpu_slider()
            replace_last = is_live_download_progress(event)
            append_details_log(
                event.detail if replace_last else event.raw_line or event.detail or event.phase,
                replace_last=replace_last,
            )
            if event.detail:
                package_detail.set(event.detail)
                set_text(package_text, event.detail)
                step_diagnostics[BOOTSTRAP_STEPS[3]].detail = event.detail
            step_diagnostics[BOOTSTRAP_STEPS[3]].last_output = event.raw_line or event.detail or event.phase
            tracker = pip_tracker["value"]
            progress = None
            if tracker is not None:
                progress, eta = tracker.record(event)
                eta_detail.set(eta)
                if event.phase == "Downloading package" and event.progress_percent is not None:
                    set_detail_bar_indeterminate(False)
                    detail_progress_value.set(event.progress_percent)
                    step_progress_values[BOOTSTRAP_STEPS[3]] = progress
                elif tracker.installing_started and event.progress_percent != 100:
                    set_detail_bar_indeterminate(True)
                else:
                    set_detail_bar_indeterminate(False)
                    detail_progress_value.set(progress)
                    step_progress_values[BOOTSTRAP_STEPS[3]] = progress
            elif event.phase == "Downloading package" and event.progress_percent is not None:
                set_detail_bar_indeterminate(False)
                detail_progress_value.set(event.progress_percent)
                step_progress_values[BOOTSTRAP_STEPS[3]] = event.progress_percent
            if event.progress_percent is not None and event.phase != "Downloading package":
                if event.progress_percent == 100:
                    set_detail_bar_indeterminate(False)
                    detail_progress_value.set(100)
                elif not (tracker is not None and tracker.installing_started):
                    current_progress = progress if progress is not None else detail_progress_value.get()
                    detail_progress_value.set(max(current_progress, event.progress_percent))
                step_progress_values[BOOTSTRAP_STEPS[3]] = detail_progress_value.get()
            render_steps()

        run_on_ui(apply_event)

    def update_from_model_download(event: PipProgressEvent) -> None:
        control.checkpoint()
        log_install(
            BOOTSTRAP_STEPS[4],
            event.phase,
            {
                "detail": event.detail,
                "progress_percent": event.progress_percent,
                "raw_line": event.raw_line,
            },
        )

        def apply_event() -> None:
            set_command_text(event.phase)
            append_details_log(event.raw_line or event.detail or event.phase)
            if event.detail:
                package_detail.set(event.detail)
                set_text(package_text, event.detail)
                step_diagnostics[BOOTSTRAP_STEPS[4]].detail = event.detail
            step_diagnostics[BOOTSTRAP_STEPS[4]].last_output = event.raw_line or event.detail or event.phase
            if event.progress_percent is not None:
                set_detail_bar_indeterminate(False)
                detail_progress_value.set(event.progress_percent)
                step_progress_values[BOOTSTRAP_STEPS[4]] = event.progress_percent
            else:
                set_detail_bar_indeterminate(True)
            render_steps()

        run_on_ui(apply_event)

    def finish_with_launch_countdown() -> None:
        final_message_active.set(True)
        cpu_slider.grid_remove()
        step_states[BOOTSTRAP_STEPS[-1]] = StepState.RUNNING
        log_install(BOOTSTRAP_STEPS[-1], "Launch countdown started", {"delay_seconds": IMPORTANT_MESSAGE_SECONDS})
        if not launch_now_button.winfo_ismapped():
            launch_now_button.pack(side="right")
        launch_now_button.config(state="normal")
        render_steps()

        remaining = {"seconds": IMPORTANT_MESSAGE_SECONDS}
        launched = {"value": False}

        def launch_now() -> None:
            if launched["value"]:
                return
            launched["value"] = True
            step_states[BOOTSTRAP_STEPS[-1]] = StepState.DONE
            (root / SETUP_MARKER).write_text("complete\n", encoding="utf-8")
            control.close()
            window.destroy()
            raise SystemExit(launch_gui(root))

        launch_now_button.config(command=launch_now)

        def countdown() -> None:
            if launched["value"]:
                return
            seconds = remaining["seconds"]
            detail_title.config(text="Prerequisites setup done")
            command_detail.set("")
            set_text(command_text, "")
            eta_detail.set("")
            set_detail_bar_indeterminate(False)
            detail = f"Launching in {seconds}..."
            package_detail.set(detail)
            # Three times the normal 10 pt detail text so the countdown is easy to see.
            package_text.configure(font=("Segoe UI", LAUNCH_COUNTDOWN_FONT_SIZE))
            set_text(package_text, detail)
            overall_bar.configure(style=COMPLETE_PROGRESS_STYLE)
            detail_bar.configure(style=COMPLETE_PROGRESS_STYLE)
            overall_progress_value.set(100)
            detail_progress_value.set(100)
            if seconds <= 0:
                launch_now()
                return
            remaining["seconds"] -= 1
            window.after(1000, countdown)

        countdown()

    def launch_if_ready() -> None:
        missing = missing_runtime_imports(root, runtime_required_imports())
        if missing:
            messagebox.showerror("Missing packages", "Install packages first:\n" + "\n".join(missing))
            return
        model_status = model_folder_status(root)
        if any(value == BootstrapStatus.MISSING for value in model_status.values()):
            messagebox.showwarning(
                "Models missing",
                "GUI can open, but recording cannot start until model folders contain local model files.",
            )
        finish_with_launch_countdown()

    def run_setup_flow(start_step: str = BOOTSTRAP_STEPS[0]) -> None:
        try:
            try:
                start_index = BOOTSTRAP_STEPS.index(start_step)
            except ValueError:
                start_index = 0

            if start_index <= 0:
                important_message(BOOTSTRAP_STEPS[0], f"Using Python: {sys.executable}")
                set_step(BOOTSTRAP_STEPS[0], StepState.DONE, "Python runtime ready", 100)

            if start_index <= 1:
                important_message(BOOTSTRAP_STEPS[1], f"Preparing folders under:\n{root}")
                ensure_portable_layout(root, package_root)
                set_step(BOOTSTRAP_STEPS[1], StepState.DONE, "App folders ready", 100)

            if start_index <= 3:
                if start_index <= 2:
                    important_message(BOOTSTRAP_STEPS[2], "Checking required Python packages...")
                missing = missing_runtime_imports(root, runtime_required_imports())
                if missing:
                    package_word = "package" if len(missing) == 1 else "packages"
                    set_step(BOOTSTRAP_STEPS[2], StepState.DONE, f"{len(missing)} {package_word} to install", 100)
                    set_step(BOOTSTRAP_STEPS[3], StepState.RUNNING, "Installing missing packages", 0)
                    command = subprocess.list2cmdline(pip_install_command(root, package_root))

                    def show_command() -> None:
                        set_command_text("Running command:\n" + command)
                        step_diagnostics[BOOTSTRAP_STEPS[3]].command = command

                    log_install(BOOTSTRAP_STEPS[3], "Running pip command", {"command": command})
                    run_on_ui(show_command)
                    time.sleep(IMPORTANT_MESSAGE_SECONDS)
                    control.checkpoint()
                    pip_tracker["value"] = PipInstallProgressTracker()
                    set_sensitive_install_phase(True)
                    try:
                        # Corporate HTTPS inspection: trust the Windows certificate store for pip downloads.
                        configure_download_tls(root)
                        result = run_pip_install(root, update_from_pip, package_root, control.limit, control=control)
                    finally:
                        set_sensitive_install_phase(False)
                        if not setup_cpu_cap_active() and not control.closed:
                            run_on_ui(cpu_slider.grid_remove)
                    if result.code != 0:
                        log_path = write_setup_error_log(
                            root,
                            BOOTSTRAP_STEPS[3],
                            f"pip failed with exit code {result.code}",
                            result.command,
                            result.recent_output,
                        )
                        step_diagnostics[BOOTSTRAP_STEPS[3]].command = result.command
                        recent = "\n".join(result.recent_output[-8:])
                        step_diagnostics[BOOTSTRAP_STEPS[3]].last_output = recent
                        message = f"pip failed with exit code {result.code}"
                        set_step(
                            BOOTSTRAP_STEPS[3],
                            StepState.ERROR,
                            f"{message}\nError details saved to {log_path}",
                            100,
                        )
                        show_error_card(BOOTSTRAP_STEPS[3], message, log_path, recent)
                        return
                    set_step(BOOTSTRAP_STEPS[2], StepState.DONE, "Python packages ready", 100)
                    set_step(BOOTSTRAP_STEPS[3], StepState.DONE, "Python packages installed", 100)
                else:
                    set_step(BOOTSTRAP_STEPS[2], StepState.DONE, "Python packages ready", 100)
                    set_step(BOOTSTRAP_STEPS[3], StepState.DONE, "No install needed", 100)

            if start_index <= 4:
                message = "Keeping your custom model" if custom_model else "Preparing the selected speech model"
                important_message(BOOTSTRAP_STEPS[4], message)
                set_step(BOOTSTRAP_STEPS[4], StepState.RUNNING, message, 0)
                try:
                    set_sensitive_install_phase(True)
                    downloaded = [] if custom_model else download_default_models(
                        root, update_from_model_download, checkpoint=control.checkpoint
                    )
                except SetupClosed:
                    return
                except Exception as exc:
                    log_path = write_setup_error_log(
                        root,
                        BOOTSTRAP_STEPS[4],
                        f"Model download failed: {exc}",
                        "",
                        [str(exc)],
                    )
                    message = f"Model download failed:\n{exc}"
                    set_step(
                        BOOTSTRAP_STEPS[4],
                        StepState.ERROR,
                        f"{message}\nError details saved to {log_path}",
                        step_progress_values[BOOTSTRAP_STEPS[4]],
                    )
                    show_error_card(BOOTSTRAP_STEPS[4], message, log_path, str(exc))
                    return
                finally:
                    set_sensitive_install_phase(False)
                model_detail = "Downloaded: " + ", ".join(downloaded) if downloaded else "Existing model kept"
                set_step(BOOTSTRAP_STEPS[4], StepState.DONE, model_detail, 100)

            if start_index <= 5:
                important_message(BOOTSTRAP_STEPS[5], "Checking local AI model folders...")
                models = {} if custom_model else model_folder_status(root)
                missing_models = [name for name, value in models.items() if value == BootstrapStatus.MISSING]
                if missing_models:
                    message = missing_model_setup_message(missing_models)
                    log_path = write_setup_error_log(
                        root,
                        BOOTSTRAP_STEPS[5],
                        "Required model files missing after download",
                        "",
                        missing_models,
                    )
                    set_step(
                        BOOTSTRAP_STEPS[5],
                        StepState.ERROR,
                        f"{message}\n\nError details saved to {log_path}",
                        100,
                    )
                    show_error_card(BOOTSTRAP_STEPS[5], message, log_path, "\n".join(missing_models))
                    return
                set_step(BOOTSTRAP_STEPS[5], StepState.DONE, "Model folders ready", 100)

            if start_index <= 6:
                important_message(BOOTSTRAP_STEPS[6], "Saving setup state and preparing launch...")
                if not custom_model and not config_uses_backend(root, active_backend()):
                    apply_backend_config(root / "config.json", active_backend())
                    log_install(BOOTSTRAP_STEPS[6], f"Selected {active_backend().label}")
                set_step(BOOTSTRAP_STEPS[6], StepState.DONE, "Setup complete", 100)
            run_on_ui(finish_with_launch_countdown)
        except SetupClosed:
            return
        except Exception as exc:
            if control.closed:
                return
            log_path = write_setup_error_log(root, current_step, f"Setup failed: {exc}")
            message = f"Setup failed:\n{exc}"
            window.after(0, lambda: set_step(current_step, StepState.ERROR, f"{message}\nError details saved to {log_path}", 100))
            show_error_card(current_step, message, log_path, str(exc))

    def start_flow() -> None:
        log_install("Setup", "Installing selected model", {"selection": active_backend().key if not custom_model else "custom"})
        overall_bar.pack(before=body, fill="x", padx=24, pady=(0, 20))
        task_frame.pack(before=detail_frame, side="left", fill="both", expand=False, padx=(0, 24))
        for child in install_button_row.winfo_children():
            child.config(state="disabled")
        install_frame.pack_forget()
        progress_frame.pack(fill="both", expand=True)
        details_frame.grid_remove()
        progress_frame.rowconfigure(5, weight=0)
        details_button.config(text="Show install log")
        set_text(command_text, "")
        set_text(package_text, "")
        overall_bar.configure(style=SETUP_PROGRESS_STYLE)
        detail_bar.configure(style=DETAIL_PROGRESS_STYLE)
        detail_progress_value.set(0)
        eta_detail.set("")
        set_detail_bar_indeterminate(False)
        render_steps()
        for child in button_row.winfo_children():
            if child is details_button:
                child.config(state="normal")
            else:
                child.config(state="disabled")
        start_setup_cpu_cap()
        threading.Thread(target=run_setup_flow, name="setup-flow", daemon=True).start()

    cancel_button = tk.Button(install_button_row, text="Cancel", width=14, command=on_close_setup)
    cancel_button.pack(side="right", padx=(0, 20))
    install_button = tk.Button(install_button_row, text="Install", width=14, command=start_flow)
    install_button.pack(side="right", padx=(0, 8))
    install_button_ref["value"] = install_button
    for button in (
        install_button,
        cancel_button,
        *install_button_row.winfo_children(),
        details_button,
        launch_now_button,
        retry_button,
        choose_again,
        copy_details_button,
        open_error_log_button,
    ):
        style_setup_button(button)

    set_text(command_text, command_detail.get())
    set_text(package_text, "")

    render_steps()
    tick_spinner()
    window.mainloop()
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--vulkan-worker":
        import vulkan_worker

        raise SystemExit(vulkan_worker.main())
    if len(sys.argv) > 1 and sys.argv[1] == "--decode-worker":
        # Portable (PyInstaller) build: file_transcriber starts this executable again as the audio decoder.
        import audio_decode_worker

        raise SystemExit(audio_decode_worker.main(sys.argv[2:]))
    raise SystemExit(run_bootstrap())
