"""Windows x64 whisper.cpp worker. One context, independent 16 kHz mono float32 windows.

The parent owns the Windows job and retries the current window on CPU if this
process fails. Only the private pipe carries audio and timestamped text.
"""
from __future__ import annotations

import ctypes as C
import json
import sys
from pathlib import Path

from offline_guard import enforce_offline
from vulkan_assets import LIBRARIES, verify_vulkan


# ABI of the pinned NuGet build, see whisper.cpp v1.9.6 include/whisper.h.
Int, Float, Bool, Ptr, Str = C.c_int, C.c_float, C.c_bool, C.c_void_p, C.c_char_p


class ContextParams(C.Structure):
    _fields_ = [
        ("use_gpu", Bool), ("flash_attn", Bool), ("gpu_device", Int),
        ("dtw_token_timestamps", Bool), ("dtw_aheads_preset", Int), ("dtw_n_top", Int),
        ("n_heads", C.c_size_t), ("heads", Ptr), ("dtw_mem_size", C.c_size_t),
    ]


class FullParams(C.Structure):
    _fields_ = [
        ("strategy", Int), ("n_threads", Int), ("n_max_text_ctx", Int), ("offset_ms", Int),
        ("duration_ms", Int), ("translate", Bool), ("no_context", Bool), ("no_timestamps", Bool),
        ("single_segment", Bool), ("print_special", Bool), ("print_progress", Bool),
        ("print_realtime", Bool), ("print_timestamps", Bool), ("token_timestamps", Bool),
        ("thold_pt", Float), ("thold_ptsum", Float), ("max_len", Int), ("split_on_word", Bool),
        ("max_tokens", Int), ("debug_mode", Bool), ("audio_ctx", Int), ("tdrz_enable", Bool),
        ("suppress_regex", Str), ("initial_prompt", Str), ("carry_initial_prompt", Bool),
        ("prompt_tokens", Ptr), ("prompt_n_tokens", Int), ("language", Str), ("detect_language", Bool),
        ("suppress_blank", Bool), ("suppress_nst", Bool), ("temperature", Float),
        ("max_initial_ts", Float), ("length_penalty", Float), ("temperature_inc", Float),
        ("entropy_thold", Float), ("logprob_thold", Float), ("no_speech_thold", Float),
        ("best_of", Int), ("beam_size", Int), ("patience", Float),
        ("callbacks_and_data", Ptr * 10), ("grammar_rules", Ptr), ("n_grammar_rules", C.c_size_t),
        ("i_start_rule", C.c_size_t), ("grammar_penalty", Float), ("vad", Bool), ("vad_model_path", Str),
        ("vad_threshold", Float), ("min_speech_ms", Int), ("min_silence_ms", Int),
        ("max_speech_s", Float), ("speech_pad_ms", Int), ("samples_overlap", Float),
    ]


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def radeon_device(base, ggml):
    count = bind(ggml, "ggml_backend_dev_count", C.c_size_t)
    get = bind(ggml, "ggml_backend_dev_get", Ptr, C.c_size_t)
    name = bind(base, "ggml_backend_dev_name", Str, Ptr)
    description = bind(base, "ggml_backend_dev_description", Str, Ptr)
    for index in range(count()):
        device = get(index)
        backend = name(device)
        adapter = description(device)
        if backend.startswith(b"Vulkan") and b"radeon" in adapter.lower():
            return int(backend[6:]), backend, adapter.decode("utf-8", "replace")
    raise RuntimeError("No AMD Radeon Vulkan device available")


class Whisper:
    def __init__(self, folder: Path, digest: str, threads: int):
        if verify_vulkan(folder, {"vulkan_sha256": digest}):
            raise RuntimeError("Vulkan files missing or changed. Reinstall GPU support in setup.")
        # Preload in dependency order. Search only System32 for external dependencies,
        # never the working directory, PATH or unverified files beside the model.
        native = folder / "vulkan"
        self.libraries = {name: C.CDLL(str(native / name), winmode=0x800) for name in LIBRARIES}
        gpu, backend, self.adapter = radeon_device(
            self.libraries["ggml-base-whisper.dll"], self.libraries["ggml-whisper.dll"]
        )
        lib = self.libraries["whisper.dll"]
        self.threads = threads
        self.params = bind(lib, "whisper_full_default_params", FullParams, Int)
        self.full = bind(lib, "whisper_full", Int, Ptr, FullParams, Ptr, Int)
        self.count = bind(lib, "whisper_full_n_segments", Int, Ptr)
        self.start = bind(lib, "whisper_full_get_segment_t0", C.c_int64, Ptr, Int)
        self.end = bind(lib, "whisper_full_get_segment_t1", C.c_int64, Ptr, Int)
        self.text = bind(lib, "whisper_full_get_segment_text", Str, Ptr, Int)
        self.no_speech = bind(lib, "whisper_full_get_segment_no_speech_prob", Float, Ptr, Int)
        self.free = bind(lib, "whisper_free", None, Ptr)
        params = bind(lib, "whisper_context_default_params", ContextParams)()
        params.use_gpu, params.gpu_device = True, gpu
        # whisper.cpp can silently select CPU. Require positive placement evidence.
        self.placed = False

        @C.CFUNCTYPE(None, Int, Str, Ptr)
        def log(level, message, data):
            if message and b"using " + backend + b" backend" in message:
                self.placed = True

        self.log = log
        bind(lib, "whisper_log_set", None, Ptr, Ptr)(log, None)
        load = bind(lib, "whisper_init_from_file_with_params", Ptr, Str, ContextParams)
        self.ctx = load(str(native / "ggml.bin").encode("utf-8"), params)
        if not self.ctx or not self.placed:
            raise RuntimeError("Whisper could not load the model on the Radeon GPU")

    def transcribe(self, audio: bytes, language: str | None) -> list:
        params = self.params(0)  # greedy
        params.no_context = True
        params.n_threads = self.threads
        params.best_of = 1
        params.print_progress = params.print_realtime = params.print_timestamps = False
        params.language = (language or "auto").encode("ascii")
        size = len(audio) // 4
        if self.full(self.ctx, params, audio, size):
            raise RuntimeError("Vulkan transcription failed")
        duration = size / 16000
        rows = []
        for i in range(self.count(self.ctx)):
            start = min(duration, max(0, self.start(self.ctx, i) / 100))
            end = min(duration, max(start, self.end(self.ctx, i) / 100))
            rows.append(dict(text=self.text(self.ctx, i).decode("utf-8", "replace"),
                             start=start, end=end, no_speech_prob=self.no_speech(self.ctx, i)))
        return rows


def send(**response):
    sys.stdout.buffer.write(json.dumps(response, allow_nan=False).encode("ascii") + b"\n")
    sys.stdout.buffer.flush()


def main() -> int:
    enforce_offline()
    C.WinDLL("kernel32").SetErrorMode(0x0001 | 0x0002)  # Avoid Windows crash dialogs.
    pipe = sys.stdin.buffer
    try:
        request = json.loads(pipe.readline(65536))  # Parent attaches the job before sending this.
        model = Whisper(Path(request["folder"]), request["digest"], request["threads"])
        send(adapter=model.adapter)
        while line := pipe.readline(4096):
            header = json.loads(line)
            size = header["bytes"]
            if size <= 0 or size % 4 or size > 16000 * 4 * 300:
                raise ValueError("Invalid audio window size")
            audio = pipe.read(size)
            if len(audio) != size:
                break
            send(segments=model.transcribe(audio, header["language"]))
        model.free(model.ctx)
        return 0
    except Exception as exc:
        send(error=str(exc) if isinstance(exc, (RuntimeError, OSError)) else type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
