# Optional NPU Acceleration

## Summary

Newer HP laptops with NPUs may accelerate transcription, but not through the current app stack.

Current app:

- `faster-whisper` + CTranslate2
- CPU path works now
- CUDA path is possible for NVIDIA GPUs
- Intel/Qualcomm NPU path is not supported by this backend

For Intel Core Ultra HP laptops:

- NPU can be used through OpenVINO.
- OpenVINO supports Intel Core Ultra NPU devices.
- OpenVINO release notes mention Whisper pipeline support on NPU.
- App needs a separate OpenVINO backend and OpenVINO-compatible model.

## Constraints

- CTranslate2 model folders cannot run directly on NPU.
- OpenVINO path needs separate packages such as `openvino` and possibly `openvino-genai`.
- OpenVINO path needs separate model export/download.
- NPU is not guaranteed faster for short realtime chunks.
- NPU may still help by reducing CPU load and power use.
- Benchmark must decide final backend.

## Backend Strategy

Always install and keep CPU backend as baseline.

Install-time detection:

1. Detect NVIDIA CUDA.
2. If CUDA available, probe `faster-whisper` with `device="cuda"` and `compute_type="int8_float16"` or `float16`.
3. Detect Intel NPU through `openvino.Core().available_devices` containing `NPU`.
4. If NPU available, download/export OpenVINO Whisper model.
5. Run a 10-20 second benchmark on available backends.
6. Save fastest stable backend.

Saved config options:

- `backend: faster_whisper_cpu`
- `backend: faster_whisper_cuda`
- `backend: openvino_npu`

## Install-Time Probe Plan

CPU:

- Always available.
- Current default.
- Use `faster-whisper` with `device="cpu"` and `compute_type="int8"`.

NVIDIA CUDA:

- Probe CTranslate2 CUDA device count.
- Attempt model load with CUDA.
- Attempt one small transcription benchmark.
- Fall back to CPU on any failure.

Intel NPU:

- Import OpenVINO.
- Check `openvino.Core().available_devices`.
- Require `NPU` in available devices.
- Verify compatible OpenVINO Whisper model exists.
- Attempt one small transcription benchmark.
- Fall back to CPU on any failure.

Qualcomm NPU:

- Separate path from Intel NPU.
- Likely ONNX Runtime QNN Execution Provider.
- Do not mix with Intel OpenVINO plan.
- Treat as future backend after Intel/NVIDIA paths are stable.

## Benchmark Plan

Use same local audio sample across backends.

Measure:

- model load success
- first transcription latency
- steady-state transcription latency
- realtime factor
- memory use where easy to read
- error/fallback reason

Decision:

- Prefer backend that stays below realtime for current chunk settings.
- Prefer CPU if NPU is unstable or only marginally faster.
- Record chosen backend and benchmark result in install log.

## UI Plan

Installer:

- Show detected acceleration:
  - `CPU`
  - `NVIDIA CUDA`
  - `Intel NPU`
- Show benchmark status.
- Show chosen backend.
- If Intel NPU exists but not selected, show reason.

Main app:

- Show `Acceleration: CPU`, `Acceleration: NVIDIA CUDA`, or `Acceleration: Intel NPU`.
- Keep backend read-only unless manual override is added later.

## Implementation Notes

- Keep current CPU backend as fallback.
- Add backend abstraction before adding OpenVINO code.
- Do not break offline/local runtime.
- Do not require admin rights.
- Do not require user to install drivers manually during setup.
- If required runtime is missing, log clear reason and use CPU.

## Radeon 740M follow-up (22 December 2026)

Keep Turbo on CPU for this machine. Windows `vulkaninfo --summary` enumerated the integrated Radeon with Vulkan 1.4.329. The installed CTranslate2 4.8.4 wheel reported zero devices via `get_cuda_device_count()`. [CTranslate2 supports Windows ROCm builds](https://opennmt.net/CTranslate2/building_rocm_windows.html) for some AMD GPUs. [AMD's Ryzen Windows support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html) does not list the Ryzen 5 PRO 8540U or Radeon 740M. This updates the broader CTranslate2 statement in the October notes below.

The [CPU Turbo benchmark](docs/offline_setup.md#verification-notes) kept up with the live interval. The October DirectML measurements for Tiny and Small timed the encoder only. No complete GPU speed comparison is available. [whisper.cpp with Vulkan](https://github.com/ggml-org/whisper.cpp#vulkan-gpu-support) is a separate engine and remains untested here.

## AMD Radeon GPU Spike (2026-10-28)

Result: not shipped. AMD laptops stay on the CPU model.

Machine: Ryzen 5 PRO 8540U with Radeon 740M (RDNA3 integrated GPU, 4 compute units, 512 MB dedicated memory), Python 3.13.

Options ruled out before testing:

- OpenVINO GPU is Intel-only. CTranslate2 has no AMD GPU support on Windows.
- whisper.cpp Vulkan: the `pywhispercpp` PyPI wheels are CPU-only, and whisper.cpp releases ship no Windows Vulkan binary. Both would break the hash-locked, binary-only wheel rule.
- `onnxruntime-genai`: only unofficial Whisper models are available.

Tested: `onnxruntime-directml==1.24.4` with `onnx-community/whisper-large-v3-turbo` (rev `360ebcde`), using a custom greedy decoder.

| Run | Result |
| --- | --- |
| turbo encoder fp16 / q4f16 on DirectML (graph optimizations all, basic and none) | GPU hang (`887A0006`) on the first run. The process loses the device |
| whisper-tiny encoder fp16 on DirectML | 0.11 s per 30 s window, so DirectML itself works |
| whisper-small encoder fp16 on DirectML | 0.72 s per 30 s window |
| CPU baseline: distil-large-v3.5 int8, 8 s chunks, 240 s of LibriVox speech | 5.6 s per chunk, RTF 0.71 |

Extrapolating from small to the large-v3-sized encoder (about 7x the parameters) gives roughly 5 s of GPU time per chunk for the encoder alone, before decoding. That is no faster than the CPU, well short of the 1.5x gate, and the model hangs the GPU anyway. Whisper-small would fit, but it is much less accurate than the current CPU model.

Revisit if: a DirectML/WinML runtime runs the turbo encoder without hanging, the target AMD laptops have bigger GPUs (Radeon 780M/890M, 12-16 compute units), or an official hash-lockable Vulkan whisper.cpp wheel appears.

## Sources

- OpenVINO NPU device support: https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html
- OpenVINO NPU detection via `available_devices`: https://docs.openvino.ai/2024/notebooks/hello-npu-with-output.html
- OpenVINO release notes mention Whisper on NPU: https://docs.openvino.ai/releasenotes
- Qualcomm NPU path: https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html
