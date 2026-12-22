# Optional NPU Acceleration

The NPU and CUDA strategy below is exploratory. See [current setup choices](README.md#speech-engine) for shipping engines and the [Radeon benchmark](#radeon-740m-vulkan-benchmark-22-december-2026) for the December GPU decision.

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

## Radeon 740M Vulkan benchmark (22 December 2026)

Both Whisper Large V3 Turbo and Small English completed offline transcription on the integrated Radeon 740M. This was a separate test of [whisper.cpp with Vulkan](https://github.com/ggml-org/whisper.cpp#vulkan-gpu-support). The updated launcher now offers both AMD options with automatic CPU fallback.

The [per-window timings](docs/radeon-740m-vulkan-2026-12-22.csv) compare the same 240-second audio sample on each engine. The app's CPU baseline was remeasured on the same day. Each full run processed 18 overlapping windows.

| Model | Engine | Total | Mean per window | Slowest window | Process CPU time |
|---|---|---:|---:|---:|---:|
| Turbo | Meeting Scribe CPU INT8 | 115.54 s | 6.42 s | 7.82 s | 797.66 s |
| Turbo | whisper.cpp Vulkan FP16 | 60.89 s | 3.38 s | 3.51 s | 16.39 s |
| Small English | Meeting Scribe CPU INT8 | 33.04 s | 1.84 s | 2.15 s | 250.94 s |
| Small English | whisper.cpp Vulkan FP16 | 21.62 s | 1.20 s | 1.39 s | 8.33 s |

Vulkan processed Turbo 1.90 times as fast as the app's CPU engine and Small English 1.53 times as fast. Both cleared the earlier 1.5 times performance target on this sample. Process CPU time sums user and kernel time across threads during decoding. It can exceed elapsed time and excludes GPU work. The slowest Vulkan window finished well within the 13.5-second live interval.

All 72 measured windows returned text. After lowercasing, removing punctuation and normalizing the spoken numbers two and nine, the CPU and Vulkan outputs matched on 12 of 18 Turbo windows and 16 of 18 Small English windows. Differences included clipped phrases near window edges. This compares the outputs with each other. Accuracy on real meetings, battery use, sustained temperatures and simultaneous video calls remain untested.

To isolate the GPU's effect, we repeated the first three windows of each model in whisper.cpp with the same FP16 files and the GPU disabled. Turbo averaged 3.35 s per window on Vulkan and 12.79 s on CPU (3.82× faster). Small English averaged 1.23 s on Vulkan and 2.64 s on CPU (2.14× faster). Normalized words matched on all six pairs. The six extra CPU rows in the CSV are excluded from the full-run totals.

The [integrated app checks](docs/offline_setup.md#verification-notes) covered verified downloads, saved audio, a live queue, worker failure, a timeout and damaged libraries. Fresh setup on the tested machine recommends Vulkan Turbo. The launcher downloads the MIT-licensed native package from NuGet only when selected. It ships no native GPU binaries or model weights. Test long meetings, hardware device loss, additional adapters and other driver versions before wider deployment.

### Test conditions

- Windows, Ryzen 5 PRO 8540U, 32 GB RAM, integrated Radeon 740M, AMD driver 32.0.22050.4002. Windows `vulkaninfo --summary` reported Vulkan 1.4.329. No driver changes.
- The [Whisper.net.Runtime.Vulkan 1.9.6 package](https://www.nuget.org/packages/Whisper.net.Runtime.Vulkan/1.9.6) supplied the Windows x64 native libraries. Verified the NuGet catalog SHA-512 before loading them. The downloaded package SHA-256 was `d2fcb589269d1a70ae164f1402adba977aad3504579dfb50fe993674527be11e`. The native library identified itself as `1.9.6-dev`.
- Used the same [pinned OpenAI checkpoints](app/openai_models.py) on both paths. Locally converted the verified tensor slices to the [whisper.cpp model format](https://github.com/ggml-org/whisper.cpp/blob/v1.9.6/models/convert-pt-to-ggml.py) with OpenAI's mel filters and token ranks. The app's own conversion and all five output hashes were checked separately for each CPU model.
- Used the same 240 seconds of locally synthesized English speech for every full run, with two Windows speech voices, 16 kHz mono audio, 15-second windows and 1.5 seconds of overlap. Each run used eight CPU threads, English greedy decoding, independent windows, no VAD and one untimed warm-up. Times include transcription through text output. They exclude downloads, conversion, model load, warm-up and audio capture.
- The runtime selected `Vulkan0` on AMD Radeon and placed the models there. Windows GPU Engine counters for the benchmark processes independently confirmed computation. Compute utilization averaged 95.7% for 44 Turbo samples and 81.5% for 15 Small English samples during active transcription. These are samples taken about once a second during back-to-back processing.

### Live chunk length on Radeon 740M (22 December 2026)

We replayed the same 51.29 seconds of synthesized English (two voices, 157 words, 16 kHz mono) once per setting through the warmed Vulkan Turbo model with the [live engine's filters and duplicate suppression](app/transcriber_engine.py). First text estimates include the first window plus its decoding time. They exclude model startup, microphone and GUI delays. Edits count word insertions, deletions and substitutions against the script after ignoring case and punctuation. Repeated words count as insertions.

| Chunk | Overlap | New audio per chunk | First text | Slowest full chunk decode | Word edits |
|---|---|---|---|---|---|
| 15 s (default) | 1.5 s | 13.5 s | 18.89 s | 4.02 s | 19 |
| 8 s | 1 s | 7 s | 11.34 s | 3.43 s | 25 |
| 8 s | 0.25 s | 7.75 s | 10.75 s | 2.87 s | 10 |
| 5 s | 0.75 s | 4.25 s | 8.25 s | 3.25 s | 30 |
| 5 s | 0.25 s | 4.75 s | 7.69 s | 8.09 s | 16 |

Eight seconds with 0.25 s overlap had the fewest edits on this clip. One 5 s window took 8.09 s and missed a six-word phrase. Test longer meetings with a call running before changing defaults. The [config loader](app/app_config.py) treats 5 s with 0.5 s overlap as an old preset and restores 15 s with 1.5 s overlap. All five settings above survived a config reload.

### Compatibility

The installed CTranslate2 4.8.4 wheel reported zero devices via `get_cuda_device_count()`. [CTranslate2 supports Windows ROCm builds](https://opennmt.net/CTranslate2/building_rocm_windows.html) for some AMD GPUs. [AMD's Ryzen Windows support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html) does not list the Ryzen 5 PRO 8540U or Radeon 740M. Vulkan uses a different runtime from the October DirectML test below.

## AMD Radeon GPU Spike (2026-10-28)

Historical result for DirectML only. The December Vulkan test supersedes the earlier CPU recommendation.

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
