# Offline and air-gapped setup

The normal installer supports direct OpenAI model downloads on Windows 11. If neither OpenAI nor Hugging Face is permitted on the destination, prepare a verified model on an approved connected Windows PC. Keep meeting recordings and transcripts off the transfer media.

## 1. Python

Use 64-bit Python 3.13 from the company software portal. The `.pyw` launcher needs it to start.

## 2. Build a wheelhouse on an internet-connected machine

Use the same Windows architecture and Python version as the laptop.

Download exactly the wheels in the hash lock. Add `-r .\resources\requirements-openvino.lock.txt` on Intel GPU laptops.

```bat
mkdir wheelhouse
py -3.13 -m pip download --require-hashes --only-binary=:all: --no-deps ^
  -r .\resources\requirements.lock.txt -d wheelhouse
```

Copy the wheelhouse to a directory on the laptop whose full path contains no spaces. The example uses `C:\wheelhouse`. After transferring the model in step 3, run the following in Command Prompt from the folder containing the launcher. Setup will install from the wheelhouse, verify the locked hashes and record the Python version for later launches.

```bat
set "PIP_NO_INDEX=1"
set "PIP_FIND_LINKS=C:\wheelhouse"
py -3.13 -I "Open Offline Meeting Transcriber.pyw" --setup
```

The launcher defaults to `%LOCALAPPDATA%\OfflineMeetingTranscriber`. For an explicit installation inside OneDrive, append `--install-root "C:\path\to\your\installation"` to the launch command. Setup puts packages in `%LOCALAPPDATA%\OfflineMeetingTranscriberRuntimeV2\site-packages` and ignores packages in the old OneDrive and local runtime directories.

For OneDrive installs only, setup also appends `V2` to the final folder name set by `LOCAL_WHISPER_RUNTIME_ROOT` or `LOCAL_WHISPER_RUNTIME_APP_FOLDER_NAME`. For example, `C:\Private\Runtime` becomes `C:\Private\RuntimeV2`. Use a private location outside OneDrive and leave any earlier packages in place.

## 3. Download the speech model on an internet-connected machine

### CPU model sources

If Hugging Face is blocked, open `Open Offline Meeting Transcriber.pyw`, select **Whisper Large V3 Turbo** or **Whisper Small English** from OpenAI, then click **Install**. Setup uses the [official checkpoint URLs and SHA-256 values](https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py). A denied host can be changed with **Choose another model**. Setup never changes the source automatically.

For an offline transfer, install with the same launcher on an approved connected PC. Copy the selected directory including `MODEL_SOURCE.json` to the same relative location under `OfflineMeetingTranscriber` on the destination. No raw `.pt` file or external converter is needed.

### AMD Radeon with Vulkan

Choose an **AMD GPU** entry on a connected Windows x64 Radeon machine. Setup uses the same OpenAI checkpoint as the CPU entry plus [Whisper.net.Runtime.Vulkan 1.9.6](https://www.nuget.org/packages/Whisper.net.Runtime.Vulkan/1.9.6) from `api.nuget.org`. For offline transfer, include the entire corresponding OpenAI directory below. Keep the CPU files and the `vulkan` subfolder with its five DLLs and `ggml.bin`. Only transfer native libraries when allowed. If the destination already has a working CPU model, use [the setup switch](../README.md#upgrading-an-existing-install) to select the GPU entry.

If the Vulkan files fail verification at runtime, Meeting Scribe uses its verified CPU copy. Reopen setup to replace missing or damaged GPU files. The CPU option requires no NuGet access. The GPU option requires a Radeon adapter and the Windows Vulkan loader to appear in the picker. Setup leaves drivers unchanged.

| Selection | Relative directory | Expected source |
|---|---|---|
| Whisper Large V3 Turbo | `models\openai-turbo` | `openai/whisper-large-v3-turbo` |
| Whisper Small English | `models\openai-small-en` | `openai/whisper-small.en` |
| Distil Large V3.5 | `models\faster-whisper` | `distil-whisper/distil-large-v3.5-ct2` |
| OpenVINO Turbo INT8 | `models\openvino-whisper` | `OpenVINO/whisper-large-v3-turbo-int8-ov` |

Open the launcher. Select the installed option and click **Install**. Setup reuses matching files and checks dependencies. Managed folders are verified against the [model manifest](../resources/model_manifest.json) on every fresh load. A custom path under **Advanced** skips this protection.

### Manual Distil transfer through an approved source

Download the commit pinned in `resources\model_manifest.json`:

```bat
py -3.13 -m pip install huggingface_hub
hf download distil-whisper/distil-large-v3.5-ct2 ^
  --revision 9793ccc07920e0f830e1dba0343efcdf0ef8c903 ^
  --local-dir faster-whisper ^
  --include "model.bin" "config.json" "tokenizer.json" "vocabulary.json" "preprocessor_config.json"
```

Copy the `faster-whisper` folder to the laptop:

```text
%LOCALAPPDATA%\OfflineMeetingTranscriber\models\faster-whisper
```

Copy only the five files listed above. The managed Distil model requires `vocabulary.json` and rejects an extra `vocabulary.txt`.

Add a `MODEL_SOURCE.json` file so setup does not offer to download the model again:

```json
{
  "repo_id": "distil-whisper/distil-large-v3.5-ct2"
}
```

On the next launch, setup checks every file against the SHA-256 values in `resources\model_manifest.json`, once. If they match, it adds the pinned `revision` to `MODEL_SOURCE.json`. If any file differs, setup offers to download the approved model again.

## 4. Microphone check

```bat
py -3.13 -c "import sounddevice as sd; print(sd.query_devices())"
```

Windows must allow desktop apps to use the microphone:

```text
Settings > Privacy & security > Microphone
Microphone access: On
Let desktop apps access your microphone: On
```

## 5. Other models

Any CTranslate2 faster-whisper model folder works. Set its path under **Advanced > Model folder** in the recording window, or as `whisper_model_dir` in `config.json`. Setup never replaces a custom model folder.

- Lower latency: `Systran/faster-whisper-small.en` (the previous default, less accurate).
- Multilingual meetings: a large-v3-turbo CTranslate2 conversion. Also set `"language": null` in `config.json`.

## Verification notes

Verified 22 December 2026 on Windows, Ryzen 5 PRO 8540U, 12 logical processors, 32 GB RAM and Radeon 740M graphics. Fresh setup recommended **Whisper Large V3 Turbo · AMD GPU**. These thresholds are guidelines. A driver can still refuse GPU work.

- The rebuilt launcher installed both AMD options in an isolated folder. The installer downloaded the pinned NuGet package, converted the verified OpenAI checkpoints and reused the installations offline. Regeneration left the CPU hashes unchanged. The [separate benchmark](../optional%20npu%20acceleration.md#radeon-740m-vulkan-benchmark-22-december-2026) compares the engines.
- Both models used Vulkan for synthetic English speech and a 32-second saved WAV. Terminating each worker forced CPU recovery on the pending audio. A damaged test DLL was rejected before loading, and a deliberately short timeout triggered successful CPU transcription. An offscreen `pythonw.exe` GUI test fed synthetic windows into the live queue and confirmed the header changed from AMD GPU to CPU fallback. Long video calls, real driver loss and other Radeon models still need testing.

- Both [official OpenAI checkpoints](https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py) downloaded successfully and matched their published SHA-256 values. Repeated local conversions reproduced all five installed hashes per model. The first 15 seconds of synthesized English speech produced the same wording as the original Whisper implementation on both models.
- For 240 seconds of locally synthesized speech, 18 windows of up to 15 seconds each with 1.5 seconds of overlap, CPU INT8, eight threads and beam size 1, Turbo took 123.9 seconds in total (6.88 seconds mean, 10.21 maximum). Small English took 35.7 seconds (1.98 mean, 2.36 maximum). Times exclude conversion, startup and warm-up.
- Tested the packaged launcher in an isolated directory, offline model reuse, transcription of a WAV file with both models and recovery from a simulated HTTP 403 in the picker. Simulated audio devices exercised microphone, system audio and mixed capture with Turbo. No meeting recording was used.
- The packaged picker detected the local Radeon and Vulkan loader. Both a fresh setup and a simulated verified CPU installation preselected **Whisper Large V3 Turbo · AMD GPU** with one **Recommended** badge. The existing CPU option stayed marked **Installed**. Cancelling preserved the configuration and a normal launch kept the CPU choice.
- The [setup CPU slider](../app/setup_speed.py) was checked in the extracted launcher. Windows Job Object queries confirmed 25%, 50% and 75% hard caps, disabled rate control at Ultra and successful return to 25% on the same job. The slider and log controls fit at 740 × 565 and 930 × 700. The animation runs during setup and can be paused independently of the CPU limit.
- On 22 December 2026, a synthetic load test used the extracted slider and controller, 11 compression threads and a child using the pip pause helper in the same Windows job. Dragging from Light through Medium, High and Ultra measured 26.6%, 49.5%, 75.6% and 94.9% of total CPU. Dragging back through High, Medium and Light measured 69.9%, 49.5% and 25.1%. Pausing measured 0.2%, then resuming at Medium measured 49.3%. Each sample used combined process CPU time divided by wall time and 12 logical processors over 2.2–3.0 seconds. Short samples can differ from the [Windows CPU cycle limit](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information). Actual downloads may use much less.
- The pause icon, Space on the focused slider and dragging left past Light all pause setup at the next safe point. **M** toggles only the animation. The [pip helper](../app/setup_pip.py) pauses the package installer separately so the setup window stays responsive. File replacement and rollback finish together. A long pause can outlast the server connection. Use **Retry this step** if the connection expires.
- On 22 December 2026 the extracted launcher paused and resumed a local wheel install and a simulated model transfer in the same session. The transfer held at four blocks until resume and the launch callback ran once. A separate test verified that the OpenAI download loop reused its simulated stream. Long pauses on live servers remain untested.
- On 22 December 2026, a second launcher test exercised the pause icon during a local wheel install, then the icon and Space during a simulated download. The counters stayed at four and eleven blocks respectively until resume. The previously installed launcher still had the animation-only icon. Updating the local portable copy and verifying all 30 embedded files preserved the existing configuration, models and transcripts. The installed icon blocked and resumed a worker. To update another copy, replace its launcher too.
- All 341 tests passed on Python 3.13.1 using the private runtime dependencies.
- Physical capture, Intel GPU performance with this release, a frozen EXE and corporate deployment remain unverified. Check these on the intended hardware before wider distribution. A successful network request does not establish organizational approval.

## Rebuilding the conversion resources

Only release maintainers need this step. Do not put checkpoints, conversion output or tool environments in the repository.

1. Prepare both verified `.pt` files in a local working directory. Use the file names and digests in [the OpenAI downloader](../app/openai_models.py). Check those pins against the upstream release.
2. Use Python 3.13 with the app's locked packages and a separate development environment containing PyTorch 2.16.0, tiktoken 0.14.0 and [openai-whisper 20250625](https://pypi.org/project/openai-whisper/20250625/). The release archive SHA-256 is `37a91a3921809d9f44748ffc73c0a55c9f366c85a3ef5c2ae0cc09540432eb96`. Retain its MIT license. Run `python packaging\lock_openai_models.py C:\path\to\checkpoints --recipes-only` from the repository in the development environment.
3. The tool uses [PyTorch checkpoint metadata](https://docs.pytorch.org/docs/main/notes/serialization.html) to record tensor offsets, shapes and strides. Each compressed `.zlib` file contains these metadata, decoder settings and a tokenizer built from OpenAI's byte ranks. It contains no model weights.
4. The bundled `resources\mel_filters.npz` comes from `whisper/assets/mel_filters.npz` in the same verified OpenAI release. In the app's locked Windows runtime run `python packaging\lock_openai_models.py C:\path\to\checkpoints --lock-only`. Review the CPU and Vulkan hashes. Check that a second conversion gives identical hashes and compare sample output with the upstream model. When changing the NuGet version, verify the catalog checksum, update the archive and individual DLL pins in `app\vulkan_assets.py`, and review the native ABI against `include/whisper.h` before running hardware tests.
5. Regenerate the launcher with `py -3.13 packaging\build_standalone_pyw.py` and run the tests documented in the [README](../README.md#development). The Hugging Face lock generator maintains its own model entries separately.
