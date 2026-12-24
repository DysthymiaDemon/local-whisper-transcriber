# Meeting Scribe

Meeting Scribe is a Windows desktop app that transcribes meetings on your own laptop. It can record a meeting live from the microphone, the system audio, or both, and it can transcribe a meeting recording you already have.

It is built for managed corporate Windows 11 laptops:

- Setup uses the internet for Python packages, the selected speech model and the optional AMD Vulkan runtime.
- After setup, the app makes no network connections of its own and blocks network calls from its Python code. Audio, transcripts and models stay on the laptop, unless you choose files on a network share. Native libraries are outside that block; see [Network policy](#network-policy).
- Everything you launch is plain Python (`.pyw`). The app does not need `.cmd`, `.bat` or PowerShell scripts, which managed laptops usually block.
- No admin rights are needed.

## Quick start

You need Python 3.13 (64-bit). On a managed laptop, install it from the company software portal.

1. Copy `Open Offline Meeting Transcriber.pyw` to a private folder that only you or IT can modify. If you received the file from someone else, [check the launcher](#checking-the-launcher) before opening it.
2. Double-click it. The launcher starts Python in isolated mode and installs under `%LOCALAPPDATA%\OfflineMeetingTranscriber`. For older installations, see [Upgrading an existing install](#upgrading-an-existing-install).
3. Review **Choose a speech model**. Setup checks this PC locally and preselects a **Recommended** model. You can select another compatible option. If Hugging Face is blocked, select **Whisper Large V3 Turbo** or **Whisper Small English** from **OpenAI**.
4. Click **Install**. Setup downloads the required packages and selected model, then converts OpenAI models locally. The CPU slider starts at **Light** (25%). Drag it to **Medium** (50%), **High** (75%) or **Ultra** (100%). Ultra removes the setup limit. Actual CPU use depends on the work in progress.
5. Wait for Meeting Scribe to open. Future launches reuse the verified model offline. If a host denies access, click **Choose another model**, select an allowed source and click **Install** again. **Retry this step** repeats the same download.

**Click Ⅱ, press Space with the slider focused, or drag all the way left past Light to pause setup.** Click **▶** or press **Space** to resume at the previous speed. Drag right to choose a different speed. Setup pauses at the next safe point. A file operation already underway may finish first. If a server closes the connection during a long pause, use **Retry this step**.

The arrow keys change levels. **Home** or **↺** returns to Light, and **End** selects Ultra. Press **M** with the slider focused to toggle only the animation. Windows may allow a limit only during package installation. The slider appears while a limit can be adjusted and has no effect on transcription.

## Using the app

The home screen has three buttons:

- **Record and Transcribe This Meeting** opens the recording window and starts the speech model. The traffic light at the top of **Controls** goes from red to yellow to green, and **Record** flashes when the model is ready. Choose the capture mode and microphone, then click **Record**. Text appears as the meeting goes on. **Pause** pauses capture. **Stop** transcribes the audio still queued and saves the transcript. If that catch-up takes more than 60 seconds, Stop saves what it has and the log says how much audio was not transcribed. **Copy** copies the transcript to the clipboard. Clicking the green light unloads the model to free memory.
- **Transcribe Existing Meeting** asks for a recording (`.mp4`, `.m4a`, `.mp3`, `.wav`, `.webm`, `.mkv`, `.mov`, `.aac` or `.wma`) and where to save the text. The recording is decoded locally and never changed. **Stop** saves what has been transcribed so far.
- **Close This App** closes Meeting Scribe. If a transcription is running, it finishes safely first.

Live meetings get a timestamped transcript. When a suggested name is taken, the app adds a number for both live and saved meetings. On Windows, confirm replacement only if you want to keep the existing access permissions. Choose a new name for a private meeting.

```text
OfflineMeetingTranscriber\transcripts\meeting_transcript_2026-10-12_093015.txt
```

Transcript lines look like this:

```text
[00:00:12] Hello team.
[00:00:18] Let's start with actions.
```

### Capture modes

- **Microphone** uses your saved selection or the Windows WASAPI default microphone when available.
- **System audio (loopback)**: what the laptop plays, for example the other people in a Teams call. This needs a WASAPI output device. With **Output** set to **All outputs**, the default, it records every playback device at once (headset, earphones and speakers), so it hears the meeting whichever device the meeting app uses. A headset plugged in or switched on mid-meeting is picked up within about 2 seconds. To record only one device, choose it under **Output**.
- **Mixed**: microphone and system audio together.

Mixed capture stops if either source fails unless you enable **Allow mixed fallback to single source**. In `config.json`, use a JSON boolean for `allow_mixed_fallback`. Only `true` enables fallback.

The selector distinguishes outputs with identical names by their Windows endpoint IDs. If your saved output is unavailable or was saved as a numeric index by an older version, select it again before recording. Pausing discards pending system audio and resuming starts fresh capture on the same endpoints.

### Advanced settings

The **Advanced** section in the recording window holds the model folder and the transcript file name. Most people never need to change them.

## Speech engine

Setup shows the processor, logical thread count, installed RAM and detected graphics adapters. Hardware checks use Windows APIs and the registry. The recommendation uses these guidelines, in order.

| Model | Suggested when | Engine | Model download | Installed model |
|---|---|---|---|---|
| Existing verified model | Compatible and already available, except for the Radeon upgrade below | As installed | None | Unchanged |
| OpenVINO Turbo INT8 | Intel Iris Xe or Arc detected | Intel GPU | Hugging Face, 828 MB | 828 MB |
| Whisper Large V3 Turbo · AMD GPU | Radeon, Windows Vulkan loader and at least 16 GB RAM | Vulkan FP16 with CPU fallback | OpenAI + NuGet, 1.66 GB | 2.49 GB |
| Whisper Small English · AMD GPU | Radeon, Windows Vulkan loader and 8 to 15 GB RAM | Vulkan FP16 with CPU fallback | OpenAI + NuGet, 523 MB | 780 MB |
| Whisper Large V3 Turbo | Known CPU, at least 8 logical threads and 16 GB RAM | CPU | OpenAI, 1.62 GB | 817 MB |
| Whisper Small English | Lower or unknown CPU specifications | CPU | OpenAI, 484 MB | 247 MB |
| Distil Large V3.5 | Manual choice for English | CPU | Hugging Face, 1.52 GB | 1.52 GB |

OpenAI direct downloads come from [OpenAI's Whisper model list](https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py). Both CPU downloads run through the existing faster-whisper engine with INT8 inference. The Python packages include Hugging Face client libraries because faster-whisper depends on them. Choosing either OpenAI model makes no model requests to Hugging Face.

The new options default to English. Turbo also supports multilingual transcription with `"language": null`. Small English and Distil are English only. Keep about 3.6 GB free for a new Turbo setup or 2 GB for Small English, including temporary files. Choose only a source permitted on your network.

### AMD Radeon

On a Radeon PC with Vulkan and at least 8 GB of RAM, setup recommends an AMD GPU option even if a CPU model is already installed. The CPU option stays selectable and marked **Installed**. Opening the app normally keeps your current model. To switch, [reopen setup](#upgrading-an-existing-install) and click **Install**.

Choose **Whisper Large V3 Turbo · AMD GPU** for multilingual meetings or **Whisper Small English · AMD GPU** for faster English transcription. Allow 6 GB or 2.5 GB of free space respectively during setup. Both use one OpenAI checkpoint to prepare two local models. Setup also fetches the [Whisper.net Vulkan runtime](https://www.nuget.org/packages/Whisper.net.Runtime.Vulkan/1.9.6) from NuGet. If NuGet is blocked, choose an OpenAI CPU option. Neither path requires Hugging Face model access.

Each active AMD model needs temporary space on the drive containing `%LOCALAPPDATA%` for a private copy of the GPU files. Allow about 1.7 GB for Turbo or 550 MB for Small English. The app verifies and loads this copy, then removes it when the worker stops.

The session header shows **AMD GPU (Vulkan)** after the model loads on the Radeon. If the GPU cannot start, stops responding or fails during transcription, the app switches to **CPU (fallback)** and retries the current audio locally. Stop and restart the model to try Vulkan again. For missing or changed GPU files, reopen setup and reinstall the AMD option. Set `LOCAL_WHISPER_FORCE_CPU=1` before launching to skip Vulkan.

On a Ryzen 5 PRO 8540U with 32 GB RAM and a Radeon 740M, four minutes of synthetic English speech took 60.9 seconds on Vulkan and 115.5 seconds on CPU with Turbo. Small English took 21.6 and 33.0 seconds respectively. See the [benchmark and limitations](optional%20npu%20acceleration.md#radeon-740m-vulkan-benchmark-22-december-2026) and [app verification notes](docs/offline_setup.md#verification-notes). Other Radeon devices and long video calls remain untested.

### Intel graphics

Results on the target i5-1345U laptop with the 15-minute Security Data Platform recording:

| | Intel GPU (large-v3-turbo) | CPU (distil-large-v3.5) |
|---|---|---|
| Whole recording | 107 s | 346 s |
| Live chunk | about 2.5 s per 8 s chunk | about 9 s per 15 s chunk |
| Live chunk size | 8 s with 1 s overlap | 15 s with 1.5 s overlap |
| Text delay while recording | about 10 to 11 s | about 15 to 25 s |

The GPU engine was also more accurate on that meeting, with better punctuation and names. It leaves the CPU free for Teams.

Whisper pads every chunk to 30 seconds, so a chunk costs about the same whatever its length. That is why the CPU engine needs longer chunks to keep up.

### Start-up

The speech model is not loaded when the app opens. It starts when you open the recording window, pick a recording to transcribe, or click the red **Start Model** light. Before loading, the app checks every model file against the approved SHA-256 digests, which adds about 1 to 1.5 seconds. If you click **Record** before the light is green, audio is kept and transcribed once the model is ready.

The first start on an Intel GPU compiles the model, which takes about 30 seconds. For managed models, the app keeps a private cache under `%LOCALAPPDATA%` for each model revision, device and OpenVINO runtime version. It skips persistent caching for custom models and when the private location is unavailable. You can leave old `.ov_cache` folders in place. The app ignores them.

If the GPU driver fails, the OpenVINO engine runs the same model on the CPU, and the home screen says so.

To force the CPU engine on an Intel laptop, set the environment variable `LOCAL_WHISPER_FORCE_CPU=1` before setup.

### Required model files

Setup checks that the model folder is complete. The app never loads a partial folder, because faster-whisper would otherwise download a missing tokenizer from the internet.

- **CPU model:** `model.bin`, `config.json`, `tokenizer.json`, and `vocabulary.json` or `vocabulary.txt`. Models with 128 mel bins, such as distil-large-v3.5, also need `preprocessor_config.json`; setup always downloads it.
- **Intel GPU** uses the OpenVINO encoder, decoder, tokenizer and detokenizer `.xml` and `.bin` files.
- **AMD GPU** uses a `vulkan` subfolder with `ggml.bin` and five verified libraries alongside the complete CPU model.

### Upgrading an existing install

Previous versions installed beside the launcher. The updated launcher leaves that folder and its transcripts in place. By default, it starts a separate installation under `%LOCALAPPDATA%\OfflineMeetingTranscriber`. To reuse a previous installation that only you or IT can modify, pass its full path on each launch. For example, run the following from the folder containing the old installation.

```bat
py -3.13 -I "Open Offline Meeting Transcriber.pyw" --install-root "%CD%\OfflineMeetingTranscriber"
```

For a shared or untrusted folder, use the new default and follow the [offline model transfer instructions](docs/offline_setup.md#cpu-model-sources) if needed. Keep the previous runtime and executable files out of the new installation.

An existing installation keeps its selected model. If you installed inside OneDrive, the first launch after this update requires a one-time reinstall of Python packages. Setup leaves the old packages in place and ignores them, including packages previously moved out of OneDrive. For disconnected machines, use the [offline wheelhouse instructions](docs/offline_setup.md#2-build-a-wheelhouse-on-an-internet-connected-machine).

The picker opens if a download is incomplete, model metadata is unreadable or an extra vocabulary file prevents loading. Reopen the launcher if the app reports changed model files. If two managed model folders point to the same location, separate them or choose a different model.

To change models, close the app. Open Command Prompt in the folder containing the updated launcher and run the following command.

```bat
py -3.13 -I "Open Offline Meeting Transcriber.pyw" --setup
```

Select a model and click **Install**. Setup verifies the replacement before saving the selection. It preserves capture preferences, transcript location and custom model paths. AMD and CPU options for the same OpenAI model share a folder. Enabling AMD from a CPU-only installation requires downloading the original checkpoint again. Switching back to CPU reuses the installed fallback.

## Network policy

| Phase | Network use |
|---|---|
| Setup, after you click **Install** | `pip` downloads the exact wheels listed in `resources\requirements.lock.txt`, plus `resources\requirements-openvino.lock.txt` on Intel GPU laptops. OpenAI models download via HTTPS from `openaipublic.azureedge.net`. AMD GPU choices also use `api.nuget.org` for the Vulkan runtime. Distil and OpenVINO use pinned Hugging Face commits without a login token. Only the chosen model is requested. |
| Setup window open, before **Install** | None. |
| Running the app | None from the app. Python network calls are blocked. Native libraries and network-share paths are outside that block (see the limits below). |

How the app stays offline after setup:

- It forces `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `HF_DATASETS_OFFLINE` and `HF_HUB_DISABLE_TELEMETRY` to `1`, even if they are set differently on the laptop.
- It loads models with `local_files_only=True` and only from a complete local folder.
- It blocks Python network connections to anything other than this laptop (loopback). An attempt fails with "Network access is disabled after setup".

- It decodes saved recordings in a separate process that cannot start other programs and is capped at 2 GB of memory. If Windows cannot apply those limits, the recording stays closed. The decoder gives FFmpeg one read-only handle, limits the supported formats and denies requests to open other files or streams.

Limits:

- Files on a network share (`\\server\share` or a mapped network drive) are still allowed. Windows reads them through file sharing, which is outside the app's Python network block.
- The decoder process runs as you and can read your files. It is limited, not sandboxed.

The Python block cannot stop code in native libraries. If IT wants an operating-system guarantee, an outbound Windows Firewall rule for `pythonw.exe` can block everything after setup.

### What setup and the app check

For AMD, setup verifies the NuGet package SHA-256 before extracting only the five named x64 libraries. The [GPU worker](app/vulkan_worker.py) checks [each library hash](app/vulkan_assets.py) and the GPU model hash again before loading. Custom folders cannot supply native libraries to this worker.

- **Packages:** every package, including dependencies, is pinned to one version and one SHA-256 hash in the `.lock.txt` files. pip installs with `--require-hashes --only-binary=:all: --no-deps`, so it refuses a changed file, anything built from source, and any package not in the lock. OpenVINO's telemetry package (`openvino-telemetry`) is deliberately left out. Only OpenVINO's model converter uses it, and this app never runs the converter. Setup also deletes it from older installs.
- **Models** use `resources\model_manifest.json`. For OpenAI, setup checks the checkpoint length and SHA-256, verifies the packaged conversion data, then reads only the specified numeric tensor slices. It never deserializes the checkpoint pickle. The tokenizer and conversion data ship with the launcher, including [OpenAI's license](resources/OpenAI-Whisper-LICENSE.txt). Setup checks the converted files against independently recorded hashes before activating them. For Hugging Face, it checks files from the pinned revision. All four managed folders are checked on every fresh load, including their `MODEL_SOURCE.json` marker. The folder determines the approved model.
- **Model selection** checks that the chosen engine can use the managed model and that the manifest covers the files it needs. Setup copies only approved model files, then generates its own guide and marker. Custom folders under **Advanced** load unchecked and the log identifies them. Windows folder permissions protect installed packages and the private compiled cache.
- **Transcript text** goes only to the window, the transcript file and, when you click Copy, the clipboard. It is not printed to a console or written to `error_log.txt`.

### Checking the launcher

The launcher's checksum changes with every release:

`Open Offline Meeting Transcriber.pyw` SHA-256: `860b4cf363ccc375646330733895930bbb35bb9be8ad81f0e3ef1193a58ea7c6`

To check a copy, run this in a terminal in its folder, and compare the result with the line above as published in this repository:

```text
certutil -hashfile "Open Offline Meeting Transcriber.pyw" SHA256
```

The launcher also checks its own embedded files. That check only catches damage, not a deliberately replaced launcher, so get the file from the repository or another channel your IT team approves.

### Corporate HTTPS inspection

Setup trusts the Windows certificate store through `truststore`. If downloads still fail with `CERTIFICATE_VERIFY_FAILED`, IT can place `company-ca.pem`, `corporate-ca.pem` or `ca-bundle.pem` in the installation folder, or set `LOCAL_WHISPER_CA_BUNDLE`.

## Windows deployment policy

IT can set the following optional DWORD values under the 64-bit machine key `HKEY_LOCAL_MACHINE\SOFTWARE\Policies\MeetingScribe`. Set a value to `1` to enable it. Missing values and `0` keep the default behavior. Restart Meeting Scribe after changes. Invalid values or unreadable policy stop startup. These settings are separate from the user's `config.json`.

| Value | Effect when enabled |
|---|---|
| `RequireManagedModels` | Setup offers the approved picker if a custom folder was configured. The app checks the selection before preload, capture, file decoding and cache reuse. Normal model verification still runs on fresh loads. |
| `LocalPathsOnly` | Requires absolute paths on fixed local drives for the installation checked by setup and selected model folders and files. Rejects mapped network drives, UNC paths, links and redirected path components. CPU and OpenVINO loads need enough free space in the local profile for a temporary copy of the model inputs. |

These controls apply inside the app. Deploy the launcher and runtime from trusted local storage. The launcher extracts files before setup runs. The path checks do not govern Windows file pickers, sync software, native library activity or setup downloads. For a disconnected installation, [stage the locked wheels and managed model](docs/offline_setup.md). Keep Windows sharing, clipboard, sync and retention policy in place.

## Where files go

```text
%LOCALAPPDATA%\
  OfflineMeetingTranscriber\
    error_log.txt            (only after an error)
    install_log.txt          (setup progress)
    app\                     (extracted app source)
    resources\
    config.json
    models\openai-turbo\
    models\openai-small-en\
    models\faster-whisper\
    models\openvino-whisper\
    transcripts\
```

Python packages go to `%LOCALAPPDATA%\OfflineMeetingTranscriberRuntimeV2\site-packages` when the installation is inside OneDrive. Otherwise they go to `OfflineMeetingTranscriber\.runtime\site-packages`. Nothing is installed into the global Python.

On Windows, new transcripts are private to your account. When you confirm a replacement, the app keeps the existing access entries and protects them from new folder permissions. If the name is taken, the file is locked or replaced, or its permissions change, look in the app log for the recovery path under `%LOCALAPPDATA%\MeetingScribe-Recovery-…\`. Move the recovery file to an approved location after saving.

When something fails, check `error_log.txt`. It records the error and the file paths involved, but never transcript text.

## Portable build (no Python on the laptop)

A PyInstaller build bundles Python and the packages into one folder. See [docs/PORTABLE_WINDOWS.md](docs/PORTABLE_WINDOWS.md). Endpoint security often blocks unsigned EXEs, so IT may need to sign or allow-list `OfflineMeetingTranscriber.exe`.

## Development

Run from CMD with Python 3.13 and the private dependencies installed.

```bat
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --require-hashes --only-binary=:all: --no-deps -r resources\requirements.lock.txt
.venv\Scripts\python.exe app\meeting_transcriber_gui.py
```

Source runtime data defaults to `C:\Users\<you>\Apps\OfflineMeetingTranscriber`. To use another folder, set `LOCAL_WHISPER_APP_ROOT`.

Source layout:

- `app/`: setup, GUI, theme, offline guard, engine and config code.
- `resources/`: requirements, their hash locks, the model manifest and the config template.
- `packaging/`: the standalone `.pyw` generator, the lock generators and the PyInstaller build.
- `tests/`: unit tests.
- `docs/threat-model.md`: the security threat model and what has been fixed.

The `.pyw` launcher embeds only the release files listed in `PAYLOAD_FILES` in the generator. Review that list when adding or removing files in `app/` or `resources/`. The build rejects links and unexpected files. Regenerate the launcher after source changes and commit it with the updated README checksum.

```bat
py -3.13 packaging\build_standalone_pyw.py
```

After changing `resources\requirements.txt` or `resources\requirements-openvino.txt`, regenerate the hash locks on a Windows machine with Python 3.13, review the diff, then rebuild the launcher:

```bat
py -3.13 packaging\lock_requirements.py
```

To move to a newer Hugging Face model revision, regenerate the model manifest (this needs the network), review the diff, then rebuild the launcher:

```bat
py -3.13 packaging\lock_models.py
```

For the OpenAI models follow [rebuilding the conversion resources](docs/offline_setup.md#rebuilding-the-conversion-resources).

Run the complete suite using the environment with the locked dependencies. The base Python alone can lack NumPy or Qt.

```bat
.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```
