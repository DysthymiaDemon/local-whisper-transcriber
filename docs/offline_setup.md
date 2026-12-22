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

On the laptop, install the wheels into the app's private package folder. This is the folder setup would use. pip checks every wheel against the lock again, so a file changed on the way is refused:

```bat
py -3.13 -m pip install --no-index --find-links wheelhouse ^
  --require-hashes --only-binary=:all: --no-deps ^
  --target "%LOCALAPPDATA%\OfflineMeetingTranscriberRuntime\site-packages" ^
  -r .\resources\requirements.lock.txt
```

If the install folder is not inside OneDrive, use `OfflineMeetingTranscriber\.runtime\site-packages` as the target instead.

## 3. Download the speech model on an internet-connected machine

### CPU model sources

If Hugging Face is blocked, open `Open Offline Meeting Transcriber.pyw`, select **Whisper Large V3 Turbo** or **Whisper Small English** from OpenAI, then click **Install**. Setup uses the [official checkpoint URLs and SHA-256 values](https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py). A denied host can be changed with **Choose another model**. Setup never changes the source automatically.

For an offline transfer, install with the same launcher on an approved connected PC. Copy the selected directory including `MODEL_SOURCE.json` to the same relative location under `OfflineMeetingTranscriber` on the destination. Only transfer model files. No raw `.pt` file or external converter is needed.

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
  --include "model.bin" "config.json" "tokenizer.json" "vocabulary.*" "preprocessor_config.json"
```

Copy the `faster-whisper` folder to the laptop:

```text
<install folder>\OfflineMeetingTranscriber\models\faster-whisper
```

The folder must contain `model.bin`, `config.json`, `tokenizer.json`, `vocabulary.json` (or `vocabulary.txt`) and `preprocessor_config.json`. The app will not load a folder with missing files.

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

Verified 22 December 2026 on Windows, Ryzen 5 PRO 8540U, 12 logical processors, 32 GB RAM and AMD Radeon graphics. The recommendation for this machine is **Whisper Large V3 Turbo**. Hardware thresholds are selection guidelines, not performance guarantees.

- Both [official OpenAI checkpoints](https://github.com/openai/whisper/blob/v20250625/whisper/__init__.py) downloaded successfully and matched their published SHA-256 values. Repeated local conversions reproduced all five installed hashes per model. The first 15 seconds of synthesized English speech produced the same wording as the original Whisper implementation on both models.
- For 240 seconds of locally synthesized speech, 18 windows of up to 15 seconds each with 1.5 seconds of overlap, CPU INT8, eight threads and beam size 1, Turbo took 123.9 seconds in total (6.88 seconds mean, 10.21 maximum). Small English took 35.7 seconds (1.98 mean, 2.36 maximum). Times exclude conversion, startup and warm-up.
- Tested the packaged launcher in an isolated directory, offline model reuse, transcription of a WAV file with both models and recovery from a simulated HTTP 403 in the picker. Simulated audio devices exercised microphone, system audio and mixed capture with Turbo. No meeting recording was used.
- All 316 tests passed on Python 3.13.1 using the private runtime dependencies. The final launcher extracted successfully and the Meeting Scribe window opened in an offscreen test with the verified Turbo model and network guard enabled. The suite also checks that a decoder rejected during setup is stopped and its input pipe closed.
- Physical capture, Intel GPU performance with this release, a frozen EXE and corporate deployment remain unverified. Check these on the intended hardware before wider distribution. A successful network request does not establish organizational approval.

## Rebuilding the conversion resources

Only release maintainers need this step. Do not put checkpoints, conversion output or tool environments in the repository.

1. Prepare both verified `.pt` files in a local working directory. Use the file names and digests in [the OpenAI downloader](../app/openai_models.py). Check those pins against the upstream release.
2. Use Python 3.13 with the app's locked packages and a separate development environment containing PyTorch 2.16.0, tiktoken 0.14.0 and [openai-whisper 20250625](https://pypi.org/project/openai-whisper/20250625/). The release archive SHA-256 is `37a91a3921809d9f44748ffc73c0a55c9f366c85a3ef5c2ae0cc09540432eb96`. Retain its MIT license. Run `python packaging\lock_openai_models.py C:\path\to\checkpoints --recipes-only` from the repository in the development environment.
3. The tool uses [PyTorch checkpoint metadata](https://docs.pytorch.org/docs/main/notes/serialization.html) to record tensor offsets, shapes and strides. Each compressed `.zlib` file contains these metadata, decoder settings and a tokenizer built from OpenAI's byte ranks. It contains no model weights.
4. In the app's locked Windows runtime run `python packaging\lock_openai_models.py C:\path\to\checkpoints --lock-only`. Review all manifest changes. Check that a second conversion gives identical hashes and compare sample output with the upstream model.
5. Regenerate the launcher with `py -3.13 packaging\build_standalone_pyw.py` and run the tests documented in the [README](../README.md#development). The Hugging Face lock generator maintains its own model entries separately.
