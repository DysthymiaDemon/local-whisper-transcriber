"""Approved speech-model revisions and file digests, shared by setup and the speech engine.

resources/model_manifest.json pins each model to a Hugging Face commit or OpenAI checkpoint digest
and records the SHA-256 of every installed file. Setup checks downloads against it, and the engine checks a
setup-managed model folder again every time it loads the model, so files changed after setup are refused.
The path under the app root determines which model is trusted. A marker
cannot authorize a different model in a managed folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import deployment_policy
from win_storage import private_runtime_root

MODEL_SOURCE_FILE = "MODEL_SOURCE.json"
MODEL_MANIFEST_FILE = "model_manifest.json"
MAX_MODEL_METADATA_BYTES = 1024 * 1024
# Folder under <app root>/models -> the model setup downloads into it. Must match the ModelDownloadSpec entries
# in bootstrap_launcher.py (a test keeps them in step).
SETUP_MODEL_REPOS = {
    "openai-turbo": "openai/whisper-large-v3-turbo",
    "openai-small-en": "openai/whisper-small.en",
    "faster-whisper": "distil-whisper/distil-large-v3.5-ct2",
    "openvino-whisper": "OpenVINO/whisper-large-v3-turbo-int8-ov",
}

MODEL_BACKENDS = {
    SETUP_MODEL_REPOS["openai-turbo"]: {"ctranslate2", "vulkan"},
    SETUP_MODEL_REPOS["openai-small-en"]: {"ctranslate2", "vulkan"},
    SETUP_MODEL_REPOS["faster-whisper"]: {"ctranslate2"},
    SETUP_MODEL_REPOS["openvino-whisper"]: {"openvino"},
}
FASTER_WHISPER_REQUIRED_MODEL_FILES = ("model.bin", "config.json", "tokenizer.json")
FASTER_WHISPER_VOCABULARY_FILES = ("vocabulary.txt", "vocabulary.json")
OPENVINO_REQUIRED_MODEL_FILES = (
    "openvino_encoder_model.xml",
    "openvino_encoder_model.bin",
    "openvino_decoder_model.xml",
    "openvino_decoder_model.bin",
    "openvino_tokenizer.xml",
    "openvino_tokenizer.bin",
    "openvino_detokenizer.xml",
    "openvino_detokenizer.bin",
)

# Custom OpenVINO exports can include a separate decoder for subsequent tokens.
OPENVINO_OPTIONAL_MODEL_FILES = (
    "openvino_decoder_with_past_model.xml", "openvino_decoder_with_past_model.bin",
    "config.json", "generation_config.json", "openvino_config.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "merges.txt", "normalizer.json", "vocab.json",
)


class ModelIntegrityError(RuntimeError):
    """A setup-managed model folder no longer matches the approved file digests."""


def checked_model_file(path: Path) -> Path:
    """Check the leaf before even an existence probe can follow it."""
    deployment_policy.check_local_path(path, "model file")
    return path


def faster_whisper_missing_files(folder: Path) -> list[str]:
    """Check both vocabularies even if the first one exists. The loader can select either."""
    missing = [
        name for name in FASTER_WHISPER_REQUIRED_MODEL_FILES if not checked_model_file(folder / name).is_file()
    ]
    vocabularies = [checked_model_file(folder / name) for name in FASTER_WHISPER_VOCABULARY_FILES]
    if not any(path.is_file() for path in vocabularies):
        missing.append(" or ".join(FASTER_WHISPER_VOCABULARY_FILES))
    checked_model_file(folder / "preprocessor_config.json")
    return missing


def openvino_missing_files(folder: Path) -> list[str]:
    for name in OPENVINO_OPTIONAL_MODEL_FILES:
        checked_model_file(folder / name)
    return [name for name in OPENVINO_REQUIRED_MODEL_FILES if not checked_model_file(folder / name).is_file()]


def _check_custom_inputs(folder: Path, backend: str) -> None:
    missing = openvino_missing_files(folder) if backend == "openvino" else faster_whisper_missing_files(folder)
    if missing:
        raise ModelIntegrityError(f"Missing model files: {', '.join(missing)}")


def read_model_metadata(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any] | None:
    """Read a small transferred JSON object, checking pinned bytes before decoding."""
    checked_model_file(path)  # PolicyError is a ValueError, not malformed JSON.
    try:
        if not path.is_file():
            return None
        with path.open("rb") as handle:
            data = handle.read(MAX_MODEL_METADATA_BYTES + 1)
        if len(data) > MAX_MODEL_METADATA_BYTES:
            return None
        if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256.lower():
            return None
        raw = json.loads(data.decode("utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return raw if isinstance(raw, dict) else None


def read_model_source_details(folder: Path) -> tuple[str | None, str | None]:
    """(repo_id, revision) from the MODEL_SOURCE.json marker; revision is None for markers written before pinning."""
    raw = read_model_metadata(Path(folder) / MODEL_SOURCE_FILE)
    if raw is None:
        return None, None
    repo_id = raw.get("repo_id")
    revision = raw.get("revision")
    return (repo_id if isinstance(repo_id, str) else None, revision if isinstance(revision, str) else None)


def write_model_source(folder: Path, repo_id: str, revision: str = "") -> None:
    marker: dict[str, str] = {"repo_id": repo_id}
    if revision:
        marker["revision"] = revision
    path = checked_model_file(Path(folder) / MODEL_SOURCE_FILE)
    path.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")


def default_resources_dir() -> Path:
    from app_config import source_root

    base = source_root()
    candidate = base / "resources"
    return candidate if candidate.is_dir() else base


def load_model_manifest(resources_dir: Path | None = None) -> dict[str, Any]:
    path = Path(resources_dir or default_resources_dir()) / MODEL_MANIFEST_FILE
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"Model manifest is not a JSON object: {path}")
    return raw


def manifest_entry(manifest: dict[str, Any], repo_id: str) -> dict[str, Any]:
    entry = manifest.get(repo_id)
    files = entry.get("files") if isinstance(entry, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("revision"), str) or not isinstance(files, dict) or not files:
        raise RuntimeError(f"No approved revision for {repo_id} in {MODEL_MANIFEST_FILE}; refusing to use it.")
    return entry


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_files(folder: Path, entry: dict[str, Any]) -> list[str]:
    """Problems found comparing the files in folder with an approved entry; empty when every file matches."""
    problems: list[str] = []
    for rel_path, expected in sorted(entry["files"].items()):
        path = checked_model_file(Path(folder) / rel_path)
        if not path.is_file():
            problems.append(f"missing: {rel_path}")
        elif file_sha256(path) != str(expected).lower():
            problems.append(f"changed: {rel_path}")
    return problems


def _same_folder(folder: Path, setup_folder: Path) -> bool:
    """True when folder names setup_folder by any route.

    The plain path matters as much as the resolved one: a junction or link placed at the setup path resolves
    somewhere else, but it is still the folder the app loads by default. samefile covers 8.3 names and subst drives.
    """
    if os.path.normcase(os.path.abspath(folder)) == os.path.normcase(os.path.abspath(setup_folder)):
        return True
    try:
        return folder.resolve() == setup_folder.resolve() or os.path.samefile(folder, setup_folder)
    except OSError:
        return False


def managed_model_repo(folder: Path | str, app_root: Path | None = None) -> str | None:
    """Identify a managed folder, rejecting aliases between distinct managed locations."""
    if app_root is None:
        from app_config import application_root

        app_root = application_root()
    # Keep the configured spelling. An earlier resolved match must never shadow
    # a later literal name, even when both models allow the same backend.
    models = Path(app_root) / "models"
    deployment_policy.check_local_path(Path(folder), "model folder")
    matches = []
    for name in SETUP_MODEL_REPOS:
        # _same_folder resolves both paths, even for a custom selection.
        deployment_policy.check_local_path(models / name, "model folder")
        if _same_folder(Path(folder), models / name):
            matches.append(name)
    if len(matches) > 1:
        raise ModelIntegrityError(
            f"Conflicting model folders under {models}: {', '.join(matches)} point to the same location. "
            "Use separate folders for these models or choose another model."
        )
    return SETUP_MODEL_REPOS[matches[0]] if matches else None


def selected_model_repo(folder: Path | str, app_root: Path | None = None) -> str | None:
    """Check the selection before preload, capture, decoding or cache reuse."""
    repo = managed_model_repo(folder, app_root)
    if repo is None and deployment_policy.current().require_managed_models:
        raise ModelIntegrityError("Policy allows only managed speech models. Choose a model in setup.")
    return repo


def check_backend_inputs(folder: Path | None, repo_id: str, entry: dict[str, Any], backend: str) -> None:
    """Check the files a loader can select. Staging (folder=None) copies only manifest entries."""
    if backend not in MODEL_BACKENDS.get(repo_id, ()):
        raise ModelIntegrityError(f"{repo_id} is not approved for {backend}. Choose a matching model folder.")

    # Vulkan checks its conversion in the worker and needs a verified CPU model for fallback.
    if backend == "vulkan" and not entry.get("vulkan_sha256"):
        raise ModelIntegrityError(f"No approved Vulkan conversion for {repo_id}.")
    files = entry["files"]
    if backend == "openvino":
        required = set(OPENVINO_REQUIRED_MODEL_FILES)
    else:
        required = set(FASTER_WHISPER_REQUIRED_MODEL_FILES)
        # Either vocabulary can be selected. Check every variant present in the folder.
        if folder is not None:
            required.update(
                name for name in FASTER_WHISPER_VOCABULARY_FILES if checked_model_file(folder / name).is_file()
            )
        if not any(name in files for name in FASTER_WHISPER_VOCABULARY_FILES):
            raise ModelIntegrityError(f"No approved vocabulary for {repo_id}.")
    if folder is not None and checked_model_file(folder / "preprocessor_config.json").is_file():
        required.add("preprocessor_config.json")
    missing = required.difference(files)
    if missing:
        raise ModelIntegrityError(f"No approved {backend} digest for {', '.join(sorted(missing))}.")


@contextmanager
def loader_model_dir(folder: str, repo_id: str | None, backend: str) -> Iterator[str]:
    """Expose only checked files to native loaders that discover inputs by directory."""
    if not deployment_policy.current().local_paths_only:
        yield folder
        return

    source = Path(folder)
    deployment_policy.check_local_path(source, "model folder")
    entry = manifest_entry(load_model_manifest(), repo_id) if repo_id is not None else None
    if entry is not None:
        names = entry["files"]
    elif backend == "openvino":
        names = (*OPENVINO_REQUIRED_MODEL_FILES, *OPENVINO_OPTIONAL_MODEL_FILES)
    else:
        names = (*FASTER_WHISPER_REQUIRED_MODEL_FILES, *FASTER_WHISPER_VOCABULARY_FILES, "preprocessor_config.json")

    # Check all possible inputs before copying large weights. Never copy a whole directory.
    inputs = []
    for name in names:
        if Path(name).name != name or name in ("", "..") or ":" in name:
            raise ModelIntegrityError(f"Invalid model filename: {name}")
        path = checked_model_file(source / name)
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ModelIntegrityError(f"Expected a regular model file: {name}")
        inputs.append((path, info))

    profile = private_runtime_root()
    deployment_policy.check_local_path(profile, "private model directory")
    with tempfile.TemporaryDirectory(prefix="MeetingScribeModel-", dir=profile, ignore_cleanup_errors=True) as tmp:
        local = Path(tmp)
        for path, info in inputs:
            with checked_model_file(path).open("rb") as src, (local / path.name).open("xb") as dst:
                if not os.path.samestat(info, os.fstat(src.fileno())):
                    raise ModelIntegrityError(f"Model file changed during loading: {path.name}")
                shutil.copyfileobj(src, dst, 1024 * 1024)
        if entry is None:
            _check_custom_inputs(local, backend)
        elif verify_files(local, entry):
            raise ModelIntegrityError("Model files changed during loading. Reload the model.")
        yield tmp


def verify_managed_model(
    folder: Path | str,
    resources_dir: Path | None = None,
    app_root: Path | None = None,
    *,
    backend: str | None = None,
) -> str | None:
    """Re-check a setup-managed model folder before it is loaded.

    Returns the approved repo id when every file matches, or None for a custom folder chosen under Advanced,
    which has no pinned digests. Raises ModelIntegrityError when a setup folder has no marker for its approved model and
    revision, or its files differ from the approved digests. The marker only confirms what setup wrote; the
    expected model comes from the folder's location. Loaders supply the backend so its required inputs
    must also be covered by that model's manifest.
    """
    repo_id = selected_model_repo(folder, app_root)
    if repo_id is None:
        if backend and deployment_policy.current().local_paths_only:
            # A preload or delayed retry can bypass EngineConfig.validate().
            _check_custom_inputs(Path(folder), backend)
        return None
    try:
        entry = manifest_entry(load_model_manifest(resources_dir), repo_id)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ModelIntegrityError(f"The approved model list could not be read, so the model was not loaded: {exc}")
    if read_model_source_details(Path(folder)) != (repo_id, entry["revision"]):
        raise ModelIntegrityError(
            f"Speech model in {folder} has no setup record for the approved model ({MODEL_SOURCE_FILE} is missing, "
            "unreadable or names another model or revision), so it was not loaded. Close and reopen the app: "
            "setup will download the approved model again."
        )
    if backend is not None:
        check_backend_inputs(Path(folder), repo_id, entry, backend)
    problems = verify_files(Path(folder), entry)
    if problems:
        # Setup skips full hashes on normal launch. A missing marker prompts repair.
        try:
            (Path(folder) / MODEL_SOURCE_FILE).unlink(missing_ok=True)
        except OSError:
            pass
        shown = "; ".join(problems[:5])
        raise ModelIntegrityError(
            f"Speech model files changed since setup ({shown}), so it was not loaded. Close and reopen the app: "
            "setup will download the approved model again."
        )
    return repo_id
