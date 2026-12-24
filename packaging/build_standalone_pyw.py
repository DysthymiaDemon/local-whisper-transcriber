from __future__ import annotations

import base64
import hashlib
import json
import re
import stat
import textwrap
import zlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILE = PROJECT_ROOT / "Open Offline Meeting Transcriber.pyw"
README_FILE = PROJECT_ROOT / "README.md"
README_CHECKSUM_PATTERN = re.compile(r"(`Open Offline Meeting Transcriber\.pyw` SHA-256: `)[0-9a-f]{64}(`)")
PAYLOAD_DIRS = ("app", "resources")
# Review release inputs explicitly. A working tree may contain local data and ignored files.
PAYLOAD_FILES = (
    "app/app_config.py",
    "app/audio_decode_worker.py",
    "app/bootstrap_launcher.py",
    "app/deployment_policy.py",
    "app/file_transcriber.py",
    "app/meeting_transcriber_gui.py",
    "app/model_integrity.py",
    "app/model_picker.py",
    "app/offline_guard.py",
    "app/openai_models.py",
    "app/setup_pip.py",
    "app/setup_speed.py",
    "app/transcriber_engine.py",
    "app/ui_helpers.py",
    "app/ui_theme.py",
    "app/vulkan_assets.py",
    "app/vulkan_model.py",
    "app/vulkan_worker.py",
    "app/win_job.py",
    "app/win_storage.py",
    "app/win_transcript.py",
    "resources/OpenAI-Whisper-LICENSE.txt",
    "resources/config.template.json",
    "resources/large-v3-turbo.zlib",
    "resources/mel_filters.npz",
    "resources/model_manifest.json",
    "resources/requirements-build.lock.txt",
    "resources/requirements-build.txt",
    "resources/requirements-openvino.lock.txt",
    "resources/requirements-openvino.txt",
    "resources/requirements.lock.txt",
    "resources/requirements.txt",
    "resources/small.en.zlib",
)
APP_FOLDER_NAME = "OfflineMeetingTranscriber"
TEXT_SUFFIXES = {".py", ".txt", ".json", ".md", ".toml", ".cfg", ".ini"}


def _iter_payload_files(root: Path = PROJECT_ROOT) -> list[Path]:
    for folder_name in PAYLOAD_DIRS:
        folder = root / folder_name
        if folder.is_symlink() or folder.is_junction() or not folder.is_dir():
            raise RuntimeError(f"Invalid payload directory: {folder}")
        for path in folder.iterdir():
            if path.is_symlink() or path.is_junction():
                raise RuntimeError(f"Linked payload path: {path}")
            if path.name == "__pycache__" or path.suffix == ".pyc":
                continue
            if path.relative_to(root).as_posix() not in PAYLOAD_FILES:
                raise RuntimeError(f"Unexpected payload entry: {path}")
    files = [root / name for name in PAYLOAD_FILES]
    for path in files:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise RuntimeError(f"Expected a regular payload file: {path}")
    return files


def build_payload(root: Path = PROJECT_ROOT) -> dict[str, object]:
    payload_files = {}
    for path in _iter_payload_files(root):
        rel_path = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        if path.suffix.lower() in TEXT_SUFFIXES:
            # Git may check files out with CRLF or LF; embed LF so the payload is identical on every clone.
            raw = raw.replace(b"\r\n", b"\n")
        payload_files[rel_path] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "data": base64.b64encode(raw).decode("ascii"),
        }
    return {"version": 1, "files": payload_files}


def encode_payload(payload: dict[str, object]) -> tuple[str, str]:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw, level=9)
    digest = hashlib.sha256(compressed).hexdigest()
    encoded = base64.b64encode(compressed).decode("ascii")
    wrapped = "\n".join(textwrap.wrap(encoded, 96))
    return wrapped, digest


def render_launcher(payload: dict[str, object], app_folder_name: str = APP_FOLDER_NAME) -> str:
    if set(payload["files"]) != set(PAYLOAD_FILES):
        raise RuntimeError("Payload differs from the release manifest.")
    encoded, digest = encode_payload(payload)
    return f'''#! python3.13 -I
import sys

# A direct python[w].exe invocation ignores the shebang. Restart before
# importing anything from the script directory, user site or PYTHONPATH.
if __name__ == "__main__" and not sys.flags.isolated:
    command = [sys.executable, "-I", __file__, *sys.argv[1:]]
    if sys.platform == "win32":
        sys.path[:] = [sys.base_prefix + "/Lib", sys.base_prefix + "/DLLs"]
        import subprocess

        raise SystemExit(subprocess.call(command))
    import posix

    posix.execv(sys.executable, command)

import argparse
import base64
import hashlib
import json
import os
import zlib
from pathlib import Path, PureWindowsPath


APP_FOLDER_NAME = "{app_folder_name}"
REQUIRED_PYTHON = (3, 13)
PAYLOAD_SHA256 = "{digest}"
PAYLOAD_B64 = """
{encoded}
""".strip()


def default_install_root() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    base = Path(local) if local else Path.home() / "AppData" / "Local"
    if not base.is_absolute() or base.drive.startswith("\\\\\\\\"):
        raise RuntimeError("A private local installation directory is required.")
    return base / APP_FOLDER_NAME


def decode_payload() -> "dict[str, object]":
    compressed = base64.b64decode(PAYLOAD_B64.encode("ascii"))
    actual = hashlib.sha256(compressed).hexdigest()
    if actual != PAYLOAD_SHA256:
        raise RuntimeError("Launcher payload checksum mismatch.")
    return json.loads(zlib.decompress(compressed).decode("utf-8"))


def safe_payload_target(root: Path, rel_path: str) -> Path:
    relative = Path(rel_path)
    if relative.is_absolute() or PureWindowsPath(rel_path).anchor or ".." in PureWindowsPath(rel_path).parts:
        raise RuntimeError(f"Unsafe payload path: {{rel_path}}")
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise RuntimeError(f"Unsafe payload path: {{rel_path}}")
    return target


def write_payload_file(root: Path, rel_path: str, encoded: str, expected_sha: str) -> None:
    target = safe_payload_target(root, rel_path)
    raw = base64.b64decode(encoded.encode("ascii"))
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(f"Embedded file checksum mismatch: {{rel_path}}")
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected_sha:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)


def ensure_runtime_folders(root: Path) -> None:
    for model in ("faster-whisper",):
        (root / "models" / model).mkdir(parents=True, exist_ok=True)
    (root / "transcripts").mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    template_path = root / "resources" / "config.template.json"
    if not config_path.exists() and template_path.exists():
        config_path.write_bytes(template_path.read_bytes())


def initialize_app(root: Path) -> Path:
    if root.is_symlink() or root.is_junction():
        raise RuntimeError("The installation folder cannot be a link.")
    root = root.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = decode_payload()
    files = payload.get("files", {{}})
    if not isinstance(files, dict):
        raise RuntimeError("Launcher payload missing files.")
    for rel_path, file_info in files.items():
        if not isinstance(file_info, dict):
            raise RuntimeError(f"Invalid payload entry: {{rel_path}}")
        write_payload_file(root, rel_path, str(file_info["data"]), str(file_info["sha256"]))
    ensure_runtime_folders(root)
    (root / ".launcher_payload.sha256").write_text(PAYLOAD_SHA256 + "\\n", encoding="utf-8")
    return root


def wrong_python_message() -> "str | None":
    """The locked wheels only install on one 64-bit Python version, so refuse any other before extracting."""
    if sys.version_info[:2] == REQUIRED_PYTHON and sys.maxsize > 2**32:
        return None
    required = ".".join(str(part) for part in REQUIRED_PYTHON)
    bits = "64-bit" if sys.maxsize > 2**32 else "32-bit"
    return (
        f"Offline Meeting Transcriber needs 64-bit Python {{required}}.\\n\\n"
        f"It was started with {{bits}} Python {{sys.version.split()[0]}}:\\n{{sys.executable}}\\n\\n"
        f"Install 64-bit Python {{required}} from the company software portal, then open the launcher again."
    )


def show_error(title: str, message: str) -> None:
    try:
        import tkinter
        from tkinter import messagebox

        window = tkinter.Tk()
        window.withdraw()
        messagebox.showerror(title, message, parent=window)
        window.destroy()
    except Exception:
        print(message, file=sys.stderr)


def parse_args(argv: "list[str]") -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--init-only", action="store_true")
    parser.add_argument("--setup", action="store_true", help="Open the speech model picker again")
    parser.add_argument("--install-root")
    return parser.parse_args(argv)


def main(argv: "list[str] | None" = None) -> int:
    args = parse_args(list(sys.argv[1:] if argv is None else argv))
    message = wrong_python_message()
    if message:
        show_error("Python version not supported", message)
        return 1
    install_root = Path(args.install_root).expanduser() if args.install_root else default_install_root()
    install_root = initialize_app(install_root)

    os.environ["LOCAL_WHISPER_APP_ROOT"] = str(install_root)
    os.environ["LOCAL_WHISPER_SOURCE_ROOT"] = str(install_root)
    os.environ["LOCAL_WHISPER_LOG_ROOT"] = str(install_root)

    app_dir = str(install_root / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)

    if args.init_only:
        print(install_root)
        return 0

    os.chdir(install_root)
    from bootstrap_launcher import run_bootstrap

    return run_bootstrap(show_setup=args.setup)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def generate(root: Path = PROJECT_ROOT) -> str:
    return render_launcher(build_payload(root))


def write_launcher(root: Path = PROJECT_ROOT, output_file: Path | None = None) -> Path:
    target = output_file or root / OUTPUT_FILE.name
    target.write_text(generate(root), encoding="utf-8", newline="\n")
    return target


def launcher_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def update_readme_checksum(digest: str, readme: Path = README_FILE) -> None:
    """Keep the published launcher checksum in README.md in step with the launcher."""
    raw = readme.read_bytes().decode("utf-8")
    updated, count = README_CHECKSUM_PATTERN.subn(lambda match: match.group(1) + digest + match.group(2), raw)
    if count != 1:
        raise RuntimeError(f"Expected one launcher SHA-256 line in {readme}, found {count}.")
    readme.write_bytes(updated.encode("utf-8"))


def main() -> int:
    target = write_launcher()
    digest = launcher_sha256(target.read_text(encoding="utf-8"))
    update_readme_checksum(digest)
    print(f"Wrote {target}")
    print(f"SHA-256 {digest} (README.md updated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
