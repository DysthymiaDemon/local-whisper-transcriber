"""Optional machine policy for the Windows desktop app. Restart after policy changes."""
from __future__ import annotations

import ctypes
import os
import stat
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from win_storage import private_runtime_root


REGISTRY_KEY = r"SOFTWARE\Policies\MeetingScribe"


class PolicyError(ValueError):
    """The operation is outside the configured deployment policy."""


@dataclass(frozen=True)
class Policy:
    require_managed_models: bool = False
    local_paths_only: bool = False
    private_transcripts: bool = False


@cache
def current() -> Policy:
    # Never read administrator restrictions from the editable config.json.
    if os.name != "nt":
        return Policy()
    import winreg

    try:
        try:
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, REGISTRY_KEY, 0,
                                 winreg.KEY_READ | winreg.KEY_WOW64_64KEY)
        except FileNotFoundError:
            return Policy()
        with key:
            def enabled(name: str) -> bool:
                try:
                    value, kind = winreg.QueryValueEx(key, name)
                except FileNotFoundError:
                    return False
                if kind != winreg.REG_DWORD or value not in (0, 1):
                    raise PolicyError(f"Meeting Scribe policy {name} must be a DWORD set to 0 or 1. Contact IT.")
                return bool(value)

            return Policy(
                require_managed_models=enabled("RequireManagedModels"),
                local_paths_only=enabled("LocalPathsOnly"),
                private_transcripts=enabled("PrivateTranscripts"),
            )
    except OSError as exc:
        raise PolicyError("Cannot read the Meeting Scribe machine policy. Contact IT.") from exc


def _fixed_drive(path: Path) -> bool:
    return len(path.drive) == 2 and ctypes.WinDLL("kernel32").GetDriveTypeW(path.anchor) == 3


def check_local_path(path: Path, label: str) -> None:
    """Check selected paths before resolving them or opening the target."""
    if not current().local_paths_only:
        return
    error = f"Policy requires a {label} on a fixed local drive without links or redirected folders."
    if not path.is_absolute() or ".." in path.parts or not _fixed_drive(path):
        raise PolicyError(error)
    try:
        # Walk from the drive down so an earlier junction is rejected before
        # inspecting anything behind it. A new output path may not exist yet.
        for part in (*reversed(path.parents), path):
            info = part.lstat()
            if (stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise PolicyError(error)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise PolicyError(error) from exc


def private_transcript_dir() -> Path:
    try:
        folder = private_runtime_root() / "MeetingScribe-Transcripts"
        if folder.is_symlink() or folder.is_junction():
            raise PolicyError("The private transcript folder cannot be redirected.")
        return folder
    except (RuntimeError, OSError) as exc:
        raise PolicyError("A private local profile is required for transcripts. Contact IT.") from exc


def check_transcript_path(path: Path, *, new: bool = False) -> None:
    check_local_path(path, "transcript")
    if current().private_transcripts:
        folder = private_transcript_dir()
        if path.parent != folder or path.suffix.lower() != ".txt" or ":" in path.name:
            raise PolicyError(f"Policy requires a new .txt transcript in {folder}.")
        if new and (path.exists() or path.is_symlink()):
            raise PolicyError("Policy requires a new transcript. Choose an unused file name.")
