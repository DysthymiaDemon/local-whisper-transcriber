"""Pinned Windows x64 whisper.cpp assets. Only setup calls the downloader."""
from __future__ import annotations

import os
import shutil
import stat
import zipfile
from pathlib import Path

import deployment_policy
from model_integrity import checked_model_file, file_sha256, verify_files
from win_storage import private_runtime_root

PACKAGE_URL = ("https://api.nuget.org/v3-flatcontainer/whisper.net.runtime.vulkan/1.9.6/"
               "whisper.net.runtime.vulkan.1.9.6.nupkg")
PACKAGE_SIZE = 38_798_245
PACKAGE_SHA256 = "d2fcb589269d1a70ae164f1402adba977aad3504579dfb50fe993674527be11e"
# Dependency order matters. The worker preloads only these files by absolute path.
LIBRARIES = {
    "ggml-base-whisper.dll": "c93203d665cc1dff6d8a30887780f714dbad488dff35e77bb69d7580c6507bc3",
    "ggml-cpu-whisper.dll": "06fc010ea462f92024dc15e60d83566be7b9349033009d26e0b5764934df25b6",
    "ggml-vulkan-whisper.dll": "c580e2310b6bd5b5e76b07830abf2347014cda6008f6d51ee74ca20119955239",
    "ggml-whisper.dll": "33ba7c112cc450dcc8a10678bc155f8acc8988938522c43986ef27f20fdad34e",
    "whisper.dll": "8292f1e4134e2983d341d3d4a5cc666807793bc8e1136eee0756ffd23ac54006",
}


def install_runtime(staging: Path, ca_bundle=None, *, checkpoint=lambda: None) -> None:
    from openai_models import download_exact

    archive = staging / "vulkan.nupkg"
    try:
        download_exact(PACKAGE_URL, PACKAGE_SIZE, archive, lambda _: checkpoint(), ca_bundle)
        if file_sha256(archive) != PACKAGE_SHA256:
            raise RuntimeError("Vulkan runtime package failed SHA-256 verification.")
        folder = staging / "vulkan"
        folder.mkdir()
        with zipfile.ZipFile(archive) as package:
            for name in LIBRARIES:
                checkpoint()
                with package.open("build/win-x64/" + name) as src, (folder / name).open("xb") as out:
                    shutil.copyfileobj(src, out)
        if verify_files(folder, {"files": LIBRARIES}):
            raise RuntimeError("Vulkan runtime files failed SHA-256 verification.")
    finally:
        archive.unlink(missing_ok=True)


def verify_vulkan(folder: Path, entry: dict) -> list[str]:
    files = {**LIBRARIES, "ggml.bin": entry["vulkan_sha256"]}
    return verify_files(folder / "vulkan", {"files": files})


def _copy_asset(source: Path, destination: Path, limit: int) -> None:
    info = checked_model_file(source).lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not 0 < info.st_size <= limit:
        raise RuntimeError(f"Invalid Vulkan file: {source.name}")
    with source.open("rb") as src, destination.open("xb") as out:
        if not os.path.samestat(info, os.fstat(src.fileno())):
            raise RuntimeError(f"Vulkan file changed during startup: {source.name}")
        remaining = info.st_size
        while block := src.read(1024 * 1024):
            remaining -= len(block)
            if remaining < 0:
                raise RuntimeError(f"Vulkan file grew during startup: {source.name}")
            out.write(block)


def stage_vulkan(folder: Path, digest: str, workspace: Path) -> Path:
    """Verify the private copies used by both native loaders, independent of later source changes."""
    source = folder / "vulkan"
    deployment_policy.check_local_path(source, "Vulkan model folder")
    if (workspace.parent != private_runtime_root() or workspace.resolve(strict=True) != workspace
            or workspace.is_relative_to(folder.resolve()) or workspace.is_junction()):
        raise RuntimeError("Unsafe Vulkan workspace.")
    if os.name != "nt":
        info = workspace.stat()
        if info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise RuntimeError("Unsafe Vulkan workspace.")
    # Never reuse a directory. Python 3.13 creates a protected, inheritable
    # user/admin ACL for mode 0700 on Windows. Copy bytes only, never source ACLs.
    native = workspace / "vulkan"
    native.mkdir(mode=0o700)
    error = "Vulkan files missing or changed. Reinstall GPU support in setup."
    if not source.is_dir() or source.is_symlink() or source.is_junction():
        raise RuntimeError(error)
    try:
        # The pinned package expands to under 128 MiB per DLL. Turbo is under 2 GiB.
        for name in LIBRARIES:
            _copy_asset(source / name, native / name, 128 * 1024**2)
        _copy_asset(source / "ggml.bin", native / "ggml.bin", 2 * 1024**3)
    except FileNotFoundError as exc:
        raise RuntimeError(error) from exc
    if verify_vulkan(workspace, {"vulkan_sha256": digest}):
        raise RuntimeError(error)
    return native
