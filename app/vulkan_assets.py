"""Pinned Windows x64 whisper.cpp assets. Only setup calls the downloader."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from model_integrity import file_sha256, verify_files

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
