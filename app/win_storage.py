"""Choose a local profile where new private directories can enforce access restrictions."""
from __future__ import annotations

import ctypes
import os
import stat
import sys
from pathlib import Path


def _local_acl_volume(anchor: str) -> bool:
    kernel = ctypes.WinDLL("kernel32")
    flags = ctypes.c_uint32()
    return (
        kernel.GetDriveTypeW(anchor) == 3  # DRIVE_FIXED
        and bool(kernel.GetVolumeInformationW(anchor, None, 0, None, None, ctypes.byref(flags), None, 0))
        and bool(flags.value & 0x8)  # FILE_PERSISTENT_ACLS
    )


def private_runtime_root() -> Path:
    """Use only the local profile, never a share, redirected folder or generic temp directory."""
    root = Path(os.environ.get("LOCALAPPDATA", ""))
    if (not root.is_absolute() or ".." in root.parts
            or (os.name == "nt" and (sys.version_info < (3, 13) or len(root.drive) != 2
                                      or not _local_acl_volume(root.anchor)))
            or any(getattr(p.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                   for p in (*root.parents, root))
            or root.resolve(strict=True) != root):
        raise RuntimeError("A private local profile is required.")
    return root
