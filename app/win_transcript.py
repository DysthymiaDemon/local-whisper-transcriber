"""Keep transcript snapshots private until publication on Windows."""
from __future__ import annotations

import ctypes as C
import os
import secrets
from pathlib import Path


class TranscriptBackupError(OSError):
    """Publication left a backup that needs attention before another save."""


class _SecurityAttributes(C.Structure):
    _fields_ = [("length", C.c_uint32), ("descriptor", C.c_void_p), ("inherit", C.c_int)]


def _user_sid(advapi, kernel) -> str:
    # GetCurrentProcessToken() is the Win8+ pseudo-handle -4. TOKEN_USER
    # begins with a pointer to the SID, which is at most 68 bytes long.
    user = C.create_string_buffer(128)
    if not advapi.GetTokenInformation(C.c_void_p(-4), 1, user, len(user), C.byref(C.c_uint32())):
        raise C.WinError(C.get_last_error())
    sid = C.c_wchar_p()
    if not advapi.ConvertSidToStringSidW(C.c_void_p.from_buffer(user), C.byref(sid)):
        raise C.WinError(C.get_last_error())
    try:
        return sid.value
    finally:
        kernel.LocalFree(sid)


def _security(handle: int, advapi, kernel) -> str:
    # Inspect the actual open file. Some network and removable filesystems
    # accept a requested security descriptor but ignore its permissions.
    descriptor = C.c_void_p()
    owner_and_dacl = 0x01 | 0x04
    status = advapi.GetSecurityInfo(C.c_void_p(handle), 1, owner_and_dacl, None, None, None, None,
                                    C.byref(descriptor))
    if status:
        raise C.WinError(status)
    try:
        text = C.c_wchar_p()
        if not advapi.ConvertSecurityDescriptorToStringSecurityDescriptorW(
            descriptor, 1, owner_and_dacl, C.byref(text), None
        ):
            raise C.WinError(C.get_last_error())
        try:
            return text.value
        finally:
            kernel.LocalFree(text)
    finally:
        kernel.LocalFree(descriptor)


def private_temp(parent: Path) -> tuple[int, str]:
    """Return a CRT file descriptor only after checking the user-only protected ACL."""
    import msvcrt

    kernel = C.WinDLL("kernel32", use_last_error=True)
    advapi = C.WinDLL("advapi32", use_last_error=True)
    sid = _user_sid(advapi, kernel)
    # Protect the DACL from inheritance and grant file access only to this user.
    expected = f"O:{sid}D:P(A;;FA;;;{sid})"
    descriptor = C.c_void_p()
    if not advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(expected, 1, C.byref(descriptor), None):
        raise C.WinError(C.get_last_error())
    try:
        attrs = _SecurityAttributes(C.sizeof(_SecurityAttributes), descriptor, False)
        path = parent / f".{secrets.token_hex(16)}.tmp"
        kernel.CreateFileW.restype = C.c_void_p
        # GENERIC_WRITE (includes READ_CONTROL), no sharing, CREATE_NEW, FILE_ATTRIBUTE_NORMAL.
        handle = kernel.CreateFileW(str(path), 0x40000000, 0, C.byref(attrs), 1, 0x80, None)
        if handle == C.c_void_p(-1).value:
            raise C.WinError(C.get_last_error())
    finally:
        kernel.LocalFree(descriptor)
    try:
        actual = _security(handle, advapi, kernel)
        # Windows can also mark the ACL as auto-inherited ("AI").
        if actual not in (expected, expected.replace("D:P(", "D:PAI(")):
            raise PermissionError("The destination cannot secure a private transcript.")
        fd = msvcrt.open_osfhandle(handle, os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(C.c_void_p(handle))
        path.unlink(missing_ok=True)
        raise
    return fd, str(path)


def publish(temporary: str, target: Path) -> None:
    try:
        target.lstat()
    except FileNotFoundError:
        # On Windows, rename refuses to overwrite a file created in the meantime.
        os.rename(temporary, target)
        return
    kernel = C.WinDLL("kernel32", use_last_error=True)
    # Without a backup, error 1176 can leave the original deleted. Zero flags
    # require Windows to preserve its DACL when publishing the replacement.
    backup = target.with_name(f".{secrets.token_hex(16)}.bak")
    if kernel.ReplaceFileW(str(target), temporary, str(backup), 0, None, None):
        try:
            backup.unlink(missing_ok=True)
        except OSError as exc:
            raise TranscriptBackupError(
                f"Transcript saved, but the previous copy could not be deleted at {backup} ({exc})."
            ) from exc
        return

    code = C.get_last_error()
    error = C.WinError(code)
    if code == 1177:  # ERROR_UNABLE_TO_MOVE_REPLACEMENT_2 moved the original to the backup.
        try:
            os.rename(backup, target)  # On Windows, never overwrite a concurrent save.
        except OSError as exc:
            raise TranscriptBackupError(
                f"Transcript replacement failed ({error}). Could not restore the original from {backup} ({exc})."
            ) from exc
    raise error
