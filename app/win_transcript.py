"""Keep transcript snapshots private until publication on Windows."""
from __future__ import annotations

import ctypes as C
import os
import secrets
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TextIO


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
        # GENERIC_WRITE | FILE_READ_ATTRIBUTES | DELETE | WRITE_DAC. Keep the
        # exclusive CREATE_NEW handle for identity checks and publication.
        handle = kernel.CreateFileW(str(path), 0x40050080, 0, C.byref(attrs), 1, 0x80, None)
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


@dataclass(frozen=True)
class TranscriptTarget:
    identity: tuple[int, int]
    owner: bytes
    dacl: bytes
    protected: bool
    encrypted: bool = False


def _handle(fd: int) -> C.c_void_p:
    import msvcrt

    return C.c_void_p(msvcrt.get_osfhandle(fd))


def _snapshot(fd: int) -> TranscriptTarget:
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or not info.st_ino or info.st_nlink != 1
            or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise PermissionError("Choose a regular transcript file without links.")

    kernel = C.WinDLL("kernel32", use_last_error=True)
    advapi = C.WinDLL("advapi32", use_last_error=True)
    owner, acl, descriptor = C.c_void_p(), C.c_void_p(), C.c_void_p()
    status = advapi.GetSecurityInfo(_handle(fd), 1, 0x05, C.byref(owner), None, C.byref(acl), None,
                                    C.byref(descriptor))
    if status:
        raise C.WinError(status)
    try:
        if not owner or not acl:
            raise PermissionError("Cannot confirm transcript permissions.")
        control = C.c_uint16()
        if not advapi.GetSecurityDescriptorControl(descriptor, C.byref(control), C.byref(C.c_uint32())):
            raise C.WinError(C.get_last_error())
        # AclSizeInformation contains the ACE count, bytes in use and free bytes.
        sizes = (C.c_uint32 * 3)()
        if not advapi.GetAclInformation(acl, sizes, C.sizeof(sizes), 2):
            raise C.WinError(C.get_last_error())
        return TranscriptTarget(
            (info.st_dev, info.st_ino), C.string_at(owner, advapi.GetLengthSid(owner)),
            C.string_at(acl, sizes[1] + sizes[2]), bool(control.value & 0x1000),  # SE_DACL_PROTECTED
            bool(info.st_file_attributes & stat.FILE_ATTRIBUTE_ENCRYPTED),
        )
    finally:
        kernel.LocalFree(descriptor)


def _check_streams(kernel, fd: int) -> None:
    # Unlike ReplaceFileW, a rename would drop any extra data streams when
    # the backup is deleted. Only replace an ordinary unnamed data stream.
    streams = (C.c_uint64 * 64)()  # FILE_STREAM_INFO, aligned to 8 bytes
    if not kernel.GetFileInformationByHandleEx(_handle(fd), 7, streams, C.sizeof(streams)):
        raise C.WinError(C.get_last_error())
    next_entry, length = (C.c_uint32 * 2).from_buffer(streams)
    if next_entry or (length and bytes(streams)[24:24 + length] != "::$DATA".encode("utf-16-le")):
        raise PermissionError("This file has additional data streams. Choose a new transcript name.")


@contextmanager
def _open_target(path: Path):
    import msvcrt

    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = C.c_void_p
    # GENERIC_READ | DELETE, exclusive, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT.
    # Check and move the same file, without following a substituted link.
    handle = kernel.CreateFileW(str(path), 0x80010000, 0, None, 3, 0x00200000, None)
    if handle == C.c_void_p(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_NOINHERIT)
    except BaseException:
        kernel.CloseHandle(C.c_void_p(handle))
        raise
    try:
        _check_streams(kernel, fd)
        yield fd
    finally:
        os.close(fd)


def replacement_candidate(path: Path) -> TranscriptTarget | None:
    """Capture the file being offered for confirmation, before asking the user."""
    if ":" in path.name:
        raise PermissionError("Choose a regular transcript file without a stream name.")
    try:
        with _open_target(path) as fd:
            return _snapshot(fd)
    except FileNotFoundError:
        return None


class _RenameInfo(C.Structure):
    _fields_ = [("replace", C.c_ubyte), ("root", C.c_void_p), ("length", C.c_uint32),
                ("name", C.c_uint16 * 1)]


def _rename(fd: int, path: Path) -> None:
    # FileRenameInfo, ReplaceIfExists = FALSE. Include room for the trailing NUL.
    name = str(path.absolute()).encode("utf-16-le")
    buffer = C.create_string_buffer(C.sizeof(_RenameInfo) + len(name))
    _RenameInfo.from_buffer(buffer).length = len(name)
    C.memmove(C.addressof(buffer) + _RenameInfo.name.offset, name, len(name))
    kernel = C.WinDLL("kernel32", use_last_error=True)
    if not kernel.SetFileInformationByHandle(_handle(fd), 3, buffer, len(buffer)):
        raise C.WinError(C.get_last_error())


def _discard(fd: int) -> None:
    # FileDispositionInfo deletes this file on close, even if its name changes.
    kernel = C.WinDLL("kernel32", use_last_error=True)
    delete = C.c_uint32(1)
    if not kernel.SetFileInformationByHandle(_handle(fd), 4, C.byref(delete), C.sizeof(delete)):
        raise C.WinError(C.get_last_error())


@contextmanager
def _backup(target: Path, expected: TranscriptTarget | None):
    if expected is None:
        yield
        return

    with _open_target(target) as old:
        if _snapshot(old) != expected:
            raise PermissionError("The selected transcript or its permissions changed.")
        backup = target.with_name(f".{secrets.token_hex(16)}.bak")
        _rename(old, backup)
        try:
            yield
        except BaseException as error:
            try:
                _rename(old, target)
            except OSError as exc:
                raise TranscriptBackupError(
                    f"Transcript replacement failed ({error}). Could not restore the original from {backup} ({exc})."
                ) from exc
            raise
        try:
            _discard(old)
        except OSError as exc:
            raise TranscriptBackupError(
                f"Transcript saved, but the previous copy could not be deleted at {backup} ({exc})."
            ) from exc


def _preserve_access(fd: int, expected: TranscriptTarget) -> TranscriptTarget:
    # DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION.
    # Copy only the approved entries. Never add new grants from the directory.
    advapi = C.WinDLL("advapi32", use_last_error=True)
    status = advapi.SetSecurityInfo(_handle(fd), 1, 0x80000004, None, None,
                                    C.create_string_buffer(expected.dacl), None)
    if status:
        raise C.WinError(status)
    fresh = _snapshot(fd)
    if fresh.owner != expected.owner or not fresh.protected or fresh.dacl != expected.dacl:
        raise PermissionError("Cannot preserve the approved transcript permissions.")
    return fresh


def publish(target: Path, expected: TranscriptTarget | None, write: Callable[[TextIO], None]) -> TranscriptTarget:
    """Bind each save to the open file, never to permissions discovered at a late path lookup."""
    if ":" in target.name:
        raise PermissionError("Choose a regular transcript file without a stream name.")
    fd, temporary = private_temp(target.parent)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        published = False
        try:
            write(handle)
            handle.flush()
            fresh = _snapshot(fd)
            if expected is not None and (fresh.owner != expected.owner or (expected.encrypted and not fresh.encrypted)):
                raise PermissionError("Cannot preserve transcript ownership or encryption.")
            with _backup(target, expected):
                if expected is not None and fresh.dacl != expected.dacl:
                    fresh = _preserve_access(fd, expected)
                _rename(fd, target)
                published = True
            return fresh
        except BaseException as exc:
            if not published:
                # The temporary file may now have a shared DACL. Delete it by
                # handle before releasing exclusive access, even on a conflict.
                try:
                    _discard(fd)
                except OSError as cleanup:
                    try:
                        handle.truncate(0)
                    except OSError as truncate:
                        raise TranscriptBackupError(
                            f"{exc}. Could not remove {temporary} ({cleanup}) or clear its contents ({truncate})."
                        ) from exc
                    raise TranscriptBackupError(f"{exc}. Could not remove {temporary}: {cleanup}") from exc
            raise
