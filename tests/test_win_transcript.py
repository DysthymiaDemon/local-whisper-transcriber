import ctypes
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import deployment_policy
import win_transcript
from file_transcriber import FileTranscriptionWorker
from transcriber_engine import AtomicTranscriptWriter, EngineConfig, MeetingTranscriberEngine, TranscriptStore


class WindowsTranscriptTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.target = self.root / "shared" / "transcript.txt"
        self.target.parent.mkdir()
        self.target.write_text("original", encoding="utf-8")
        self.writer = AtomicTranscriptWriter(str(self.target))
        store = TranscriptStore()
        store.add_transcript(0, 0, 1, "test")
        self.rows = store.rows

    def test_unsupported_acl_prevents_writing_any_text(self):
        kernel = Mock()
        kernel.CreateFileW.return_value = 123
        crt = Mock()
        with (
            patch.dict(sys.modules, {"msvcrt": crt}),
            patch.object(ctypes, "WinDLL", create=True, return_value=kernel),
            patch.object(win_transcript, "_user_sid", return_value="S-1-5-21-1"),
            patch.object(win_transcript, "_security", return_value="D:(A;;FA;;;WD)"),
            patch("transcriber_engine.os", wraps=os) as windows,
            patch.object(self.writer, "_write_rows") as write,
        ):
            windows.name = "nt"
            with self.assertRaisesRegex(PermissionError, "cannot secure"):
                self.writer.refresh(self.rows)
        kernel.CloseHandle.assert_called_once()
        crt.open_osfhandle.assert_not_called()
        write.assert_not_called()
        self.assertEqual(self.target.read_text(), "original")

    @contextmanager
    def windows_writer(self):
        local = self.root / "local"
        local.mkdir(exist_ok=True)
        with ExitStack() as stack:
            stack.enter_context(patch("win_storage.private_runtime_root", return_value=local))
            if os.name != "nt":
                # Model exclusive handles and Windows no-clobber renames on POSIX.
                paths = {}

                def private_temp(folder):
                    fd, name = tempfile.mkstemp(dir=folder, suffix=".tmp")
                    paths[fd] = Path(name)
                    return fd, name

                @contextmanager
                def open_target(path):
                    with path.open("rb") as file:
                        paths[file.fileno()] = path
                        yield file.fileno()

                def snapshot(fd):
                    info = os.fstat(fd)
                    return win_transcript.TranscriptTarget((info.st_dev, info.st_ino), b"user", b"private", True)

                def rename(fd, path):
                    os.link(paths[fd], path)
                    paths[fd].unlink()
                    paths[fd] = path

                stack.enter_context(patch("transcriber_engine.os", wraps=os)).name = "nt"
                stack.enter_context(patch("win_transcript.private_temp", private_temp))
                stack.enter_context(patch("win_transcript._open_target", open_target))
                stack.enter_context(patch("win_transcript._snapshot", snapshot))
                stack.enter_context(patch("win_transcript._rename", rename))
                stack.enter_context(patch("win_transcript._discard", lambda fd: paths[fd].unlink()))
            yield

    def approved_writer(self):
        selected = win_transcript.replacement_candidate(self.target)
        self.assertIsNotNone(selected)
        return AtomicTranscriptWriter(str(self.target), replacement=selected)

    def assert_recovered(self, saved):
        self.assertTrue(saved.is_relative_to(self.root / "local"))
        self.assertIn("test", saved.read_text(encoding="utf-8"))
        self.assertFalse(list(self.target.parent.glob("*.tmp")))

    def test_live_first_save_collision_keeps_other_meeting_and_reports_recovery(self):
        self.target.unlink()
        engine = MeetingTranscriberEngine(EngineConfig(output_file=str(self.target)))
        engine.store.add_transcript(0, 0, 1, "test")
        errors = []
        engine.on_event(lambda event, data: errors.append(data["message"]) if event == "error" else None)
        self.target.write_text("other meeting")
        with self.windows_writer():
            saved = engine._save_transcript_snapshot(final=True)
        self.assertEqual(self.target.read_text(), "other meeting")
        self.assert_recovered(saved)
        self.assertIn(str(saved), errors[-1])

    def test_saved_first_save_collision_before_worker_runs_recovers_privately(self):
        self.target.unlink()
        events = []
        worker = FileTranscriptionWorker(
            EngineConfig(), str(self.root / "recording.wav"), str(self.target),
            lambda event, data: events.append((event, data)),
        )
        self.target.write_text("other meeting")
        with (
            self.windows_writer(),
            patch.object(EngineConfig, "validate", return_value=[]),
            patch("file_transcriber.DecodedAudio"),
            patch("file_transcriber.load_whisper_model"),
            patch("file_transcriber.pcm_windows", return_value=[]),
        ):
            worker.store.add_transcript(0, 0, 1, "test")
            worker.run()
        self.assertEqual(self.target.read_text(), "other meeting")
        self.assertEqual(events[-1][1]["outcome"], "failed")
        path = events[-1][1]["output_path"]
        self.assert_recovered(Path(path))
        self.assertTrue(any(path in data["message"] for event, data in events if event == "error"))

    def test_replacement_preserves_acl_flags_and_removes_backup(self):
        with self.windows_writer():
            writer = self.approved_writer()
            before = win_transcript.replacement_candidate(self.target)
            writer.refresh(self.rows)
            writer.refresh(self.rows)
            after = win_transcript.replacement_candidate(self.target)
        self.assertEqual(after.dacl, before.dacl)
        self.assertTrue(after.protected)
        self.assertIn("test", self.target.read_text())
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_changed_identity_before_approved_save_or_between_snapshots(self):
        for published in (False, True):
            with self.subTest(published=published), self.windows_writer():
                writer = self.approved_writer()
                if published:
                    writer.refresh(self.rows)
                self.target.rename(self.root / f"previous-{published}")
                self.target.write_text("another file")
                self.assert_recovered(writer.refresh_with_recovery(self.rows))
                self.assertEqual(self.target.read_text(), "another file")

    def test_changed_dacl_or_missing_identity_never_becomes_the_new_baseline(self):
        self.target.unlink()
        with self.windows_writer():
            self.writer.refresh([])
            prior = win_transcript.replacement_candidate(self.target)
            snapshot = win_transcript._snapshot

            def changed(fd):
                actual = snapshot(fd)
                if actual.identity == prior.identity:
                    return replace(actual, dacl=b"unexpected")
                return actual

            with patch("win_transcript._snapshot", side_effect=changed):
                self.assert_recovered(self.writer.refresh_with_recovery(self.rows))
                self.assertEqual(self.target.read_text(), "")
            self.target.unlink()
            self.assert_recovered(self.writer.refresh_with_recovery(self.rows))
            self.assertFalse(self.target.exists())

    def test_shared_dacl_is_copied_from_approval_and_checked_on_the_new_handle(self):
        expected = win_transcript.TranscriptTarget((1, 5), b"user", b"approved", True)
        saved = replace(expected, identity=(1, 6))
        api = Mock()
        api.SetSecurityInfo.return_value = 0
        with (
            patch.object(ctypes, "WinDLL", create=True, return_value=api),
            patch("win_transcript._handle", return_value=123),
            patch("win_transcript._snapshot", side_effect=[saved, replace(saved, dacl=b"other")]),
        ):
            self.assertEqual(win_transcript._preserve_access(7, expected), saved)
            handle, kind, flags, _, _, acl, _ = api.SetSecurityInfo.call_args.args
            self.assertEqual((handle, kind, flags, acl.value), (123, 1, 0x80000004, expected.dacl))
            with self.assertRaises(PermissionError):
                win_transcript._preserve_access(7, expected)

    def test_owner_or_encryption_mismatch_stops_before_displacement(self):
        expected = win_transcript.TranscriptTarget((1, 5), b"user", b"private", True)
        for incompatible in (replace(expected, owner=b"other"), replace(expected, encrypted=True)):
            with (
                self.subTest(incompatible=incompatible),
                self.windows_writer(),
                patch("win_transcript._snapshot", return_value=expected),
                patch("win_transcript._open_target") as opened,
            ):
                writer = AtomicTranscriptWriter(str(self.target), replacement=incompatible)
                with self.assertRaises(PermissionError):
                    writer.refresh(self.rows)
                opened.assert_not_called()
                self.assertEqual(self.target.read_text(), "original")
                self.assertFalse(list(self.target.parent.glob("*.tmp")))

    def test_failed_replacement_discards_open_temp_and_restores_original(self):
        with self.windows_writer():
            rename, discard = win_transcript._rename, win_transcript._discard
            pending = []

            def fail_once(fd, path):
                if path == self.target and not pending:
                    pending.append(fd)
                    raise PermissionError
                rename(fd, path)

            def check_discard(fd):
                self.assertEqual(pending, [fd])
                os.fstat(fd)  # The pending file must still be open exclusively.
                discard(fd)

            with (
                patch("win_transcript._rename", side_effect=fail_once),
                patch("win_transcript._discard", side_effect=check_discard) as cleanup,
            ):
                self.assert_recovered(self.approved_writer().refresh_with_recovery(self.rows))
                cleanup.assert_called_once()
        self.assertEqual(self.target.read_text(), "original")
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_restore_does_not_overwrite_a_concurrent_save_and_reports_backup(self):
        with self.windows_writer():
            writer = self.approved_writer()
            rename = win_transcript._rename

            def intervene(fd, path):
                rename(fd, path)
                if path.suffix == ".bak":
                    self.target.write_text("concurrent save")

            with patch("win_transcript._rename", side_effect=intervene):
                with self.assertRaises(win_transcript.TranscriptBackupError) as raised:
                    writer.refresh(self.rows)
            self.assert_recovered(writer.refresh_with_recovery(self.rows))
        backup, = self.target.parent.glob("*.bak")
        self.assertIn(str(backup), str(raised.exception))
        self.assertEqual(self.target.read_text(), "concurrent save")
        self.assertEqual(backup.read_text(), "original")

    def test_backup_cleanup_failure_reports_path_and_keeps_new_transcript(self):
        with self.windows_writer(), patch("win_transcript._discard", side_effect=PermissionError("locked")):
            writer = self.approved_writer()
            with self.assertRaises(win_transcript.TranscriptBackupError) as raised:
                writer.refresh(self.rows)
        backup, = self.target.parent.glob("*.bak")
        self.assertEqual(str(raised.exception), writer.backup_error)
        self.assertIn(str(backup), str(raised.exception))
        self.assertEqual(backup.read_text(), "original")
        self.assertIn("test", self.target.read_text())

    def test_replacement_refuses_extra_streams_before_moving_the_original(self):
        api = Mock()

        def stream_info(handle, kind, buffer, size):
            self.assertEqual(kind, 7)
            name = "::$DATA".encode("utf-16-le")
            header = (ctypes.c_uint32 * 2).from_buffer(buffer)
            header[0], header[1] = offset, len(name)
            ctypes.memmove(ctypes.addressof(buffer) + 24, name, len(name))
            return True

        api.GetFileInformationByHandleEx.side_effect = stream_info
        with patch("win_transcript._handle", return_value=123):
            offset = 0
            win_transcript._check_streams(api, 7)
            offset = 40
            with self.assertRaisesRegex(PermissionError, "additional data streams"):
                win_transcript._check_streams(api, 7)

    def test_cleanup_failure_clears_pending_text_before_close(self):
        with (
            self.windows_writer(),
            patch("win_transcript._rename", side_effect=FileExistsError),
            patch("win_transcript._discard", side_effect=PermissionError),
        ):
            with self.assertRaises(win_transcript.TranscriptBackupError):
                self.writer.refresh(self.rows)
        pending, = self.target.parent.glob("*.tmp")
        self.assertEqual(pending.read_bytes(), b"")
        self.assertEqual(self.target.read_text(), "original")

    def test_rename_uses_open_handle_and_never_overwrites(self):
        kernel = Mock()
        handle = ctypes.c_void_p(123)
        with (
            patch.object(ctypes, "WinDLL", create=True, return_value=kernel),
            patch("win_transcript._handle", return_value=handle),
        ):
            win_transcript._rename(3, self.target)
        actual, operation, buffer, size = kernel.SetFileInformationByHandle.call_args.args
        self.assertEqual((actual, operation, size), (handle, 3, len(buffer)))
        info = win_transcript._RenameInfo.from_buffer(buffer)
        self.assertEqual(info.replace, 0)
        start = win_transcript._RenameInfo.name.offset
        self.assertEqual(buffer[start:start + info.length].decode("utf-16-le"), str(self.target))

    def test_private_first_save_preserves_a_concurrent_file_and_recovers(self):
        target = self.target.with_name("private.txt")
        writer = AtomicTranscriptWriter(str(target))
        with (
            self.windows_writer(),
            patch.object(deployment_policy, "current", return_value=deployment_policy.Policy(private_transcripts=True)),
            patch.object(deployment_policy, "private_transcript_dir", return_value=target.parent),
        ):
            rename = win_transcript._rename

            def intervene(fd, path):
                if path == target:
                    target.write_text("other meeting", encoding="utf-8")
                rename(fd, path)

            with patch("win_transcript._rename", side_effect=intervene):
                self.assert_recovered(writer.refresh_with_recovery(self.rows))
        self.assertEqual(target.read_text(encoding="utf-8"), "other meeting")

    @unittest.skipUnless(os.name == "nt", "Requires Windows ACLs and sharing modes")
    def test_windows_permissions_survive_publication_and_locked_file_recovery(self):
        import msvcrt

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        sid = win_transcript._user_sid(advapi, kernel)

        def security(file):
            return win_transcript._security(msvcrt.get_osfhandle(file.fileno()), advapi, kernel)

        def verify_private(file):
            self.assertIn(security(file), [f"O:{sid}D:{flags}(A;;FA;;;{sid})" for flags in ("P", "PAI")])

        # Make the target's DACL distinct from the private temporary file's DACL.
        original = f"D:P(A;;FA;;;{sid})(A;;FA;;;SY)"
        descriptor = ctypes.c_void_p()
        self.assertTrue(advapi.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            original, 1, ctypes.byref(descriptor), None
        ))
        try:
            self.assertTrue(advapi.SetFileSecurityW(str(self.target), 4, descriptor))
        finally:
            kernel.LocalFree(descriptor)
        with self.target.open("rb") as file:
            before = security(file)

        def write(file, rows):
            self.assertFalse(os.get_inheritable(file.fileno()))
            verify_private(file)
            AtomicTranscriptWriter._write_rows(file, rows)

        self.writer = self.approved_writer()
        with patch.object(self.writer, "_write_rows", side_effect=write):
            self.writer.refresh(self.rows)
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])
        with self.target.open("rb") as locked, patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)}):
            self.assertEqual(security(locked), before)
            self.assertIn(b"test", locked.read())
            recovery = self.writer.refresh_with_recovery(self.rows)
        self.assertFalse(recovery.is_relative_to(self.target.parent))
        with recovery.open("rb") as file:
            verify_private(file)
            self.assertIn(b"test", file.read())
