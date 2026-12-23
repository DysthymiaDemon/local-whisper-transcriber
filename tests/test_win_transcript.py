import ctypes
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import win_transcript
from transcriber_engine import AtomicTranscriptWriter, TranscriptStore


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
    def windows_writer(self, replace, error_code=0):
        kernel = Mock()
        kernel.ReplaceFileW.side_effect = replace
        local = self.root / "local"
        local.mkdir(exist_ok=True)
        with (
            patch.object(ctypes, "WinDLL", create=True, return_value=kernel),
            patch.object(ctypes, "get_last_error", create=True, return_value=error_code),
            patch.object(ctypes, "WinError", create=True, return_value=OSError(f"WinError {error_code}")),
            patch("transcriber_engine.os", wraps=os) as windows,
            patch("win_storage.private_runtime_root", return_value=local),
            patch("win_transcript.private_temp", side_effect=lambda folder: tempfile.mkstemp(dir=folder)),
        ):
            windows.name = "nt"
            yield kernel.ReplaceFileW

    @staticmethod
    def replace_successfully(target, temporary, backup, *_):
        os.replace(target, backup)
        os.replace(temporary, target)
        return 1

    def test_replacement_preserves_acl_flags_and_removes_backup(self):
        with self.windows_writer(self.replace_successfully) as replace:
            self.writer.refresh(self.rows)
        replace.assert_called_once()
        target, temporary, backup, flags, exclude, reserved = replace.call_args.args
        self.assertEqual((target, flags, exclude, reserved), (str(self.target), 0, None, None))
        self.assertEqual(Path(backup).parent, self.target.parent)
        self.assertRegex(Path(backup).name, r"^\.[0-9a-f]{32}\.bak$")
        self.assertNotEqual(temporary, backup)
        self.assertIn("test", self.target.read_text())
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_failed_replacement_preserves_original_and_recovers_outside_share(self):
        for error_code in (5, 1175, 1176, 1177):
            def fail(target, temporary, backup, *_):
                if error_code == 1177:
                    os.replace(target, backup)
                elif error_code == 1176 and backup is None:
                    os.unlink(target)  # Documented behavior without a backup path.
                return 0

            with self.subTest(error_code=error_code), self.windows_writer(fail, error_code) as replace:
                saved = self.writer.refresh_with_recovery(self.rows)
                replace.assert_called_once()
                self.assertEqual(self.target.read_text(), "original")
                self.assertEqual(list(self.target.parent.iterdir()), [self.target])
                self.assertTrue(saved.is_relative_to(self.root / "local"))
                self.assertIn("test", saved.read_text())

    def test_restore_does_not_overwrite_a_concurrent_save_and_reports_backup(self):
        def fail(target, temporary, backup, *_):
            os.replace(target, backup)
            Path(target).write_text("concurrent save")
            return 0

        with self.windows_writer(fail, 1177) as replace:
            with patch("win_transcript.os", wraps=os) as windows:
                windows.rename.side_effect = FileExistsError
                with self.assertRaises(win_transcript.TranscriptBackupError) as raised:
                    self.writer.refresh(self.rows)
            saved = self.writer.refresh_with_recovery(self.rows)
            replace.assert_called_once()
            self.assertTrue(saved.is_relative_to(self.root / "local"))
            self.assertIn("test", saved.read_text())
        backup = Path(replace.call_args.args[2])
        windows.rename.assert_called_once_with(backup, self.target)
        self.assertIn(str(backup), str(raised.exception))
        self.assertEqual(self.target.read_text(), "concurrent save")
        self.assertEqual(backup.read_text(), "original")

    def test_backup_cleanup_failure_reports_path_and_keeps_new_transcript(self):
        unlink = Path.unlink

        def remove_unless_backup(path, **kwargs):
            if path.suffix == ".bak":
                raise PermissionError("locked")
            unlink(path, **kwargs)

        with (
            self.windows_writer(self.replace_successfully) as replace,
            patch.object(Path, "unlink", remove_unless_backup),
        ):
            with self.assertRaises(win_transcript.TranscriptBackupError) as raised:
                self.writer.refresh(self.rows)
        backup = Path(replace.call_args.args[2])
        self.assertEqual(str(raised.exception), self.writer.backup_error)
        self.assertIn(str(backup), str(raised.exception))
        self.assertEqual(backup.read_text(), "original")
        self.assertIn("test", self.target.read_text())

    def test_new_target_created_during_publication_is_never_overwritten(self):
        temporary = self.root / "pending"
        temporary.write_text("test")
        new_path = self.target.with_name("new.txt")
        with patch("win_transcript.os.rename", side_effect=FileExistsError) as rename, patch.object(
            ctypes, "WinDLL", create=True
        ) as api:
            with self.assertRaises(FileExistsError):
                win_transcript.publish(str(temporary), new_path)
        rename.assert_called_once_with(str(temporary), new_path)
        api.assert_not_called()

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
