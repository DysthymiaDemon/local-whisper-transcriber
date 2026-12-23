"""CPU-only CI coverage for AMD setup, worker boundaries, and in-session recovery."""
import ctypes
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import bootstrap_launcher as setup
import model_picker
import openai_models
import vulkan_assets as assets
import vulkan_model as runtime
import vulkan_worker as worker
import win_storage


def hardware(ram=32, force=False, loader=True, adapter="AMD Radeon(TM) Graphics"):
    return model_picker.Hardware("Ryzen", 12, ram, (adapter,), force, loader)


class VulkanSetupTests(unittest.TestCase):
    def test_hardware_and_installed_priority(self):
        for pc, expected in (
            (hardware(), "vulkan-turbo"), (hardware(16), "vulkan-turbo"),
            (hardware(8), "vulkan-small-en"), (hardware(4), "openai-small-en"),
            (hardware(loader=False), "openai-turbo"), (hardware(force=True), "openai-turbo"),
            (hardware(adapter="Other GPU"), "openai-turbo"),
        ):
            self.assertEqual(model_picker.recommendation(pc)[0], expected)
            with_cpu = expected if expected.startswith("vulkan-") else "openai-turbo"
            self.assertEqual(model_picker.recommendation(pc, "openai-turbo")[0], with_cpu)
        self.assertEqual(model_picker.recommendation(hardware(force=True), "vulkan-turbo")[0], "openai-turbo")

    def test_installed_cpu_does_not_hide_radeon_recommendation(self):
        for installed in ("openai-turbo", "openai-small-en", "cpu-only"):
            key, reason = model_picker.recommendation(hardware(), installed)
            self.assertEqual(key, "vulkan-turbo")
            self.assertIn("Radeon", reason)
        self.assertEqual(model_picker.recommendation(hardware(), "vulkan-small-en")[0], "vulkan-small-en")

    def test_radeon_picker_recommends_turbo_and_cpu_is_selectable(self):
        import tkinter as tk

        try:
            window = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        window.withdraw()
        self.addCleanup(window.destroy)
        selections = []
        model_picker.build_picker(window, hardware(), setup.MODEL_CHOICES, "openai-turbo", selections.append)
        widgets = [window]
        for w in widgets:
            widgets.extend(w.winfo_children())
        buttons = {w["value"]: w for w in widgets if isinstance(w, tk.Radiobutton)}
        badges = [w.master for w in widgets if isinstance(w, tk.Label) and w["text"] == "Recommended"]
        self.assertEqual(badges, [buttons["vulkan-turbo"].master])
        self.assertTrue(any(isinstance(w, tk.Label) and "Installed" in w["text"]
                            for w in buttons["openai-turbo"].master.winfo_children()))
        self.assertEqual(selections, [setup.VULKAN_TURBO])
        buttons["vulkan-small-en"].invoke()
        self.assertIs(selections[-1], setup.VULKAN_SMALL)
        buttons["openai-turbo"].invoke()
        self.assertIs(selections[-1], setup.TURBO_BACKEND)
        self.assertTrue(model_picker.already_installed("openai-turbo", "vulkan-turbo"))
        self.assertFalse(model_picker.already_installed("vulkan-turbo", "openai-turbo"))

    def test_package_rejected_before_extraction(self):
        def corrupt(url, size, path, progress, ca_bundle):
            path.write_bytes(b"not approved")

        with tempfile.TemporaryDirectory() as tmp, patch.object(openai_models, "download_exact", corrupt):
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                assets.install_runtime(Path(tmp))
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_runtime_extraction_allowlist_and_dll_verification(self):
        source = io.BytesIO()
        with zipfile.ZipFile(source, "w") as archive:
            for name in assets.LIBRARIES:
                archive.writestr("build/win-x64/" + name, b"changed")
            archive.writestr("build/win-x64/extra.dll", b"ignored")

        def download(url, size, path, progress, ca_bundle):
            path.write_bytes(source.getvalue())

        digest = hashlib.sha256(source.getvalue()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp, patch.object(openai_models, "download_exact", download), \
                patch.object(assets, "PACKAGE_SHA256", digest):
            with self.assertRaisesRegex(RuntimeError, "files failed"):
                assets.install_runtime(Path(tmp))
            self.assertEqual({p.name for p in (Path(tmp) / "vulkan").iterdir()}, set(assets.LIBRARIES))

    def test_failed_nuget_preserves_cpu_and_does_not_download_model(self):
        self.addCleanup(setup.set_install_backend, None)
        setup.set_install_backend(setup.VULKAN_TURBO)
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup, "configure_download_tls"), \
                patch.object(assets, "install_runtime", side_effect=OSError("403")), \
                patch.object(openai_models, "download") as download:
            root = Path(tmp)
            target = root / "models/openai-turbo"
            target.mkdir(parents=True)
            original = target / "model.bin"
            original.write_bytes(b"previous")
            with self.assertRaisesRegex(RuntimeError, "NuGet"):
                setup.download_default_models(root, lambda _: None)
            self.assertEqual(original.read_bytes(), b"previous")
            download.assert_not_called()

    def test_cpu_install_does_not_require_vulkan_but_gpu_reuse_does(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(setup, "verify_model_digests", return_value=[]):
            for cpu, gpu in ((setup.TURBO_BACKEND, setup.VULKAN_TURBO), (setup.SMALL_BACKEND, setup.VULKAN_SMALL)):
                self.assertEqual(setup.verify_install_files(Path(tmp), cpu.model_downloads[0]), [])
                problems = setup.verify_install_files(Path(tmp), gpu.model_downloads[0])
                self.assertIn("missing: ggml.bin", problems)
                self.assertIn("missing: whisper.dll", problems)


class VulkanStagingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)}))
        self.workspace = self.root / "private"
        self.workspace.mkdir(mode=0o700)
        self.folder = self.root / "model"
        self.source = self.folder / "vulkan"
        self.source.mkdir(parents=True)
        self.names = (*assets.LIBRARIES, "ggml.bin")
        for name in self.names:
            (self.source / name).write_bytes(name.encode())
        digests = {name: hashlib.sha256(name.encode()).hexdigest() for name in self.names}
        self.digest = digests.pop("ggml.bin")
        self.enterContext(patch.dict(assets.LIBRARIES, digests))
        self.load = self.enterContext(patch.object(ctypes, "CDLL"))

    def start(self):
        return worker.Whisper(self.folder, self.digest, 8, self.workspace)

    def test_worker_rejects_missing_files_before_native_load(self):
        (self.source / "whisper.dll").unlink()
        with self.assertRaisesRegex(RuntimeError, "missing or changed"):
            self.start()
        self.load.assert_not_called()

    def test_native_calls_use_only_verified_copies_even_if_every_source_file_changes(self):
        lib = Mock()
        lib.whisper_log_set.side_effect = lambda callback, _: callback(1, b"using Vulkan0 backend", None)
        observed = []

        def load(path, *, winmode):
            self.assertEqual(winmode, 0x800)
            if not observed:
                for name in self.names:
                    (self.source / name).write_bytes(b"changed")
            observed.append(Path(path))
            return lib

        self.load.side_effect = load
        with patch.object(worker, "radeon_device", return_value=(0, b"Vulkan0", "Radeon")):
            self.start()
        observed.append(Path(lib.whisper_init_from_file_with_params.call_args.args[0].decode()))
        self.assertEqual(observed, [self.workspace / "vulkan" / name for name in self.names])
        self.assertEqual([p.read_bytes() for p in observed], [n.encode() for n in self.names])

    def test_changed_copy_rejected_before_any_native_load(self):
        copy = assets._copy_asset

        def corrupt(src, dst, limit):
            copy(src, dst, limit)
            if dst.name == "ggml.bin":
                dst.write_bytes(b"changed")

        with patch.object(assets, "_copy_asset", corrupt), self.assertRaisesRegex(RuntimeError, "changed"):
            self.start()
        self.load.assert_not_called()

    def test_workspace_cannot_be_reused_or_redirected(self):
        (self.workspace / "vulkan").mkdir()
        with self.assertRaises(FileExistsError):
            self.start()
        with patch.dict(os.environ, {"LOCALAPPDATA": str(self.folder)}), self.assertRaisesRegex(RuntimeError, "Unsafe"):
            self.start()
        self.load.assert_not_called()

    def test_linked_workspace_rejected(self):
        link = self.root / "redirect"
        try:
            link.symlink_to(self.workspace, target_is_directory=True)
        except OSError as exc:
            self.skipTest(str(exc))
        self.workspace = link
        with self.assertRaisesRegex(RuntimeError, "Unsafe"):
            self.start()
        self.load.assert_not_called()

    @unittest.skipIf(os.name == "nt", "Windows uses an ACL instead of Unix permission bits")
    def test_shared_workspace_rejected(self):
        self.workspace.chmod(0o770)
        with self.assertRaisesRegex(RuntimeError, "Unsafe"):
            self.start()
        self.load.assert_not_called()

    def test_source_alias_and_oversized_file_rejected(self):
        src = self.source / "whisper.dll"
        (self.source / "alias").hardlink_to(src)
        with self.assertRaisesRegex(RuntimeError, "Invalid Vulkan file"):
            self.start()
        self.load.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "Invalid Vulkan file"):
            assets._copy_asset(self.source / "ggml.bin", self.workspace / "too-large", 1)
        self.assertFalse((self.workspace / "too-large").exists())

    def test_windows_volume_requires_local_disk_and_persistent_acls(self):
        with patch.object(ctypes, "WinDLL", create=True) as library:
            kernel = library.return_value
            kernel.GetDriveTypeW.return_value = 4  # DRIVE_REMOTE
            self.assertFalse(win_storage._local_acl_volume("drive"))
            kernel.GetDriveTypeW.return_value = 3
            kernel.GetVolumeInformationW.return_value = 1  # no ACL support
            self.assertFalse(win_storage._local_acl_volume("drive"))

            def acl_volume(*args):
                ctypes.cast(args[5], ctypes.POINTER(ctypes.c_uint32))[0] = 0x8
                return 1

            kernel.GetVolumeInformationW.side_effect = acl_volume
            self.assertTrue(win_storage._local_acl_volume("drive"))


class VulkanRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.profile = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cpu = Mock()
        self.cpu.transcribe.return_value = (["CPU result"], None)
        self.factory = Mock(return_value=self.cpu)
        self.proc = Mock()
        self.proc.stdin = io.BytesIO()
        self.proc.stdout = io.BytesIO(b'{"adapter":"AMD Radeon"}\n')
        self.close_job = Mock()
        for context in (
            patch.dict(os.environ, {"LOCAL_WHISPER_FORCE_CPU": "0", "LOCALAPPDATA": str(self.profile)}),
            patch.object(runtime, "managed_model_repo", return_value=openai_models.TURBO.model_id),
            patch.object(runtime, "load_model_manifest", return_value=setup.load_model_manifest(ROOT)),
            patch.object(runtime.subprocess, "CREATE_NO_WINDOW", 0, create=True),
            patch.object(runtime.subprocess, "Popen", return_value=self.proc),
            patch.object(runtime, "contain_process", return_value=42),
            patch.object(runtime, "close_job", self.close_job),
        ):
            self.enterContext(context)

    def make(self):
        model = runtime.VulkanModel(Path("test"), 8, self.factory)
        self.addCleanup(model.close)
        return model

    def test_force_cpu_and_custom_paths_never_start_worker(self):
        with patch.dict(os.environ, {"LOCAL_WHISPER_FORCE_CPU": "1"}):
            self.assertIn("CPU-only", self.make().fallback_reason)
        with patch.object(runtime, "managed_model_repo", return_value=None):
            self.assertIn("Custom", self.make().fallback_reason)
        runtime.subprocess.Popen.assert_not_called()

    def test_failed_job_does_not_send_model_or_audio(self):
        with patch.object(runtime, "contain_process", return_value=None):
            self.assertIn("isolate", self.make().fallback_reason)
        self.assertTrue(self.proc.stdin.closed and self.proc.stdout.closed)
        self.factory.assert_called_once()

    def test_damaged_vulkan_files_use_cpu(self):
        self.proc.stdout = io.BytesIO(b'{"error":"Vulkan files changed"}\n')
        self.assertIn("changed", self.make().fallback_reason)
        self.factory.assert_called_once()
        self.close_job.assert_called_with(42)
        self.assertEqual(list(self.profile.iterdir()), [])

    def test_no_private_profile_falls_back_before_sending_worker_setup(self):
        with patch.dict(os.environ, {"LOCALAPPDATA": ""}):
            self.assertIn("private local profile", self.make().fallback_reason)
        self.factory.assert_called_once()
        self.close_job.assert_called_with(42)

    def test_parent_removes_private_files_after_stopping_worker(self):
        model = self.make()
        workspace = Path(json.loads(self.proc.stdin.getvalue())["workspace"])
        self.assertEqual(workspace.parent, self.profile)
        (workspace / "locked.dll").write_bytes(b"fixture")
        self.proc.wait.side_effect = lambda **kwargs: self.assertTrue(workspace.is_dir())
        model.close()
        self.proc.wait.assert_called_once()
        self.assertFalse(workspace.exists())

    def test_timestamps_language_and_silent_warmup(self):
        row = {"text": "hello", "start": 0.25, "end": 1.5, "no_speech_prob": 0.0}
        reply = json.dumps({"segments": [row]}).encode() + b"\n"
        self.proc.stdout = io.BytesIO(self.proc.stdout.getvalue() + reply * 2)
        model = self.make()
        self.assertEqual(model.transcribe([0.0])[0], [])
        segments, _ = model.transcribe([0.5], language=None)
        self.assertEqual(vars(segments[0]), row)
        self.assertIn(b'"language": null', self.proc.stdin.getvalue())
        self.factory.assert_not_called()
        model.close()
        self.assertTrue(self.proc.stdin.closed and self.proc.stdout.closed)
        self.close_job.assert_called_with(42)

    def test_crash_retries_identical_window_once_and_stays_on_cpu(self):
        model = self.make()
        samples = [0.25, 0.5]
        self.assertEqual(model.transcribe(samples, language="en", beam_size=1)[0], ["CPU result"])
        self.cpu.transcribe.assert_called_once_with(samples, language="en", beam_size=1)
        self.assertIsNone(model.process)
        self.assertIn("stopped unexpectedly", model.fallback_reason)
        model.transcribe([0.75])
        self.factory.assert_called_once()

    def test_timeout_also_retries_on_cpu(self):
        model = self.make()
        with patch.object(model, "_exchange", side_effect=TimeoutError("GPU timeout")):
            self.assertEqual(model.transcribe([0.2])[0], ["CPU result"])
        self.assertIn("timeout", model.fallback_reason)
        self.close_job.assert_called_with(42)
