import base64
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = PROJECT_ROOT / "packaging" / "build_standalone_pyw.py"
LAUNCHER_PATH = PROJECT_ROOT / "Open Offline Meeting Transcriber.pyw"


def load_generator():
    spec = importlib.util.spec_from_file_location("build_standalone_pyw", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StandaloneLauncherTests(unittest.TestCase):
    def test_payload_contains_required_app_and_resource_files(self):
        generator = load_generator()

        payload = generator.build_payload(PROJECT_ROOT)
        files = payload["files"]

        self.assertEqual(set(files), set(generator.PAYLOAD_FILES))
        self.assertIn("app/bootstrap_launcher.py", files)
        self.assertIn("app/meeting_transcriber_gui.py", files)
        self.assertIn("app/transcriber_engine.py", files)
        self.assertIn("app/file_transcriber.py", files)
        self.assertIn("app/ui_helpers.py", files)
        self.assertIn("resources/requirements.txt", files)
        self.assertIn("resources/config.template.json", files)

    def test_committed_launcher_payload_is_current(self):
        generator = load_generator()

        def unpack(content):
            # zlib and zlib-ng can encode identical bytes differently. Verify the
            # digest, then compare both the complete source template and payload.
            prefix, body = content.split('PAYLOAD_SHA256 = "', 1)
            digest, body = body.split('"\nPAYLOAD_B64 = """\n', 1)
            encoded, suffix = body.split('\n""".strip()', 1)
            compressed = base64.b64decode(encoded.replace("\n", ""), validate=True)
            self.assertEqual(hashlib.sha256(compressed).hexdigest(), digest)
            return prefix, zlib.decompress(compressed), suffix

        expected = generator.generate(PROJECT_ROOT)
        actual = LAUNCHER_PATH.read_text(encoding="utf-8")

        self.assertEqual(unpack(actual), unpack(expected))

    def test_payload_is_line_ending_independent(self):
        generator = load_generator()
        generator.PAYLOAD_FILES = ("app/module.py",)
        with tempfile.TemporaryDirectory() as tmp:
            for newline in ("\n", "\r\n"):
                root = Path(tmp) / repr(newline)
                (root / "app").mkdir(parents=True)
                (root / "resources").mkdir()
                (root / "app" / "module.py").write_bytes(newline.join(["a = 1", "b = 2", ""]).encode())
            lf = generator.build_payload(Path(tmp) / repr("\n"))
            crlf = generator.build_payload(Path(tmp) / repr("\r\n"))

        self.assertEqual(lf, crlf)

    def test_payload_rejects_unlisted_files_in_both_release_folders(self):
        generator = load_generator()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in generator.PAYLOAD_FILES:
                file = root / name
                file.parent.mkdir(exist_ok=True)
                file.write_bytes(b"fixture")
            payload = generator.build_payload(root)
            for folder in ("app", "resources"):
                extra = root / folder / "config.json"
                extra.write_text("private")
                with self.assertRaisesRegex(RuntimeError, "Unexpected payload entry"):
                    generator.build_payload(root)
                extra.unlink()
            payload["files"]["app/unlisted.py"] = {}
            with self.assertRaisesRegex(RuntimeError, "manifest"):
                generator.render_launcher(payload)

    def test_payload_rejects_links_even_at_approved_paths(self):
        generator = load_generator()
        generator.PAYLOAD_FILES = ("app/module.py", "resources/data.txt")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "outside"
            source.write_text("fixture")
            for name in generator.PAYLOAD_FILES:
                (root / name).parent.mkdir()
            for name in generator.PAYLOAD_FILES:
                link = root / name
                try:
                    link.symlink_to(source)
                except OSError as exc:
                    self.skipTest(f"Cannot create symlinks: {exc}")
                with self.assertRaisesRegex(RuntimeError, "Linked payload path"):
                    generator.build_payload(root)
                link.unlink()

    def test_launcher_rejects_payload_paths_outside_install_root(self):
        namespace = {"__name__": "embedded_launcher"}
        exec(LAUNCHER_PATH.read_text(encoding="utf-8"), namespace)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel_path in ("../escape.py", "app/../../escape.py", "C:/Windows/escape.py"):
                with self.assertRaises(RuntimeError):
                    namespace["write_payload_file"](root, rel_path, "", "")
            self.assertFalse((root.parent / "escape.py").exists())

    def test_launcher_targets_python_313(self):
        content = LAUNCHER_PATH.read_text(encoding="utf-8")

        self.assertEqual(content.splitlines()[0], "#! python3.13 -I")
        self.assertIn("REQUIRED_PYTHON = (3, 13)", content)

    def test_launcher_refuses_other_python_before_extracting(self):
        namespace = {"__name__": "embedded_launcher"}
        exec(LAUNCHER_PATH.read_text(encoding="utf-8"), namespace)
        namespace["REQUIRED_PYTHON"] = (3, 11)
        shown = []
        namespace["show_error"] = lambda title, message: shown.append(message)
        namespace["initialize_app"] = lambda root: self.fail("extracted under the wrong Python")

        self.assertEqual(namespace["main"]([]), 1)
        self.assertEqual(len(shown), 1)
        self.assertIn("64-bit Python 3.11", shown[0])
        self.assertIn(sys.executable, shown[0])

    def test_launcher_keeps_logs_in_private_install(self):
        content = LAUNCHER_PATH.read_text(encoding="utf-8")

        self.assertIn('os.environ["LOCAL_WHISPER_LOG_ROOT"] = str(install_root)', content)

    def test_readme_publishes_the_current_launcher_checksum(self):
        digest = hashlib.sha256(LAUNCHER_PATH.read_bytes()).hexdigest()
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

        self.assertIn(f"`Open Offline Meeting Transcriber.pyw` SHA-256: `{digest}`", readme)

    def test_launcher_bytes_are_not_changed_by_git_line_endings(self):
        attributes = (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")

        self.assertIn("*.pyw -text", attributes)
        self.assertNotIn(b"\r\n", LAUNCHER_PATH.read_bytes())

    def test_no_gpu_trial_launcher_is_generated(self):
        generator = load_generator()

        self.assertFalse(hasattr(generator, "generate_gpu_trial"))
        self.assertNotIn("LOCAL_WHISPER_GPU_TRIAL", LAUNCHER_PATH.read_text(encoding="utf-8"))

    def test_launcher_embeds_intel_large_v3_turbo_int8_model(self):
        namespace = {"__name__": "embedded_launcher"}
        exec(LAUNCHER_PATH.read_text(encoding="utf-8"), namespace)
        payload = namespace["decode_payload"]()
        encoded = payload["files"]["app/bootstrap_launcher.py"]["data"]
        content = base64.b64decode(encoded).decode("utf-8")

        self.assertIn("OpenVINO/whisper-large-v3-turbo-int8-ov", content)
        self.assertIn('"compute_type": "int8"', content)
        self.assertIn('"chunk_seconds": 8.0', content)
        self.assertNotIn("OpenVINO/whisper-small-fp16-ov", content)

    def test_launcher_does_not_force_huggingface_offline_before_bootstrap(self):
        content = LAUNCHER_PATH.read_text(encoding="utf-8")
        before_import = content.split("from bootstrap_launcher import run_bootstrap", maxsplit=1)[0]

        self.assertNotIn("HF_HUB_OFFLINE", before_import)
        self.assertNotIn("TRANSFORMERS_OFFLINE", before_import)
        self.assertNotIn("HF_DATASETS_OFFLINE", before_import)

    def test_runtime_launch_still_forces_huggingface_offline(self):
        content = (PROJECT_ROOT / "app" / "bootstrap_launcher.py").read_text(encoding="utf-8")

        launch_source = content.split("def launch_gui(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("enforce_offline()", launch_source)
        self.assertNotIn("os.environ.setdefault(\"HF_HUB_OFFLINE\"", content)

    def test_copy_buttons_show_temporary_copied_feedback(self):
        content = (PROJECT_ROOT / "app" / "meeting_transcriber_gui.py").read_text(encoding="utf-8")

        self.assertIn("self.copy_button.clicked.connect(lambda: self._copy_transcript(self.copy_button))", content)
        self.assertIn(
            "self.copy_footer_button.clicked.connect(lambda: self._copy_transcript(self.copy_footer_button))",
            content,
        )
        self.assertIn('button.setText("✓ Copied!")', content)
        self.assertIn('button.setStyleSheet("QPushButton { color: #2e7d32; }")', content)
        self.assertIn("QTimer.singleShot(1500, restore)", content)
        self.assertIn("self._copy_feedback_tokens", content)

    def test_gui_keeps_transcription_draining_on_stop_and_close(self):
        content = (PROJECT_ROOT / "app" / "meeting_transcriber_gui.py").read_text(encoding="utf-8")

        self.assertIn('self.status_label.setText("Finishing transcription")', content)
        self.assertIn('self._append_log("Finishing transcription before closing. Wait for Stopped.")', content)
        self.assertIn("event.ignore()", content)
        self.assertNotIn("engine.stop()\n        event.accept()", content)

    def test_direct_launch_ignores_siblings_and_uses_private_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            copied_launcher = folder / LAUNCHER_PATH.name
            shutil.copy2(LAUNCHER_PATH, copied_launcher)
            local = folder / "Local App Data"
            local.mkdir()
            for module in ("argparse", "hashlib", "subprocess", "__future__"):
                (folder / (module + ".py")).write_text("# Empty sibling, not a standard library module")

            result = subprocess.run(
                [sys.executable, str(copied_launcher), "--init-only"],
                cwd=folder,
                env={**os.environ, "PYTHONPATH": str(folder), "LOCALAPPDATA": str(local)},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            app_root = local / "OfflineMeetingTranscriber"
            self.assertFalse((folder / "OfflineMeetingTranscriber").exists())
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()), app_root.resolve())
            self.assertTrue((app_root / "app" / "bootstrap_launcher.py").is_file())
            self.assertTrue((app_root / "resources" / "requirements.txt").is_file())
            self.assertTrue((app_root / "config.json").is_file())
            self.assertTrue((app_root / "models" / "faster-whisper").is_dir())
            self.assertFalse((app_root / "models" / "speechbrain-ecapa").exists())
            self.assertTrue((app_root / "transcripts").is_dir())

    def test_isolated_launch_ignores_folder_named_like_app(self):
        with tempfile.TemporaryDirectory() as tmp:
            app_root = Path(tmp) / "OfflineMeetingTranscriber"
            app_root.mkdir()
            copied_launcher = app_root / LAUNCHER_PATH.name
            shutil.copy2(LAUNCHER_PATH, copied_launcher)

            local = Path(tmp) / "local"
            result = subprocess.run(
                [sys.executable, "-I", str(copied_launcher), "--init-only"],
                env={**os.environ, "LOCALAPPDATA": str(local)},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()), (local / "OfflineMeetingTranscriber").resolve())
            self.assertFalse((app_root / "app").exists())

    def test_init_only_honors_install_root_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            copied_launcher = folder / LAUNCHER_PATH.name
            target_root = folder / "custom-install"
            shutil.copy2(LAUNCHER_PATH, copied_launcher)

            result = subprocess.run(
                [sys.executable, str(copied_launcher), "--init-only", "--install-root", str(target_root)],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()), target_root.resolve())
            self.assertTrue((target_root / "resources" / "config.template.json").is_file())


if __name__ == "__main__":
    unittest.main()
