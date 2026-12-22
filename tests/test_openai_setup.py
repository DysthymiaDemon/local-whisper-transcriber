import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import bootstrap_launcher as setup
import model_integrity as integrity
import model_picker as picker
import openai_models as models


class HardwareTests(unittest.TestCase):
    def test_recommendations(self):
        for cpu, threads, ram, gpu, forced, expected in (
            ("Ryzen", 12, 32, "AMD Radeon(TM) Graphics", False, "openai-turbo"),
            ("Core", 8, 16, "NVIDIA RTX", False, "openai-turbo"),
            ("Core", 8, 15, "Intel UHD", False, "openai-small-en"),
            ("Core", 7, 16, "Intel UHD", False, "openai-small-en"),
            ("", 16, 32, "", False, "openai-small-en"),
            ("", 0, 0, "", False, "openai-small-en"),
            ("Core", 12, 8, "Intel(R) Iris(R) Xe Graphics", False, "intel-openvino"),
            ("Core", 8, 16, "Intel(R) Arc(TM) Graphics", False, "intel-openvino"),
            ("Core", 8, 16, "Intel Arc A770", True, "openai-turbo"),
        ):
            with self.subTest(gpu=gpu, ram=ram, threads=threads):
                pc = picker.Hardware(cpu, threads, ram, (gpu,), forced)
                self.assertEqual(picker.recommendation(pc)[0], expected)
                self.assertEqual(picker.recommendation(pc, "cpu-only")[0], "cpu-only")

    def test_no_shell_fallback(self):
        with patch.object(setup, "_gpu_names_cache", None), patch.object(
            setup, "enumerate_display_adapters", return_value=[]
        ), patch.object(setup.subprocess, "run", side_effect=AssertionError("unexpected command")):
            self.assertEqual(setup.detect_windows_gpu_names(), [])

    def test_picker_has_one_badge_and_allows_manual_override(self):
        import tkinter as tk

        try:
            window = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(str(exc))
        window.withdraw()
        self.addCleanup(window.destroy)
        choices = []
        pc = picker.Hardware("Ryzen", 12, 32, ("AMD Radeon",))
        picker.build_picker(window, pc, setup.MODEL_CHOICES, None, choices.append)
        widgets = [window]
        for widget in widgets:
            widgets.extend(widget.winfo_children())
        buttons = [w for w in widgets if isinstance(w, tk.Radiobutton)]
        self.assertEqual(len(buttons), 4)
        self.assertEqual(sum(isinstance(w, tk.Label) and w["text"] == "Recommended" for w in widgets), 1)
        self.assertEqual(choices, [setup.TURBO_BACKEND])
        buttons[-1].invoke()
        self.assertEqual(choices, [setup.TURBO_BACKEND])
        buttons[1].invoke()
        self.assertIs(choices[-1], setup.SMALL_BACKEND)


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.addCleanup(setup.set_install_backend, None)
        setup.set_install_backend(setup.CPU_BACKEND)
        setup.ensure_portable_layout(self.root, ROOT)
        self.config = self.root / "config.json"
        self.spec = setup.TURBO_BACKEND.model_downloads[0]
        setup.set_install_backend(setup.TURBO_BACKEND)

    def test_conversion_resources_and_manifest_are_in_sync(self):
        manifest = integrity.load_model_manifest(ROOT / "resources")
        self.assertEqual(set(integrity.SETUP_MODEL_REPOS.values()), set(manifest))
        for b in setup.MODEL_CHOICES:
            spec = b.model_downloads[0]
            self.assertEqual(integrity.managed_model_repo(self.root / spec.target_subdir, self.root), spec.repo_id)
        for c in models.CHECKPOINTS.values():
            entry = manifest[c.model_id]
            self.assertEqual(entry["revision"], c.digest)
            self.assertEqual(set(entry["files"]), {"model.bin", "config.json", "vocabulary.json",
                                                   "preprocessor_config.json", "tokenizer.json"})
            recipe = ROOT / "resources" / (c.name + ".zlib")
            self.assertEqual(integrity.file_sha256(recipe), entry["recipe_sha256"])
            raw = json.loads(zlib.decompress(recipe.read_bytes()))
            self.assertEqual(raw["source"], c.digest)
            self.assertEqual(raw["dims"]["n_mels"], 128 if c == models.TURBO else 80)
            self.assertEqual(len(raw["tensors"]), 587 if c == models.TURBO else 479)
            for offset, shape, strides in raw["tensors"].values():
                self.assertGreaterEqual(offset, 0)
                self.assertLessEqual(offset + 2 * (1 + sum((n - 1) * s for n, s in zip(shape, strides))), c.size)

    def test_source_and_recipe_are_verified_before_parsing(self):
        source = self.root / "checkpoint"
        source.write_bytes(b"bad")
        dummy = models.Checkpoint("test", 3, hashlib.sha256(b"abc").hexdigest())
        recipe = self.root / "recipe"
        with self.assertRaisesRegex(RuntimeError, "checkpoint"):
            models.convert(dummy, source, self.root, recipe, "")
        source.write_bytes(b"abc")
        recipe.write_bytes(b"bad")
        with self.assertRaisesRegex(RuntimeError, "resource"):
            models.convert(dummy, source, self.root, recipe, "")

    def test_invalid_responses(self):
        for status, size, body in [(403, "3", b"abc"), (200, "5", b"abc"), (200, "", b"ab"), (200, "", b"abcd")]:
            with self.subTest(status=status, size=size, body=body):
                response = io.BytesIO(body)
                response.status = status
                response.headers = {"Content-Length": size}
                path = self.root / "download"
                path.unlink(missing_ok=True)
                with patch.object(models.urllib.request, "build_opener") as opener:
                    opener.return_value.open.return_value = response
                    with self.assertRaises(RuntimeError):
                        models.download(models.Checkpoint("test", 3, "abc"), path, lambda _: None)

    def test_redirect_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "redirect"):
            models._NoRedirect().redirect_request()

    def test_failed_direct_download_preserves_config_and_cleans_partial_file(self):
        before = self.config.read_bytes()

        def interrupted(checkpoint, path, progress, bundle):
            path.write_bytes(b"partial")
            raise ConnectionError("disconnect")

        with patch.object(setup, "configure_download_tls"), patch.object(models, "download", interrupted), \
             patch.object(setup, "fetch_model_repo_size", side_effect=AssertionError("Hugging Face contacted")):
            with self.assertRaisesRegex(ConnectionError, "disconnect"):
                setup.download_default_models(self.root, lambda _: None)
        self.assertEqual(before, self.config.read_bytes())
        self.assertFalse(list(self.root.rglob("*.pt")))
        self.assertFalse((self.root / self.spec.target_subdir / "MODEL_SOURCE.json").exists())

    def test_insufficient_space_fails_before_network(self):
        with patch.object(setup.shutil, "disk_usage", return_value=Mock(free=100)), \
             patch.object(models, "download", side_effect=AssertionError("network")):
            with self.assertRaisesRegex(RuntimeError, "disk space"):
                setup.download_default_models(self.root, lambda _: None)

    def test_switched_model_skips_only_verified_local_copy(self):
        target = self.root / self.spec.target_subdir
        target.mkdir(parents=True)
        for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json"):
            (target / name).write_bytes(b"{}")
        self.assertFalse(setup.reusable_model(self.root, self.spec))
        integrity.write_model_source(target, self.spec.repo_id, models.TURBO.digest)
        self.assertFalse(setup.reusable_model(self.root, self.spec))
        with patch.object(setup, "verify_model_digests", return_value=[]), \
             patch.object(models, "download", side_effect=AssertionError("network")):
            self.assertEqual(setup.download_default_models(self.root, lambda _: None), [])

    def test_copy_failure_restores_previous_model(self):
        staging = self.root / "staged"
        staging.mkdir()
        for name in setup.model_manifest_entry(self.spec.repo_id)["files"]:
            (staging / name).write_bytes(b"model")
        target = self.root / self.spec.target_subdir
        target.mkdir(parents=True)
        (target / "previous").write_text("original")
        with patch.object(setup, "_model_folder_ready_at", return_value=True), \
             patch.object(setup, "verify_model_digests", return_value=["changed: model.bin"]):
            with self.assertRaisesRegex(RuntimeError, "verification"):
                setup.copy_staged_model_to_target(staging, target, self.spec)
        self.assertEqual((target / "previous").read_text(), "original")

    def test_persistence_and_custom_folder(self):
        for b in (setup.INTEL_OPENVINO_BACKEND, setup.VULKAN_TURBO, setup.TURBO_BACKEND,
                  setup.VULKAN_SMALL, setup.SMALL_BACKEND, setup.CPU_BACKEND):
            setup.apply_backend_config(self.config, b)
            self.assertIs(setup.configured_backend(self.root), b)
            self.assertTrue(setup.config_uses_backend(self.root, b))
            if b is not setup.INTEL_OPENVINO_BACKEND:
                self.assertEqual(json.loads(self.config.read_text())["chunk_seconds"], 15)
        self.config.write_text('{"whisper_model_dir":"models/my-model","device":"cpu"}')
        self.assertIsNone(setup.configured_backend(self.root))

    def test_config_write_is_atomic(self):
        before = self.config.read_bytes()
        with patch.object(os, "replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                setup.apply_backend_config(self.config, setup.TURBO_BACKEND)
        self.assertEqual(self.config.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
