import hashlib
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import model_integrity  # noqa: E402
import transcriber_engine  # noqa: E402
from model_integrity import (  # noqa: E402
    MODEL_SOURCE_FILE,
    SETUP_MODEL_REPOS,
    ModelIntegrityError,
    managed_model_repo,
    verify_managed_model,
    write_model_source,
)
from transcriber_engine import EngineConfig, load_whisper_model, verified_model_repo  # noqa: E402

FILES = {"model.bin": b"weights", "config.json": b"{}", "tokenizer.json": b"{}", "vocabulary.json": b"[]"}
CPU_REPO = SETUP_MODEL_REPOS["faster-whisper"]
GPU_REPO = SETUP_MODEL_REPOS["openvino-whisper"]
REVISION = "a" * 40


def write_model(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in FILES.items():
        (folder / name).write_bytes(data)


class ManagedModelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # The default folders setup manages, found by location under the app root.
        self.model = self.root / "models" / "faster-whisper"
        self.gpu_model = self.root / "models" / "openvino-whisper"
        self.custom = self.root / "custom-whisper"
        for folder in (self.model, self.gpu_model, self.custom):
            write_model(folder)
        self.resources = self.root / "resources"
        self.resources.mkdir()
        entry = {"revision": REVISION, "files": {name: hashlib.sha256(data).hexdigest() for name, data in FILES.items()}}
        gpu_files = {}
        for name in transcriber_engine.OPENVINO_REQUIRED_MODEL_FILES:
            (self.gpu_model / name).write_bytes(b"ir")
            gpu_files[name] = hashlib.sha256(b"ir").hexdigest()
        manifest = {
            CPU_REPO: entry,
            GPU_REPO: {"revision": REVISION, "files": gpu_files},
            SETUP_MODEL_REPOS["openai-turbo"]: {**entry, "vulkan_sha256": "b" * 64},
        }
        (self.resources / "model_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for patcher in (
            patch.object(model_integrity, "default_resources_dir", return_value=self.resources),
            patch.dict(os.environ, {"LOCAL_WHISPER_APP_ROOT": str(self.root)}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        transcriber_engine.clear_whisper_model_cache()
        self.addCleanup(transcriber_engine.clear_whisper_model_cache)

    def test_setup_folders_are_managed_by_location(self):
        self.assertEqual(managed_model_repo(self.model), CPU_REPO)
        self.assertEqual(managed_model_repo(self.gpu_model), GPU_REPO)
        self.assertIsNone(managed_model_repo(self.custom))

    def test_custom_folder_is_not_checked(self):
        self.assertIsNone(verify_managed_model(self.custom))
        write_model_source(self.custom, "someone/else")
        self.assertIsNone(verify_managed_model(self.custom))

    def test_matching_managed_folder_passes(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        self.assertEqual(verify_managed_model(self.model), CPU_REPO)

    def test_default_folder_without_marker_is_refused(self):
        with self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
            verify_managed_model(self.model)
        (self.model / MODEL_SOURCE_FILE).write_text("not json", encoding="utf-8")
        with self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
            verify_managed_model(self.model)

    def test_invalid_or_oversize_marker_cannot_reach_inference(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        marker = self.model / MODEL_SOURCE_FILE
        oversized = marker.read_bytes() + b" " * model_integrity.MAX_MODEL_METADATA_BYTES
        config = EngineConfig(whisper_model_dir=str(self.model))
        for contents in (b"\xff", b"[" * 5000 + b"]" * 5000, oversized):
            with self.subTest(size=len(contents)), patch.object(transcriber_engine, "_create_whisper_model") as load:
                marker.write_bytes(contents)
                with self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
                    load_whisper_model(config)
                load.assert_not_called()

    def test_default_folder_with_unknown_model_marker_is_refused(self):
        write_model_source(self.model, "someone/else", REVISION)
        with self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
            verify_managed_model(self.model)

    def test_default_folder_with_the_other_models_marker_is_refused(self):
        write_model_source(self.gpu_model, CPU_REPO, REVISION)
        with self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
            verify_managed_model(self.gpu_model)
        write_model_source(self.model, GPU_REPO, REVISION)
        with self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
            verify_managed_model(self.model)

    def test_default_folder_with_another_or_no_revision_is_refused(self):
        for revision in ("b" * 40, ""):
            write_model_source(self.model, CPU_REPO, revision)
            with self.subTest(revision=revision), self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
                verify_managed_model(self.model)

    def test_changed_or_missing_file_is_refused(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        (self.model / "model.bin").write_bytes(b"weightz")
        with self.assertRaisesRegex(ModelIntegrityError, "changed: model.bin"):
            verify_managed_model(self.model)
        write_model_source(self.model, CPU_REPO, REVISION)
        (self.model / "config.json").unlink()
        with self.assertRaisesRegex(ModelIntegrityError, "missing: config.json"):
            verify_managed_model(self.model)

    def test_refused_files_clear_the_marker_so_setup_offers_repair(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        (self.model / "model.bin").write_bytes(b"weightz")
        with self.assertRaisesRegex(ModelIntegrityError, "reopen the app"):
            verify_managed_model(self.model)
        # Setup treats a default folder without a marker as needing a re-download.
        self.assertFalse((self.model / MODEL_SOURCE_FILE).exists())

    def test_managed_folder_without_readable_manifest_is_refused(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        (self.resources / "model_manifest.json").unlink()
        with self.assertRaises(ModelIntegrityError):
            verify_managed_model(self.model)
        # The folder is not at fault, so its marker stays.
        self.assertTrue((self.model / MODEL_SOURCE_FILE).exists())

    def test_default_folder_without_marker_is_refused_even_without_a_manifest_entry(self):
        (self.resources / "model_manifest.json").write_text(json.dumps({}), encoding="utf-8")
        with self.assertRaises(ModelIntegrityError):
            verify_managed_model(self.model)

    def link_folder(self, alias: Path, target: Path) -> None:
        if os.name == "nt":
            import _winapi

            if not hasattr(_winapi, "CreateJunction"):
                self.skipTest("Junctions are unavailable.")
            _winapi.CreateJunction(str(target), str(alias))
            self.addCleanup(alias.rmdir)
        else:
            alias.symlink_to(target, target_is_directory=True)
            self.addCleanup(alias.unlink)

    def junction_to(self, target: Path) -> None:
        """Replace the default CPU folder with a junction to target, as a writer to the models folder could."""
        for name in FILES:
            (self.model / name).unlink()
        self.model.rmdir()
        self.link_folder(self.model, target)

    def test_compatible_managed_aliases_are_rejected_even_on_a_cache_hit(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        config = EngineConfig(whisper_model_dir=str(self.model))
        calls = []
        with self.fake_whisper(calls):
            load_whisper_model(config)
            small = self.model.parent / "openai-small-en"
            self.link_folder(small, self.model)
            alias = self.root / "another-name"
            self.link_folder(alias, self.model)
            for folder in (small, self.model, alias):
                with self.subTest(folder=folder), self.assertRaisesRegex(ModelIntegrityError, "Conflicting"):
                    load_whisper_model(EngineConfig(whisper_model_dir=str(folder)))
            self.assertEqual(len(calls), 1)
            self.assertTrue((self.model / MODEL_SOURCE_FILE).exists())

    def test_unload_closes_only_the_loaded_vulkan_model_after_a_managed_alias_conflict(self):
        folder = self.model.parent / "openai-turbo"
        write_model(folder)
        write_model_source(folder, SETUP_MODEL_REPOS[folder.name], REVISION)
        config = EngineConfig(whisper_model_dir=str(folder), device="vulkan")
        other_config = replace(config, num_workers=2)
        model, other = Mock(), Mock()
        model.transcribe.return_value = ([], None)
        with patch("vulkan_model.VulkanModel", side_effect=[model, other]):
            transcriber_engine.preload_whisper_model(config)
            key = transcriber_engine._model_cache_key(config)
            load_whisper_model(other_config)
            self.link_folder(folder.parent / "openai-small-en", folder)
            with self.assertRaisesRegex(ModelIntegrityError, "Conflicting"):
                load_whisper_model(config)

            self.assertTrue(transcriber_engine.unload_whisper_model(replace(config, output_file="other.txt")))
            model.close.assert_called_once_with()
            self.assertNotIn(key, transcriber_engine._model_cache)
            self.assertNotIn(key, transcriber_engine._warmed_models)
            self.assertNotIn(key, transcriber_engine._verified_models)
            self.assertFalse(transcriber_engine.unload_whisper_model(config))
            other.close.assert_not_called()
            self.assertTrue(transcriber_engine.unload_whisper_model(other_config))
            other.close.assert_called_once_with()
            with self.assertRaisesRegex(ModelIntegrityError, "Conflicting"):
                load_whisper_model(config)

    def test_unload_uses_the_original_folder_when_a_link_is_retargeted(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        alias = self.root / "alias"
        self.link_folder(alias, self.custom)
        config = EngineConfig(whisper_model_dir=str(alias))
        managed = EngineConfig(whisper_model_dir=str(self.model))
        with self.fake_whisper([]):
            original = load_whisper_model(EngineConfig(whisper_model_dir=str(self.custom)))
            self.assertIs(load_whisper_model(config), original)
            other = load_whisper_model(managed)
            self.custom.rename(self.root / "old")
            self.link_folder(self.custom, self.model)
            self.assertTrue(transcriber_engine.unload_whisper_model(config))
            self.assertIs(load_whisper_model(managed), other)
            self.assertFalse(transcriber_engine.unload_whisper_model(config))

    def test_disposed_alias_cannot_unload_a_new_instance(self):
        alias = self.root / "alias"
        self.link_folder(alias, self.custom)
        config = EngineConfig(whisper_model_dir=str(self.custom))
        linked = replace(config, whisper_model_dir=str(alias))
        for clear_all in (False, True):
            with self.subTest(clear_all=clear_all), self.fake_whisper([]):
                self.assertIs(load_whisper_model(config), load_whisper_model(linked))
                if clear_all:
                    transcriber_engine.clear_whisper_model_cache()
                else:
                    self.assertTrue(transcriber_engine.unload_whisper_model(config))
                load_whisper_model(config)
                self.assertFalse(transcriber_engine.unload_whisper_model(linked))
                self.assertTrue(transcriber_engine.unload_whisper_model(config))

    def test_conflicting_model_selection_reaches_picker_without_replacing_the_target(self):
        import bootstrap_launcher as setup

        self.addCleanup(setup.set_install_backend, None)
        small = self.model.parent / "openai-small-en"
        write_model(small)
        write_model_source(small, SETUP_MODEL_REPOS[small.name], REVISION)
        self.junction_to(small)
        config = self.root / "config.json"
        setup.apply_backend_config(config, setup.CPU_BACKEND)
        spec = setup.CPU_BACKEND.model_downloads[0]
        with self.assertRaisesRegex(ModelIntegrityError, "Conflicting"):
            setup.configured_backend(self.root)
        with self.assertRaisesRegex(ModelIntegrityError, "Conflicting"):
            verify_managed_model(small)
        self.assertFalse(setup.config_uses_backend(self.root, setup.SMALL_BACKEND))
        self.assertTrue(setup.model_needs_upgrade(self.root, spec))
        self.assertFalse(setup.reusable_model(self.root, spec))
        with self.assertRaisesRegex(ModelIntegrityError, "Conflicting"):
            setup.copy_staged_model_to_target(self.custom, self.model, spec)

        with (
            patch.object(setup, "runtime_root", return_value=self.root),
            patch.object(setup, "create_startup_splash", return_value=(None, None)),
            patch.object(setup, "missing_runtime_imports", return_value=[]),
            patch.object(setup, "detect_windows_gpu_names", return_value=[]),
            patch("tkinter.messagebox.showwarning") as warning,
            patch.object(setup.model_picker, "recommendation", side_effect=RuntimeError("picker reached")),
            self.assertRaisesRegex(RuntimeError, "picker reached"),
        ):
            setup.run_bootstrap()
        self.assertIn("Conflicting", warning.call_args.args[1])
        self.assertTrue(self.model.samefile(small))
        self.assertFalse((small / "README_MODEL_FILES.txt").exists())
        self.assertEqual(model_integrity.read_model_source_details(small), (SETUP_MODEL_REPOS[small.name], REVISION))

    def test_junction_at_default_folder_is_still_verified(self):
        outside = self.root / "elsewhere"
        write_model(outside)
        self.junction_to(outside)
        with self.assertRaisesRegex(ModelIntegrityError, "no setup record"):
            verify_managed_model(self.model)
        write_model_source(outside, CPU_REPO, REVISION)
        self.assertEqual(verify_managed_model(self.model), CPU_REPO)
        # The junction's target, named directly, is the same folder.
        self.assertEqual(verify_managed_model(outside), CPU_REPO)
        (outside / "model.bin").write_bytes(b"weightz")
        with self.assertRaisesRegex(ModelIntegrityError, "changed: model.bin"):
            verify_managed_model(self.model)

    def test_model_behind_junction_without_marker_is_never_constructed(self):
        outside = self.root / "elsewhere"
        write_model(outside)
        self.junction_to(outside)
        calls = []
        with self.fake_whisper(calls):
            with self.assertRaises(ModelIntegrityError):
                load_whisper_model(EngineConfig(whisper_model_dir=str(self.model)))
        self.assertEqual(calls, [])

    def fake_whisper(self, calls):
        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                calls.append(args)

        return patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=FakeWhisperModel)})

    def test_engine_checks_on_every_fresh_load_but_not_for_a_cached_model(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        config = EngineConfig(whisper_model_dir=str(self.model))
        calls = []
        with self.fake_whisper(calls), patch.object(
            model_integrity, "verify_files", wraps=model_integrity.verify_files
        ) as verify:
            load_whisper_model(config)
            load_whisper_model(config)
            self.assertEqual(verify.call_count, 1)
            self.assertEqual(verified_model_repo(config), CPU_REPO)
            transcriber_engine.unload_whisper_model(config)
            self.assertIsNone(verified_model_repo(config))
            load_whisper_model(config)
            self.assertEqual(verify.call_count, 2)
        self.assertEqual(len(calls), 2)

    def test_mixed_folders_cannot_load_another_backend(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        write_model_source(self.gpu_model, GPU_REPO, REVISION)
        for name in transcriber_engine.OPENVINO_REQUIRED_MODEL_FILES:
            (self.model / name).write_bytes(b"ir")
        calls = []
        with (
            self.fake_whisper(calls),
            patch.object(transcriber_engine, "OpenVinoWhisperModel") as intel,
            patch("vulkan_model.VulkanModel") as vulkan,
        ):
            for folder, device in (
                (self.gpu_model, "cpu"),
                (self.gpu_model, "cuda"),
                (self.gpu_model, "vulkan"),
                (self.model, " OpenVINO:CPU "),
            ):
                config = EngineConfig(whisper_model_dir=str(folder), device=device)
                with self.subTest(device=device), self.assertRaises(ModelIntegrityError):
                    load_whisper_model(config)
                self.assertFalse(transcriber_engine.whisper_model_is_loaded(config))
                self.assertIsNone(verified_model_repo(config))
                self.assertTrue((folder / MODEL_SOURCE_FILE).is_file())
            intel.assert_not_called()
            vulkan.assert_not_called()
            self.assertEqual(calls, [])

            approved = EngineConfig(whisper_model_dir=str(self.gpu_model), device="openvino:GPU")
            load_whisper_model(approved)
            intel.assert_called_once()
            self.assertEqual(verified_model_repo(approved), GPU_REPO)
            self.assertIsNone(verified_model_repo(EngineConfig(whisper_model_dir=str(self.gpu_model))))

    def test_custom_cache_entry_cannot_bypass_managed_backend_check(self):
        write_model_source(self.gpu_model, GPU_REPO, REVISION)
        config = EngineConfig(whisper_model_dir=str(self.gpu_model), device="cpu")
        calls = []
        with self.fake_whisper(calls):
            # Simulate a managed junction being pointed at an already loaded custom folder.
            with patch.dict(os.environ, {"LOCAL_WHISPER_APP_ROOT": str(self.root / "other")}):
                load_whisper_model(config)
                self.assertIsNone(verified_model_repo(config))
            self.assertFalse(transcriber_engine.whisper_model_is_loaded(config))
            with self.assertRaisesRegex(ModelIntegrityError, "not approved"):
                load_whisper_model(config)
        self.assertEqual(len(calls), 1)

    def test_openvino_rechecks_before_retrying_without_cache_or_on_cpu(self):
        config = EngineConfig(whisper_model_dir=str(self.gpu_model), device="openvino:GPU")
        encoder = self.gpu_model / "openvino_encoder_model.bin"
        for failure in (OSError, RuntimeError):
            with self.subTest(failure=failure):
                write_model_source(self.gpu_model, GPU_REPO, REVISION)
                encoder.write_bytes(b"ir")
                calls = []

                def pipeline(path, device, **kwargs):
                    calls.append(device)
                    if len(calls) == 1:
                        encoder.write_bytes(b"changed")
                        raise failure("GPU unavailable")
                    return object()

                module = SimpleNamespace(WhisperPipeline=pipeline)
                with patch.dict(sys.modules, {"openvino_genai": module}), patch.object(
                    transcriber_engine, "_openvino_cache_dir", return_value=self.root / "cache"
                ):
                    with self.assertRaisesRegex(ModelIntegrityError, "changed: openvino_encoder_model.bin"):
                        load_whisper_model(config)
                self.assertEqual(calls, ["GPU"])
                self.assertFalse(transcriber_engine.whisper_model_is_loaded(config))
                self.assertIsNone(verified_model_repo(config))

    def test_managed_cache_is_private_and_bound_to_revision_device_and_runtime(self):
        local = self.root / "private"
        local.mkdir()
        write_model_source(self.gpu_model, GPU_REPO, REVISION)
        (self.gpu_model / ".ov_cache").mkdir()
        config = EngineConfig(whisper_model_dir=str(self.gpu_model), device="openvino:GPU")
        module = SimpleNamespace(WhisperPipeline=lambda path, device, **kwargs: kwargs)
        cache_dir = transcriber_engine._openvino_cache_dir
        with patch.dict(os.environ, {"LOCALAPPDATA": str(local)}), patch.dict(
            sys.modules, {"openvino_genai": module}
        ), patch("transcriber_engine.importlib.metadata.version", return_value="1") as version:
            cache = Path(load_whisper_model(config).pipeline["CACHE_DIR"])
            self.assertTrue(cache.is_dir() and cache.is_relative_to(local))
            self.assertEqual(cache, cache_dir(str(self.gpu_model), GPU_REPO, "GPU"))
            self.assertNotEqual(cache, cache_dir(str(self.gpu_model), GPU_REPO, "CPU"))
            version.return_value = "2"
            self.assertNotEqual(cache, cache_dir(str(self.gpu_model), GPU_REPO, "GPU"))
            version.return_value = "1"
            with patch("transcriber_engine.manifest_entry", return_value={"revision": "other"}):
                self.assertNotEqual(cache, cache_dir(str(self.gpu_model), GPU_REPO, "GPU"))
            with patch.dict(os.environ, {"LOCALAPPDATA": str(self.gpu_model)}):
                self.assertIsNone(cache_dir(str(self.gpu_model), GPU_REPO, "GPU"))
            with patch.object(Path, "is_junction", return_value=True):
                self.assertIsNone(cache_dir(str(self.gpu_model), GPU_REPO, "GPU"))

    def test_redirected_profile_parent_disables_openvino_cache(self):
        shared = self.root / "shared"
        (shared / "Local").mkdir(parents=True)
        alias = self.root / "redirected"
        self.link_folder(alias, shared)
        write_model_source(self.gpu_model, GPU_REPO, REVISION)
        config = EngineConfig(whisper_model_dir=str(self.gpu_model), device="openvino:GPU")
        module = SimpleNamespace(WhisperPipeline=lambda path, device, **kwargs: kwargs)
        with (
            patch.dict(os.environ, {"LOCALAPPDATA": str(alias / "Local")}),
            patch.dict(sys.modules, {"openvino_genai": module}),
            patch("transcriber_engine.importlib.metadata.version", return_value="1"),
        ):
            self.assertNotIn("CACHE_DIR", load_whisper_model(config).pipeline)
        self.assertEqual(list((shared / "Local").iterdir()), [])

    def test_openvino_cpu_fallback_keeps_the_verified_model(self):
        write_model_source(self.gpu_model, GPU_REPO, REVISION)
        config = EngineConfig(whisper_model_dir=str(self.gpu_model), device="openvino:GPU")
        calls = []

        def pipeline(path, device, **kwargs):
            calls.append(device)
            if device == "GPU":
                raise RuntimeError("GPU unavailable")
            return object()

        with patch.dict(sys.modules, {"openvino_genai": SimpleNamespace(WhisperPipeline=pipeline)}):
            model = load_whisper_model(config)
        self.assertEqual(calls, ["GPU", "CPU"])
        self.assertEqual(model.device, "CPU")
        self.assertEqual(verified_model_repo(config), GPU_REPO)

    def test_openvino_manifest_must_cover_the_required_files(self):
        write_model_source(self.gpu_model, GPU_REPO, REVISION)
        manifest = model_integrity.load_model_manifest()
        del manifest[GPU_REPO]["files"]["openvino_encoder_model.bin"]
        config = EngineConfig(whisper_model_dir=str(self.gpu_model), device="openvino:GPU")
        with (
            patch.object(model_integrity, "load_model_manifest", return_value=manifest),
            patch.object(transcriber_engine, "OpenVinoWhisperModel") as intel,
            self.assertRaisesRegex(ModelIntegrityError, "openvino_encoder_model.bin"),
        ):
            load_whisper_model(config)
        intel.assert_not_called()

    def test_unlisted_alternate_vocabulary_is_not_loaded(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        (self.model / "vocabulary.txt").write_bytes(b"extra")
        calls = []
        with self.fake_whisper(calls), self.assertRaisesRegex(ModelIntegrityError, "vocabulary.txt"):
            load_whisper_model(EngineConfig(whisper_model_dir=str(self.model)))
        self.assertEqual(calls, [])

    def test_vulkan_rechecks_cpu_files_before_delayed_fallback(self):
        folder = self.root / "models" / "openai-turbo"
        repo = SETUP_MODEL_REPOS["openai-turbo"]
        write_model(folder)
        write_model_source(folder, repo, REVISION)
        config = EngineConfig(whisper_model_dir=str(folder), device="vulkan")
        calls = []
        with self.fake_whisper(calls), patch("vulkan_model.VulkanModel") as vulkan:
            load_whisper_model(config)
            self.assertEqual(verified_model_repo(config), repo)
            load_cpu = vulkan.call_args.args[2]
            load_cpu()
            self.assertEqual(len(calls), 1)
            with patch.object(model_integrity, "managed_model_repo", return_value=None):
                with self.assertRaisesRegex(ModelIntegrityError, "changed before CPU fallback"):
                    load_cpu()
            (folder / "model.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ModelIntegrityError, "changed: model.bin"):
                load_cpu()
            self.assertEqual(len(calls), 1)

    def test_tampered_model_is_never_constructed(self):
        write_model_source(self.model, CPU_REPO, REVISION)
        (self.model / "tokenizer.json").write_bytes(b"{\"swapped\": true}")
        calls = []
        with self.fake_whisper(calls):
            with self.assertRaises(ModelIntegrityError):
                load_whisper_model(EngineConfig(whisper_model_dir=str(self.model)))
        self.assertEqual(calls, [])
        self.assertFalse(transcriber_engine.whisper_model_is_loaded(EngineConfig(whisper_model_dir=str(self.model))))

    def test_default_model_without_marker_is_never_constructed(self):
        calls = []
        with self.fake_whisper(calls):
            with self.assertRaisesRegex(ModelIntegrityError, "reopen the app"):
                load_whisper_model(EngineConfig(whisper_model_dir=str(self.model)))
        self.assertEqual(calls, [])
        self.assertFalse(transcriber_engine.whisper_model_is_loaded(EngineConfig(whisper_model_dir=str(self.model))))

    def test_custom_model_without_marker_loads_as_unverified(self):
        config = EngineConfig(whisper_model_dir=str(self.custom))
        calls = []
        with self.fake_whisper(calls):
            load_whisper_model(config)
        self.assertEqual(len(calls), 1)
        self.assertTrue(transcriber_engine.whisper_model_is_loaded(config))
        self.assertIsNone(verified_model_repo(config))


if __name__ == "__main__":
    unittest.main()
