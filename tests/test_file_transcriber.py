import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import file_transcriber
from file_transcriber import DecodedAudio, FileTranscriptionWorker, pcm_windows
from transcriber_engine import EngineConfig


def make_audio(path, seconds=2.2, rate=48000):
    import numpy as np
    samples = (np.sin(np.arange(round(rate * seconds)) * 440 * 2 * np.pi / rate) * 10000).astype("int16")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(np.column_stack((samples, samples)).tobytes())


class FileTranscriptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "meeting.wav"
        make_audio(self.source)
        self.model = self.root / "model"
        self.model.mkdir()
        for name in ("model.bin", "config.json", "tokenizer.json", "vocabulary.json"):
            (self.model / name).write_bytes(b"model")
        self.config = EngineConfig(whisper_model_dir=str(self.model), chunk_seconds=1, overlap_seconds=.2,
                                   capture_mode="mixed", system_device_index=None)
        self.events = []
        self.worker = FileTranscriptionWorker(self.config, str(self.source), str(self.root / "out.txt"),
                                               lambda e, p: self.events.append((e, p)))

    def fake_model(self):
        return SimpleNamespace(transcribe=lambda samples, **kwargs: (
            [SimpleNamespace(text="Meeting discussion", start=0, end=len(samples)/16000)], None))

    def decoded_windows(self, seconds=1, overlap=.2):
        cancelled = threading.Event()
        with DecodedAudio(self.source, cancelled) as decoded:
            return list(pcm_windows(decoded.samples(), seconds, overlap, cancelled))

    def test_stereo_resampling_overlap_and_tail(self):
        chunks = self.decoded_windows()
        self.assertEqual([round(start, 1) for start, _ in chunks], [0, .8, 1.6])
        self.assertEqual([len(samples) for _, samples in chunks], [16000, 16000, 9600])
        self.assertTrue(all(samples.ndim == 1 for _, samples in chunks))

    def test_exact_window_does_not_repeat_overlap(self):
        make_audio(self.source, seconds=1)
        self.assertEqual(len(self.decoded_windows()), 1)

    def test_decoder_runs_in_a_separate_process_and_reports_duration(self):
        import os

        cancelled = threading.Event()
        with DecodedAudio(self.source, cancelled) as decoded:
            samples = sum(len(block) for block in decoded.samples())
            child_pid = decoded.process.pid
            duration = decoded.duration
        self.assertNotEqual(child_pid, os.getpid())
        self.assertEqual(decoded.process.returncode, 0)
        self.assertAlmostEqual(duration, 2.2, places=2)
        self.assertEqual(samples, round(2.2 * 16000))

    def test_cancel_stops_the_decoder_process(self):
        make_audio(self.source, seconds=120)
        cancelled = threading.Event()
        with DecodedAudio(self.source, cancelled) as decoded:
            for _ in decoded.samples():
                cancelled.set()
        self.assertIsNotNone(decoded.process.poll())

    def fake_decoder(self, code):
        return patch.object(file_transcriber, "decoder_command",
                            return_value=[sys.executable, "-I", "-c", code])

    def test_full_queue_releases_readers_and_pcm_on_cancel_or_close(self):
        # Eight blocks fill the queue. The producer then waits on either EOF or another block.
        for count, cancel in ((8, True), (12, True), (12, False)):
            with self.subTest(blocks=count, cancel=cancel):
                code = (
                    "import sys; sys.stdin.buffer.read(1); print('{\"duration\": 10}', flush=True); "
                    f"sys.stdout.buffer.write(bytes({count * file_transcriber.DECODER_READ_BYTES}))"
                )
                cancelled = threading.Event()
                with self.fake_decoder(code), DecodedAudio(self.source, cancelled) as decoder:
                    deadline = time.monotonic() + 3
                    while not decoder._blocks.full() and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue(decoder._blocks.full())
                    if cancel:
                        cancelled.set()
                    start = time.monotonic()
                self.assertLess(time.monotonic() - start, 2)
                self.assertTrue(decoder._blocks.empty())
                self.assertEqual(len(decoder._readers), 2)
                self.assertFalse(any(reader.is_alive() for reader in decoder._readers))
                self.assertIsNotNone(decoder.process.poll())
                decoder.close()  # Repeated cleanup is safe.

    def test_decoder_is_never_started_without_its_safety_limits_on_windows(self):
        marker = self.root / "opened.txt"
        code = ("import sys; data = sys.stdin.buffer.read(1)\n"
                f"open({str(marker)!r}, 'w').write(repr(data))")
        with self.fake_decoder(code), patch.object(file_transcriber, "contain_process", return_value=None) as contain, \
                patch.object(file_transcriber.sys, "platform", "win32"):
            with self.assertRaisesRegex(RuntimeError, "safety limits"):
                DecodedAudio(self.source, threading.Event())
        process = contain.call_args.args[0]
        self.assertIsNotNone(process.returncode)
        self.assertTrue(process.stdin.closed)
        # The child never received the start byte: either it was killed first or it read end-of-file.
        self.assertNotEqual(marker.read_text() if marker.exists() else "", "b'g'")

    def test_decoder_crash_is_reported_not_raised_in_the_app(self):
        with self.fake_decoder("import sys; sys.stdin.buffer.read(1); sys.exit(3)"):
            with self.assertRaisesRegex(RuntimeError, "exit code 3"):
                DecodedAudio(self.source, threading.Event())

    def test_decoder_error_message_is_passed_on(self):
        code = ("import sys, json; sys.stdin.buffer.read(1); "
                "sys.stderr.write(json.dumps({'error': 'Invalid data found'}) + chr(10)); sys.exit(2)")
        with self.fake_decoder(code):
            with self.assertRaisesRegex(RuntimeError, "Invalid data found"):
                DecodedAudio(self.source, threading.Event())

    def test_silent_decoder_is_stopped_after_the_idle_timeout(self):
        code = ("import sys, time; sys.stdin.buffer.read(1); "
                "sys.stdout.write('{\"duration\": 1}' + chr(10)); sys.stdout.flush(); time.sleep(30)")
        with self.fake_decoder(code):
            decoded = DecodedAudio(self.source, threading.Event(), idle_timeout=0.5)
            with self.assertRaisesRegex(RuntimeError, "stopped responding"):
                list(decoded.samples())
        decoded.process.wait(timeout=10)
        self.assertIsNotNone(decoded.process.poll())

    @unittest.skipUnless(sys.platform == "win32", "Windows job objects")
    def test_decoder_job_blocks_child_processes(self):
        code = ("import subprocess, sys; sys.stdin.buffer.read(1)\n"
                "try:\n    subprocess.run([sys.executable, '-c', 'pass'], check=True)\n"
                "except OSError:\n    sys.exit(0)\n"
                "sys.exit(5)")
        with self.fake_decoder(code):
            with self.assertRaisesRegex(RuntimeError, "exit code 0"):
                # Exit 0 without a header means the spawn was refused inside the job.
                DecodedAudio(self.source, threading.Event())

    def test_completes_without_capture_devices_and_saves(self):
        with patch("file_transcriber.load_whisper_model", return_value=self.fake_model()):
            self.worker.run()
        self.assertEqual(self.events[-1][1]["outcome"], "completed")
        self.assertIn("Meeting discussion", (self.root / "out.txt").read_text())
        progress = [p for e, p in self.events if e == "file_progress"]
        self.assertAlmostEqual(progress[-1]["processed"], 2.2)
        self.assertEqual(self.config.capture_mode, "mixed")

    def test_cancel_finishes_current_chunk(self):
        def transcribe(samples, **kwargs):
            self.worker.cancel()
            return [SimpleNamespace(text="Finished current chunk", start=0, end=1)], None
        with patch("file_transcriber.load_whisper_model", return_value=SimpleNamespace(transcribe=transcribe)):
            self.worker.run()
        self.assertEqual(self.events[-1][1]["outcome"], "cancelled")
        self.assertEqual(len([e for e, _ in self.events if e == "file_progress"]), 1)
        self.assertIn("Finished current chunk", (self.root / "out.txt").read_text())

    def test_model_failure_and_corrupt_input_finish(self):
        with patch("file_transcriber.load_whisper_model", side_effect=RuntimeError("bad model")):
            self.worker.run()
        self.assertEqual(self.events[-1][1]["outcome"], "failed")
        self.source.write_bytes(b"not media")
        self.worker.run()
        self.assertEqual(self.events[-1][1]["outcome"], "failed")

    def test_missing_audio(self):
        import io
        import audio_decode_worker
        container = SimpleNamespace(streams=SimpleNamespace(audio=[]))
        from unittest.mock import MagicMock
        context = MagicMock()
        context.__enter__.return_value = container
        def check_input(source, **kwargs):
            self.assertEqual(Path(source.name), self.source.resolve())
            self.assertTrue(source.readable())
            self.assertFalse(source.writable())
            self.assertEqual(kwargs["container_options"]["protocol_whitelist"], "none")
            for name in ("second.wav", "https://example.invalid/media"):
                with self.assertRaises(PermissionError):
                    kwargs["io_open"](name, 1, {})
            return context

        with patch("av.open", side_effect=check_input) as opened:
            with self.assertRaisesRegex(ValueError, "no audio track"):
                audio_decode_worker.decode_to(io.BytesIO(), str(self.source))
        self.assertTrue(opened.call_args.args[0].closed)

    def test_unapproved_format_is_rejected_regardless_of_extension(self):
        import io
        import audio_decode_worker
        import av
        # A valid single-file container outside the supported list, with a misleading suffix.
        with av.open(str(self.source), "w", format="flac") as output:
            stream = output.add_stream("flac", rate=16000)
            stream.layout = "mono"
            frame = av.AudioFrame(format="s16", layout="mono", samples=1600)
            frame.sample_rate = 16000
            frame.planes[0].update(bytes(frame.planes[0].buffer_size))
            output.mux(stream.encode(frame))
            output.mux(stream.encode(None))
        with av.open(str(self.source)) as container:
            self.assertEqual(container.format.name, "flac")
        with self.assertRaises(av.error.FFmpegError):
            audio_decode_worker.decode_to(io.BytesIO(), str(self.source))

    def test_decoder_requires_explicit_start_signal(self):
        import io
        import audio_decode_worker
        for data in (b"", b"x"):
            with patch("offline_guard.enforce_offline"), patch.object(sys, "stdin", SimpleNamespace(
                buffer=io.BytesIO(data)
            )), patch.object(sys, "stderr", io.StringIO()), patch.object(audio_decode_worker, "decode_to") as decode:
                self.assertEqual(audio_decode_worker.main([str(self.source)]), audio_decode_worker.DECODE_EXIT_ERROR)
                decode.assert_not_called()

    def test_decoder_only_opens_existing_local_files(self):
        import audio_decode_worker
        for raw in ("http://example.com/a.mp3", "rtsp://host/stream", "\\\\.\\pipe\\x", str(self.root),
                    str(self.root / "missing.wav"), ""):
            with self.subTest(path=raw), self.assertRaises(ValueError):
                audio_decode_worker.checked_input_path(raw)
        self.assertEqual(audio_decode_worker.checked_input_path(str(self.source)), self.source.resolve())

    def test_near_silent_file_skips_inference_and_reports_progress(self):
        import numpy as np

        with patch("file_transcriber.DecodedAudio") as decoder, patch("file_transcriber.load_whisper_model") as load:
            decoded = decoder.return_value.__enter__.return_value
            decoded.duration = 1.0
            decoded.samples.return_value = [np.full(16000, 0.000015, dtype=np.float32)]
            model = SimpleNamespace(transcribe=Mock(wraps=self.fake_model().transcribe))
            load.return_value = model
            self.worker.run()
        model.transcribe.assert_not_called()
        self.assertIn(("log", {"message": "No speech detected in chunk 0"}), self.events)
        self.assertIn(("file_progress", {"processed": 1.0, "total": 1.0}), self.events)
        self.assertEqual(self.events[-1][1]["outcome"], "completed")
        self.assertEqual(self.worker.output_path.read_text(), "")

    def test_rejected_file_segments_log_no_speech_and_preserve_later_rows(self):
        import numpy as np

        rejected = [SimpleNamespace(text="noise", no_speech_prob=0.9), SimpleNamespace(text="guess", avg_logprob=-2)]
        accepted = [SimpleNamespace(text="Meeting", start=2, end=3)]
        with patch("file_transcriber.DecodedAudio") as decoder, patch("file_transcriber.load_whisper_model") as load:
            decoded = decoder.return_value.__enter__.return_value
            decoded.duration = 30.0
            decoded.samples.return_value = [np.full(30 * 16000, 0.05, dtype=np.float32)]
            load.return_value = SimpleNamespace(transcribe=Mock(side_effect=[(rejected, None), (accepted, None)]))
            self.worker.run()
        self.assertEqual(self.events[-1][1]["outcome"], "completed")
        logs = [p["message"] for e, p in self.events if e == "log" and "No speech detected" in p["message"]]
        self.assertEqual(logs, ["No speech detected in chunk 0"])
        self.assertEqual(self.worker.output_path.read_text(), "[00:00:28] Meeting\n")

    def test_write_error_recovers_partial(self):
        with patch.dict("os.environ", {"LOCALAPPDATA": str(self.root)}), patch(
            "file_transcriber.load_whisper_model", return_value=self.fake_model()
        ), patch(
            "file_transcriber.AtomicTranscriptWriter.refresh", side_effect=OSError("locked")
        ):
            self.worker.run()
        result = self.events[-1][1]
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("recovery", result["output_path"])
        self.assertIn("Meeting discussion", Path(result["output_path"]).read_text())

    def test_retained_backup_path_is_reported_alongside_file_recovery(self):
        from win_transcript import TranscriptBackupError

        writer = file_transcriber.AtomicTranscriptWriter(str(self.worker.output_path))
        original_write = writer._write_atomic

        def save(target, rows):
            if target == self.worker.output_path:
                raise TranscriptBackupError("Original saved at retained.bak")
            original_write(target, rows)

        with (
            patch.dict("os.environ", {"LOCALAPPDATA": str(self.root)}),
            patch("file_transcriber.load_whisper_model", return_value=self.fake_model()),
            patch("file_transcriber.AtomicTranscriptWriter", return_value=writer),
            patch.object(writer, "_write_atomic", side_effect=save),
        ):
            self.worker.run()
        result = self.events[-1][1]
        self.assertEqual(result["outcome"], "failed")
        self.assertIn("Meeting discussion", Path(result["output_path"]).read_text())
        errors = [data["message"] for event, data in self.events if event == "error"]
        self.assertTrue(any("retained.bak" in message for message in errors))
        self.assertTrue(any(result["output_path"] in message for message in errors))

    def test_source_cannot_be_output(self):
        original = self.source.read_bytes()
        self.worker.output_path = self.source
        self.worker.run()
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(self.events[-1][1]["outcome"], "failed")

    def test_model_uses_local_only_and_offline_environment(self):
        import os
        from transcriber_engine import load_whisper_model
        constructor = Mock()
        with patch.dict(os.environ, {}, clear=False), patch.dict(
            sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=constructor)}
        ):
            load_whisper_model(self.config)
            self.assertTrue(constructor.call_args.kwargs["local_files_only"])
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_saved_recordings_work_without_onnx_vad(self):
        import numpy as np

        model = SimpleNamespace(transcribe=Mock(return_value=([], None)))
        with patch.dict(sys.modules, {"onnxruntime": None}), patch(
            "file_transcriber.load_whisper_model", return_value=model
        ), patch("file_transcriber.DecodedAudio") as decoder:
            decoder.return_value.__enter__.return_value.samples.return_value = [np.full(16000, 0.1)]
            self.worker.run()

        self.assertEqual(self.events[-1][1]["outcome"], "completed")
        model.transcribe.assert_called_once()
        self.assertIs(model.transcribe.call_args.kwargs["vad_filter"], False)

    def test_saved_recordings_use_near_full_whisper_windows(self):
        from file_transcriber import FILE_OVERLAP_SECONDS, FILE_WINDOW_SECONDS

        self.assertEqual((FILE_WINDOW_SECONDS, FILE_OVERLAP_SECONDS), (28.0, 2.0))
        self.assertEqual(self.worker.config.chunk_seconds, 28.0)
        self.assertEqual(self.worker.config.overlap_seconds, 2.0)

    def test_missing_model_does_not_load_or_download(self):
        self.worker.config = replace(self.worker.config, whisper_model_dir=str(self.root / "missing"))
        with patch("file_transcriber.load_whisper_model") as loader:
            self.worker.run()
            loader.assert_not_called()
        self.assertEqual(self.events[-1][1]["outcome"], "failed")
        self.assertTrue(any("setup" in p.get("message", "") for _, p in self.events))


if __name__ == "__main__":
    unittest.main()
