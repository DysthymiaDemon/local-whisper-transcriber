import io
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import bootstrap_launcher as setup


class SetupPauseTests(unittest.TestCase):
    def setUp(self):
        self.control = setup.SetupControl()
        self.addCleanup(self.control.close)

    def test_pause_keeps_real_limit_and_failed_speed_change_does_not_resume(self):
        with patch.object(setup, "change_setup_cpu_limit", side_effect=[True, False]) as change:
            self.assertTrue(self.control.select(75))
            self.assertTrue(self.control.select(0))
            self.assertTrue(self.control.paused)
            self.assertEqual(self.control.limit, 75)
            change.assert_called_once_with(75)
            self.assertFalse(self.control.select(50))
            self.assertTrue(self.control.paused)
            self.assertTrue(self.control.select(75))
            self.assertFalse(self.control.paused)
        kernel = Mock()
        self.assertFalse(setup._set_job_cpu_limit(123, 0, kernel))
        kernel.SetInformationJobObject.assert_not_called()

    def test_close_wakes_waiting_setup_without_continuing(self):
        self.control.select(0)
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(self.control.checkpoint)
            self.control.close()
            with self.assertRaises(setup.SetupClosed):
                waiting.result(timeout=2)

    def test_openai_download_pauses_at_next_block_and_resumes_same_stream(self):
        model = setup.openai_models
        first = threading.Event()
        size = 3 * 1024 * 1024
        response = io.BytesIO(b"x" * size)
        response.status = 200
        response.headers = {"Content-Length": str(size)}
        spec = setup.TURBO_BACKEND.model_downloads[0]
        small = model.Checkpoint("test", size, "test-digest")

        def on_event(event):
            if not first.is_set() and event.phase == "Downloading model":
                self.control.select(0)
                first.set()

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool, \
                patch.dict(model.CHECKPOINTS, {spec.repo_id: small}), \
                patch.object(setup, "model_manifest_entry", return_value={"revision": small.digest, "recipe_sha256": ""}), \
                patch.object(setup, "configure_download_tls"), \
                patch.object(setup.shutil, "disk_usage", return_value=Mock(free=10**10)), \
                patch.object(model.urllib.request, "build_opener") as opener, patch.object(model, "convert") as convert:
            opener.return_value.open.return_value = response
            job = pool.submit(setup.stage_openai_model, Path(tmp), spec, Path(tmp), on_event, self.control.checkpoint)
            try:
                self.assertTrue(first.wait(3))
                self.assertFalse(job.done())
                self.assertLess(response.tell(), size)
                convert.assert_not_called()
            finally:
                self.control.select(25)
            self.assertEqual(job.result(timeout=3), tmp)
            opener.return_value.open.assert_called_once()
            convert.assert_called_once()

    @unittest.skipUnless(hasattr(sys, "monitoring"), "The installer runs on Python 3.13")
    def test_running_pip_child_stops_work_and_resumes_on_same_process(self):
        # Supply a tiny offline pip stand-in. Observe work on disk independently
        # of stdout to catch a pause that only stops progress messages.
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "bytes"
            (Path(tmp) / "pip.py").write_text(
                "import time\n"
                "def write_block(f):\n"
                "    f.write(b'x')\n"
                "    time.sleep(0.01)\n"
                "with open('bytes', 'wb', buffering=0) as f:\n"
                "    for i in range(1000): write_block(f)\n",
                encoding="utf-8",
            )
            process = subprocess.Popen(
                [sys.executable, "-B", str(APP / "setup_pip.py")], cwd=tmp,
                env={**os.environ, "PYTHONPATH": tmp}, text=True, stdin=subprocess.PIPE,
            )
            setup.ACTIVE_PIP_PROCESSES.add(process)
            try:
                deadline = time.monotonic() + 5
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(marker.exists())
                self.assertTrue(self.control.select(0))
                time.sleep(0.15)
                before = marker.stat().st_size
                time.sleep(0.15)
                self.assertEqual(marker.stat().st_size, before)
                self.assertIsNone(process.poll())
                self.assertTrue(self.control.select(25))
                deadline = time.monotonic() + 3
                while marker.stat().st_size <= before and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertGreater(marker.stat().st_size, before)
            finally:
                setup.ACTIVE_PIP_PROCESSES.discard(process)
                process.terminate()
                process.wait(timeout=5)
                process.stdin.close()
