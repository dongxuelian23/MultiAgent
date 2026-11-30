import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import handoff
from peers import failure_category


class AnswerReceiptTests(unittest.TestCase):
    def test_exact_provider_line_endings_survive_save_and_verify(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            answer = "第一行\nsecond\r\nthird\r"
            state = {"status": "SUCCESS", "answer_format": "utf8", "answer_sha256": handoff._sha(answer)}
            handoff._save(job / "answer.txt", answer)
            self.assertEqual(handoff._answer(job, state), answer)
            (job / "answer.txt").write_bytes(answer.replace("\n", "\r\n").encode())
            with self.assertRaises(RuntimeError):
                handoff._answer(job, state)


    @unittest.skipUnless(os.name == "nt", "legacy Windows text-mode receipt")
    def test_legacy_receipt_is_recovered_only_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            answer = "第一行\nsecond\r\n"
            state = {"status": "SUCCESS", "answer_sha256": handoff._sha(answer)}
            path = job / "answer.txt"
            path.write_bytes(answer.replace("\n", "\r\n").encode())
            self.assertEqual(handoff._answer(job, state), answer)
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaises(RuntimeError):
                handoff._answer(job, state)


class PeerDiagnosticTests(unittest.TestCase):
    def test_qoder_missing_session_allows_replay(self):
        detail = 'Error resuming session: Invalid session identifier "9a58".'
        self.assertEqual(failure_category(detail), "session_missing")
        self.assertEqual(failure_category("Invalid model identifier"), "model_unavailable")


@unittest.skipUnless(os.name == "nt", "Windows detached worker startup handshake")
class WindowsStartupTests(unittest.TestCase):
    def test_status_reader_does_not_lose_worker_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)
            handoff._state(job, "RUNNING", worker_pid=10)
            attempted = threading.Event()
            replace = os.replace

            def observed_replace(src, dst):
                attempted.set()
                return replace(src, dst)

            with ThreadPoolExecutor(max_workers=1) as pool, patch.object(os, "replace", observed_replace):
                with (job / "state.json").open("rb") as reader:
                    future = pool.submit(handoff._state, job, "SUCCESS", answer_sha256="receipt")
                    self.assertTrue(attempted.wait(3))
                    with self.assertRaises(FutureTimeout):
                        future.result(.08)
                    self.assertIn(b"RUNNING", reader.read())
                future.result(3)
            self.assertEqual(handoff._read(job / "state.json")["status"], "SUCCESS")

    def test_receipt_and_waiters_survive_launcher_to_worker_lease_transfer(self):
        with tempfile.TemporaryDirectory() as temp:
            scope = Path(temp).resolve()
            script = scope / "adapter.py"
            release = scope / "finish"
            script.write_text(
                "from pathlib import Path\nimport json, sys, time\n"
                "json.load(sys.stdin)\n"
                "end = time.monotonic() + 12\n"
                "while not Path(sys.argv[1]).exists() and time.monotonic() < end:\n"
                "    time.sleep(.02)\n"
                "print(json.dumps({'answer': 'done'}))\n", encoding="utf-8")
            name = "consult"
            command = handoff.prepare(scope, name, "adapter", "read", scope,
                                      {"adapter": [sys.executable, str(script), str(release)]})
            receipt = scope / name / "submit-receipt.json"
            gap, allow_spawn = threading.Event(), threading.Event()
            popen = handoff.subprocess.Popen

            def paused_spawn(argv, **options):
                if "--windows-worker" in argv:
                    gap.set()
                    if not allow_spawn.wait(8):
                        raise RuntimeError("test did not release startup")
                return popen(argv, **options)

            # Exercise the real detached child; only the parent's launch is
            # paused after RUNNING was saved but before the child owns .lock.
            with ThreadPoolExecutor(max_workers=3) as pool, patch.object(
                    handoff.subprocess, "Popen", paused_spawn), patch.object(
                    handoff, "_confirm_local", side_effect=AssertionError("launcher rewrote worker journal")):
                launch = pool.submit(handoff.launch_local, scope, name, command, receipt)
                try:
                    self.assertTrue(gap.wait(5))
                    waiter = pool.submit(handoff.wait_for_completion, scope, name, receipt)
                    observer = pool.submit(handoff.running, scope, name)
                    for future in (waiter, observer):
                        with self.assertRaises(FutureTimeout):
                            future.result(.12)
                    allow_spawn.set()
                    launch.result(8)
                    self.assertTrue(observer.result(5))
                    trace = handoff._read(receipt)
                    self.assertTrue(handoff._valid_submission(trace, name, command))
                    self.assertEqual(handoff._read(scope / name / "launch-plan.json"), trace)
                    self.assertTrue(handoff._read(scope / name / "state.json").get("worker_pid"))
                finally:
                    allow_spawn.set()
                    release.touch()
                self.assertEqual(waiter.result(8)["status"], "SUCCESS")
                self.assertEqual(handoff.verify(scope, name, command, receipt), "done")
