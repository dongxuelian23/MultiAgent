import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
from checks import run_checks
from operations import archive_run
from peers import start_cli


@unittest.skipUnless(os.name == "nt", "Windows process and file locking")
class WindowsWorkflowTests(unittest.TestCase):
    def test_cmd_peer_runs_without_a_visible_console_and_preserves_pipes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probe = root / "probe.py"
            probe.write_text(
                "import ctypes, sys\n"
                "window = ctypes.windll.kernel32.GetConsoleWindow\n"
                "window.restype = ctypes.c_void_p\n"
                "visible = ctypes.windll.user32.IsWindowVisible\n"
                "visible.argtypes = [ctypes.c_void_p]\n"
                "print('visible', visible(window()))\n"
                "print(input())\n"
                "print('diagnostic', file=sys.stderr)\n"
                "sys.exit(17)\n", encoding="utf-8")
            wrapper = root / "codex.cmd"
            wrapper.write_text(f'@"{sys.executable}" -B "%~dp0probe.py"\n', encoding="utf-8")
            with patch.object(subprocess, "Popen", wraps=subprocess.Popen) as launch:
                worker, guard = start_cli([str(wrapper)], root, subprocess.PIPE, 10)
            with worker:
                stdout, stderr = worker.communicate("job input\n", timeout=10)
            self.assertTrue(launch.call_args.kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW)
            self.assertIsNone(guard)
            self.assertEqual(stdout.splitlines(), ["visible 0", "job input"])
            self.assertEqual(stderr.strip(), "diagnostic")
            self.assertEqual(worker.returncode, 17)

    def test_archive_verifies_nonempty_locked_file(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "run"
            run.mkdir()
            for name in ("request.json", "result.json"):
                (run / name).write_bytes(b"{}")
            (run / ".workflow.lock").write_bytes(b"locked bytes")
            archive = archive_run(run)
            with tarfile.open(archive) as stream:
                self.assertEqual(stream.extractfile("run/.workflow.lock").read(), b"locked bytes")

    def test_check_collects_output_after_parent_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "parent.py"
            parent.write_text(
                "import subprocess, sys\n"
                "subprocess.Popen([sys.executable, '-c', "
                "\"import time; time.sleep(.2); print('child completed')\"])\n",
                encoding="utf-8",
            )
            command = subprocess.list2cmdline([sys.executable, str(parent)])
            result, = run_checks(directory, [command], timeout=10)
            self.assertEqual(result["exit_code"], 0, result["output"])
            self.assertEqual(result["output"], "child completed")
