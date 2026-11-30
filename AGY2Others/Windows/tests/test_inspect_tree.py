import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import engine
import inspect_tree
import repository as repo


class RawReviewTreeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.work = root / "source"
        self.run_dir = root / "run"
        self.work.mkdir()
        self.run_dir.mkdir()
        repo._git(["init", "--quiet", str(self.work)])
        (self.work / ".gitattributes").write_bytes(b"*.txt text eol=crlf filter=example\n")
        (self.work / ".gitignore").write_bytes(b"*.pyc\n")
        (self.work / "hello.txt").write_bytes(b"hello\r\n")
        repo._git(["add", "."], cwd=self.work)
        # The source Git index holds LF while the private acceptance tree pins CRLF.
        self.assertEqual(repo._git(["show", ":hello.txt"], cwd=self.work), b"hello\n")
        self.tree = repo.capture(self.run_dir, self.work)
        self.checkout = repo.checkout_task(self.run_dir, "judge-tree", self.tree)
        self.packet = self.run_dir / "snapshot.json"
        packet = {"repository": {"tree": self.tree, "changed_count": 1}}
        packet["sha256"] = engine.digest(packet)
        self.packet.write_text(json.dumps(packet), encoding="utf-8")

    def assert_dirty(self):
        self.assertFalse(repo.review_checkout_intact(self.run_dir, self.checkout, self.tree))
        with self.assertRaises((OSError, RuntimeError, ValueError)):
            inspect_tree.verify(self.packet, self.checkout)

    def test_crlf_and_filters_are_verified_using_raw_bytes_without_git_writes(self):
        repo._git(["config", "filter.example.required", "true"], cwd=self.checkout)
        db = self.run_dir / "repository.git"
        def git_state():
            files = [self.checkout / ".git" / "index", *(db / "objects").rglob("*"), *(db / "refs").rglob("*")]
            return {path: (path.stat().st_mtime_ns, path.stat().st_size) for path in files if path.is_file()}
        before = git_state()
        self.assertEqual((self.checkout / "hello.txt").read_bytes(), b"hello\r\n")
        self.assertIn("工作副本与约定版本一致", inspect_tree.verify(self.packet, self.checkout))
        self.assertTrue(repo.review_checkout_intact(self.run_dir, self.checkout, self.tree))
        (self.checkout / "hello.txt").write_bytes(b"hello\n")
        self.assert_dirty()
        self.assertEqual(git_state(), before)

    def test_missing_extra_ignored_file_and_empty_directory(self):
        original = self.checkout / "hello.txt"
        original.unlink()
        self.assert_dirty()
        original.write_bytes(b"hello\r\n")
        ignored = self.checkout / "generated.pyc"
        ignored.touch()
        self.assert_dirty()
        ignored.unlink()
        (self.checkout / "generated").mkdir()
        self.assert_dirty()

    def test_detect_executable_bit_change(self):
        if os.name == "nt":
            repo._git(["update-index", "--chmod=+x", "hello.txt"], cwd=self.checkout)
        else:
            (self.checkout / "hello.txt").chmod(0o755)
        self.assert_dirty()

    def test_detects_binary_change_after_multiple_chunks(self):
        binary = self.work / "large.bin"
        with binary.open("wb") as output:
            output.seek(3 * 1024 * 1024)
            output.write(b"\xff")
        tree = repo.capture(self.run_dir, self.work)
        checkout = repo.checkout_task(self.run_dir, "judge-binary", tree)
        self.assertTrue(repo.review_checkout_intact(self.run_dir, checkout, tree))
        with (checkout / binary.name).open("r+b") as output:
            output.seek(-1, os.SEEK_END)
            output.write(b"\x00")
        self.assertFalse(repo.review_checkout_intact(self.run_dir, checkout, tree))

    def test_symlink_payload_is_verified_as_link_bytes(self):
        (self.work / "other.txt").write_bytes(b"hello\r\n")
        try:
            (self.work / "alias").symlink_to("hello.txt")
        except OSError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
                self.skipTest("creating symlinks requires Windows Developer Mode or privilege")
            raise
        tree = repo.capture(self.run_dir, self.work)
        checkout = repo.checkout_task(self.run_dir, "judge-links", tree)
        self.assertTrue(repo.review_checkout_intact(self.run_dir, checkout, tree))
        (checkout / "alias").unlink()
        (checkout / "alias").symlink_to("other.txt")
        self.assertFalse(repo.review_checkout_intact(self.run_dir, checkout, tree))
