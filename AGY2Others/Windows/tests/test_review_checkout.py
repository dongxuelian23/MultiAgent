import json
import os
from pathlib import Path
import shlex
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import engine
import repository as repo
import workflow as w


FAKE_REVIEWER = """\
import json, os, sys, tempfile
from pathlib import Path

role = sys.argv[1]
run = Path(os.environ['FAKE_REVIEW_RUN']).resolve()
workspace = Path.cwd()
temp = Path(tempfile.gettempdir())
assert os.environ['PYTHONDONTWRITEBYTECODE'] == '1'
assert all(Path(os.environ[k]) == temp for k in ('TMP', 'TEMP', 'TMPDIR'))
assert run in temp.parents and workspace not in temp.parents
assert not (workspace / 'cache.pyc').exists()
if os.name != 'nt':
    for path in (workspace, workspace / 'content.txt', workspace / '.git'):
        assert not path.stat().st_mode & 0o222
snapshot = next(run.glob('accept/review-*/snapshot.json'))
sha = json.loads(snapshot.read_text(encoding='utf-8'))['sha256']
calls = run / (role + '-calls')
count = (int(calls.read_text()) if calls.exists() else 0) + 1
calls.write_text(str(count))
answer = {'sha256': sha, 'verdict': 'pass', 'findings': [role + str(count)]}
if role == 'agy':
    print(json.dumps({'event': 'result', 'result': {'status': 'SUCCESS', 'structured_output': answer}}))
else:
    prompt = json.load(sys.stdin)['prompt']
    assert '只读验收快照' in prompt
    if count == 2:
        assert '上次执行写入了验收副本' in prompt
    if count == 1 or os.environ.get('DIRTY_EVERY_TIME'):
        # Deliberately bypass the advisory permission guard as the checkout owner.
        workspace.chmod(workspace.stat().st_mode | 0o200)
        (workspace / 'cache.pyc').write_bytes(b'ignored artifact')
    print(json.dumps({'answer': json.dumps(answer)}))
"""


class JudgeCheckoutTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory = Path(tmp.name)
        self.run_dir = directory / "run"
        self.work = directory / "project"
        self.branch = self.run_dir / "accept"
        self.work.mkdir()
        self.branch.mkdir(parents=True)
        (self.work / "content.txt").write_bytes(b"original\n")
        (self.work / ".gitignore").write_bytes(b"*.pyc\n")
        self.tree = repo.capture(self.run_dir, self.work)
        w.save(self.run_dir / "initial-tree.json", self.tree)
        script = directory / "reviewer.py"
        script.write_text(FAKE_REVIEWER, encoding="utf-8")
        if os.name == "nt":
            executable = directory / "fake-agy.cmd"
            executable.write_text(f'@"{sys.executable}" "{script}" agy\n')
        else:
            executable = directory / "fake-agy"
            executable.write_text("#!/bin/sh\nexec " + shlex.join([sys.executable, str(script), "agy"]) + "\n")
            executable.chmod(0o700)
        self.state = {"workspace": str(self.work), "models": {}, "runtime": {
                      "agy_timeout": 20, "peer_timeout": 20, "check_timeout": 10, "check_output_bytes": 1200},
                      "providers": {"reader": [sys.executable, str(script), "reader"]}, "transport": "local",
                      "judges": ["agy", "reader"], "demo": False, "repair_rounds": 1,
                      "request": "verify content", "checks": []}
        self.plan = {"criteria": ["content correct"], "tasks": []}
        env = patch.dict(os.environ, AGY_BIN=str(executable), FAKE_REVIEW_RUN=str(self.run_dir),
                         PYTHONUTF8="1", DIRTY_EVERY_TIME="")
        env.start()
        self.addCleanup(env.stop)
        if os.name == "nt":
            # A .cmd fixture is parsed by cmd.exe. Use a short argument in
            # place of AGY's multiline prompt containing PowerShell commands.
            recorded_call = w.run_agy

            def fake_agy(prompt, cwd, **options):
                self.assertIn("只读验收快照", prompt)
                return recorded_call("verify", cwd, **dict(options, allowed=[]))

            short_prompt = patch.object(w, "run_agy", fake_agy)
            short_prompt.start()
            self.addCleanup(short_prompt.stop)

    def review(self):
        return engine.review(self.run_dir, self.state, self.plan, self.branch, self.tree)

    def test_readonly_environment_and_ignored_write_retries_only_dirty_reviewer(self):
        dest, outcome = self.review()
        self.assertTrue(outcome["passed"])
        self.assertEqual(outcome["verdicts"]["reader"]["findings"], ["reader2"])
        self.assertEqual(outcome["verdicts"]["agy"]["findings"], ["agy1"])
        self.assertEqual(w.load(dest / "reader-checkout.json")["violations"], 1)
        self.assertFalse(list(self.run_dir.glob("repo-tasks/judge-*/workspace/cache.pyc")))
        self.review()
        self.assertEqual((self.run_dir / "reader-calls").read_text(), "2")
        self.assertEqual((self.run_dir / "agy-calls").read_text(), "1")

    def test_repeat_violation_restores_checkout_and_rejects_verdict(self):
        with patch.dict(os.environ, DIRTY_EVERY_TIME="1"):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "两次修改验收副本"):
                    self.review()
        self.assertFalse(list(self.run_dir.glob("repo-tasks/judge-*/workspace/cache.pyc")))
        self.assertFalse(list(self.branch.glob("review-*/reader-verdict.json")))
        self.assertEqual((self.run_dir / "reader-calls").read_text(), "2")
        self.assertEqual(repo.capture(self.run_dir, self.work), self.tree)

    def test_resume_with_missing_git_metadata_rebuilds_before_retry(self):
        job = "judge-" + engine.digest([str(self.branch), "reader"])[:20]
        folder = repo.checkout_task(self.run_dir, job, self.tree)
        (folder / ".git").rename(folder / "damaged-git")

        def inspect(checkout, suffix, brief):
            self.assertEqual(suffix, ".readonly-retry")
            self.assertFalse((checkout / "damaged-git").exists())
            self.assertEqual(repo.capture(self.run_dir, checkout), self.tree)
            return "verified"

        result = engine.guarded_judge(self.run_dir, self.branch, "reader", self.tree, "review", inspect)
        self.assertEqual(result, "verified")

    @unittest.skipIf(os.name == "nt", "POSIX permission bits and symlinks")
    def test_restores_modes_and_leaves_symlink_target_untouched_on_error(self):
        folder = repo.checkout_task(self.run_dir, "judge-permissions", self.tree)
        source = folder / "content.txt"
        source.chmod(0o754)
        external = self.work / "content.txt"
        original = external.stat().st_mode
        (folder / "outside").symlink_to(external)
        with self.assertRaises(TimeoutError):
            with repo.protect_review_checkout(folder):
                self.assertEqual(stat.S_IMODE(source.stat().st_mode), 0o554)
                self.assertEqual(external.stat().st_mode, original)
                raise TimeoutError
        self.assertEqual(stat.S_IMODE(source.stat().st_mode), 0o754)
