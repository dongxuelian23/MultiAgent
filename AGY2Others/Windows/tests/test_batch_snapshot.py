import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import engine
import workflow


# Each local provider reads its inputs from its own working directory.
ADAPTER = r"""
import json
from pathlib import Path
import sys

request = json.load(sys.stdin)
task, _ = json.JSONDecoder().raw_decode(request["prompt"].split("\n任务 ", 1)[1])
inputs = [Path(name).read_bytes() for name in task["instructions"].split()]
Path(task["files"][0]).write_bytes(b"".join(inputs) + task["id"].encode() + b"\n")
print(json.dumps({"answer": "Delivered"}))
"""


def task(name, output, inputs, depends_on=()):
    return {"id": name, "peer": "reader", "files": [output], "instructions": inputs,
            "depends_on": list(depends_on)}


class BatchSnapshotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name).resolve()
        self.work, self.run = root / "project", root / "run"
        self.scope = self.run / "initial"
        self.work.mkdir()
        self.scope.mkdir(parents=True)
        (self.work / "seed.txt").write_bytes(b"original\n")
        adapter = root / "reader.py"
        adapter.write_text(ADAPTER, encoding="utf-8")
        self.state = {"workspace": str(self.work), "request": "Copy the inputs", "demo": False,
                      "models": {}, "workers": 3, "transport": "local", "runtime": {"peer_timeout": 30},
                      "providers": {"reader": [sys.executable, "-X", "utf8", "-B", str(adapter)]}}

    def run_tasks(self, *tasks):
        with patch.object(engine.repo, "capture", wraps=engine.repo.capture) as capture:
            engine.execute_round(self.run, self.state, self.scope, {"criteria": [], "tasks": tasks})
        return capture.call_count

    def record(self, name):
        return workflow.load(self.scope / (name + ".json"))

    def test_new_peers_share_a_base_and_dependent_worker_reads_both_deliveries(self):
        tasks = (task("left", "left.txt", "seed.txt"), task("right", "right.txt", "seed.txt"),
                 task("join", "result.txt", "left.txt right.txt", ["left", "right"]))
        self.assertEqual(self.run_tasks(*tasks), 2)
        self.assertEqual(self.record("left")["base"], self.record("right")["base"])
        self.assertNotEqual(self.record("left")["base"], self.record("join")["base"])
        self.assertEqual((self.work / "result.txt").read_bytes(), b"original\nleft\noriginal\nright\njoin\n")
        self.assertEqual(self.run_tasks(*tasks), 0)

    def test_resume_publishes_saved_tree_before_next_new_checkout(self):
        base = engine.repo.capture(self.run, self.work)
        checkout = engine.repo.checkout_task(self.run, "saved", base)
        (checkout / "seed.txt").write_bytes(b"recovered delivery\n")
        tree = engine.repo.collect_task(self.run, "saved", base, ["seed.txt"])
        workflow.save(self.scope / "saved.json", {"checkout": "saved", "base": base, "tree": tree})
        (self.work / "user.txt").write_bytes(b"user change\n")
        # With an interrupted publication between two new tasks, the latter must
        # see the recovered delivery as well as edits already present on resume.
        self.run_tasks(task("before", "before.txt", "user.txt"), task("saved", "seed.txt", ""),
                       task("after", "after.txt", "seed.txt user.txt"))
        self.assertEqual(self.record("saved")["base"], base)
        self.assertTrue(self.record("saved")["applied"])
        self.assertEqual((self.work / "after.txt").read_bytes(), b"recovered delivery\nuser change\nafter\n")

    def test_serialized_writers_read_latest_bytes_without_an_explicit_dependency(self):
        self.state["shared_files"] = "serialize"
        self.assertEqual(self.run_tasks(task("first", "seed.txt", "seed.txt"),
                                        task("second", "seed.txt", "seed.txt")), 2)
        self.assertEqual((self.work / "seed.txt").read_bytes(), b"original\nfirst\nsecond\n")


if __name__ == "__main__":
    unittest.main()
