from collections import Counter
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import gravity
import workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.work, self.runs, self.events = (self.root / name for name in ("project", "runs", "events"))
        self.work.mkdir()
        self.events.mkdir()
        (self.work / "smoke.py").write_text(
            "from pathlib import Path\nassert Path('value.txt').read_text() == 'ok', 'value must be ok'\n", "utf-8")
        fake = Path(__file__).with_name("fake_workflow_cli.py").resolve()
        env = {"WORKFLOW_TEST_EVENTS": str(self.events), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        for peer in ("codex", "qoder"):
            script = self.root / (peer + (".cmd" if os.name == "nt" else ""))
            if os.name == "nt":
                script.write_text(f'@"{sys.executable}" -B "{fake}" {peer} %*\n', encoding="utf-8")
            else:
                script.write_text("#!/bin/sh\nexec " + shlex.join([sys.executable, "-B", str(fake), peer]) +
                                  ' "$@"\n', encoding="utf-8")
                script.chmod(0o755)
            env[peer.upper() + "_BIN"] = str(script)
        stack.enter_context(patch.dict(os.environ, env))
        stack.enter_context(patch.object(workflow, "availability", return_value={}))
        # Use the real recorder with a Python CLI stub. A .cmd wrapper would split multiline AGY prompts.
        recorder = [sys.executable, "-B", str(Path(gravity.__file__).resolve()), "--record"]
        popen = subprocess.Popen

        def with_fake_agy(command, *args, **kwargs):
            if command == recorder:
                command = [sys.executable, "-B", str(fake), "--record"]
            return popen(command, *args, **kwargs)

        stack.enter_context(patch.object(subprocess, "Popen", with_fake_agy))

    def cli(self, *args):
        output = io.StringIO()
        with patch.object(sys, "argv", ["workflow.py", *map(str, args)]), redirect_stdout(output):
            workflow.main()
        return output.getvalue()

    def start(self, *args):
        self.cli("--runs-dir", self.runs, "--workspace", self.work, "--request", "Write value.txt", *args)
        run, = self.runs.glob("run-*")
        return run

    def counts(self, phase):
        calls = [json.loads(path.read_text("utf-8")) for path in self.events.iterdir()]
        return Counter(peer for kind, peer in calls if kind == phase)

    def test_checkpoint_repair_and_resume(self):
        argv = [sys.executable, "-B", "smoke.py"]
        check = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
        run = self.start("--until", "work", "--check", check, "--review-qoder")
        self.assertEqual(workflow.load(run / "request.json")["transport"], "local")
        self.assertEqual(workflow.load(run / "progress.json")["status"], "worked")
        self.assertIn('"worked"', self.cli("--status", run))
        self.assertEqual((self.work / "value.txt").read_text(), "initial")
        self.assertFalse(list(run.glob("accept-*")))
        self.assertFalse(self.counts("judge"))
        receipt = run / "initial" / "task-value" / "submit-receipt.json"
        before = receipt.read_bytes()
        self.assertEqual(workflow.load(receipt)["transport"], "local")

        self.cli("--resume", run, "--until", "review")
        self.assertEqual(receipt.read_bytes(), before)
        self.assertEqual(self.counts("work"), {"codex": 2})
        self.assertEqual(self.counts("dispatch"), {})
        self.assertEqual(self.counts("repair"), {"agy": 1})
        self.assertEqual(self.counts("judge"), {"agy": 1, "codex": 1, "qoder": 1})
        failed, = [r for p in run.glob("accept-*/review-*/result.json") if not (r := workflow.load(p))["passed"]]
        self.assertEqual(failed["skipped_judges_reason"], "check_failed")
        self.assertEqual(failed["verdicts"], {})
        self.assertIn("value must be ok", failed["checks"][0]["output"])
        self.assertTrue(Path(failed["checks"][0]["log"]).is_file())
        self.assertTrue(list(run.glob("accept-*/repair-1/plan.json")))
        self.assertTrue(workflow.load(run / "result.json")["passed"])
        self.cli("--resume", run)
        self.cli("--resume", run, "--until", "work")
        self.assertEqual(workflow.load(run / "progress.json")["status"], "passed")
        self.assertEqual(sum(self.counts("work").values()), 2)
        self.assertEqual(sum(self.counts("judge").values()), 3)

    def test_external_unplanned_change_and_explicit_review(self):
        run = self.start("--until", "work", "--profile", "quick")
        (self.work / "external.txt").write_text("user change", "utf-8")
        with self.assertRaisesRegex(RuntimeError, "验收未通过"):
            self.cli("--resume", run)
        result = workflow.load(run / "result.json")
        self.assertEqual(result["skipped_judges_reason"], "unplanned_files")
        self.assertEqual(result["unplanned_paths"], ["external.txt"])
        self.assertFalse(self.counts("judge"))
        with self.assertRaisesRegex(RuntimeError, "验收未通过"):
            self.cli("--resume", run, "--review-on-check-fail")
        self.assertEqual(self.counts("judge"), {"agy": 1, "codex": 1})
        self.assertFalse(workflow.load(run / "result.json")["passed"])
        self.assertEqual((self.work / "external.txt").read_text(), "user change")

    def test_upgrade_finishes_old_failed_panel_and_reuses_raw_judge_receipt(self):
        import engine

        argv = [sys.executable, "-B", "smoke.py"]
        check = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
        run = self.start("--until", "work", "--check", check, "--profile", "quick")
        review = engine.independent_reviews

        def old_panel(run, state, dest, tree, stamp, packet):
            (dest / "readonly-brief.json").unlink()
            return review(run, state, dest, tree, stamp, packet)

        with patch.object(engine, "independent_reviews", old_panel), self.assertRaisesRegex(RuntimeError, "验收未通过"):
            self.cli("--resume", run, "--review-on-check-fail", "--repair-rounds", 0)
        failed = workflow.load(run / "result.json")
        dest = run / failed["review"]
        (dest / "codex-verdict.json").unlink()
        state = workflow.load(run / "request.json")
        del state["review_on_check_fail"]
        workflow.save(run / "request.json", state)

        self.cli("--resume", run, "--repair-rounds", 1)
        self.assertEqual(workflow.load(dest / "result.json"), failed)
        self.assertEqual(workflow.load(dest / "codex-verdict.json"), failed["verdicts"]["codex"])
        self.assertTrue(workflow.load(run / "result.json")["passed"])
        self.assertEqual(self.counts("judge"), {"agy": 2, "codex": 2})  # failed version + repaired version

    def test_old_agy_receipt_and_transport_survive_resume(self):
        run = self.start("--until", "work", "--dispatch", "agy")
        job = run / "initial" / "task-value"
        receipt = job / "submit-receipt.json"
        batch = workflow.load(job / "launch-plan.json")["stage"]
        self.assertTrue((job.parent / (batch + ".json")).is_file())
        # Older AGY runs could stop after the batch trace and before saving the per-job receipt/delivery.
        receipt.unlink()
        record = run / "initial" / "value.json"
        saved = workflow.load(record)
        workflow.save(record, {k: v for k, v in saved.items() if k in ("checkout", "base", "scope_policy")})
        state = workflow.load(run / "request.json")
        for name in ("review_on_check_fail", "repair_scope_policy", "peer_fallbacks"):
            state.pop(name, None)
        workflow.save(run / "request.json", state)
        self.assertIn("task-value", self.cli("--status", run))
        self.cli("--resume", run, "--profile", "quick")
        self.assertEqual(workflow.load(run / "request.json")["transport"], "agy")
        self.assertEqual(workflow.load(receipt)["transport"], "agy")
        self.assertEqual(self.counts("work"), {"codex": 1})
        self.assertEqual(self.counts("dispatch"), {"agy": 3})  # consult, work and Codex review
        self.assertTrue(workflow.load(run / "result.json")["passed"])

    def test_legacy_text_delivery_and_review_resume_from_saved_records(self):
        import hashlib

        run = self.root / "legacy-run"
        run.mkdir()
        state = {"workspace": str(self.work), "request": "Keep old delivery", "demo": False,
                 "consult": ["codex"], "checks": [], "models": {}}
        task = {"id": "value", "peer": "codex", "files": ["value.txt"], "depends_on": [], "instructions": "write"}
        plan = {"criteria": ["delivered"], "tasks": [task]}
        workflow.save(run / "request.json", state)
        workflow.save(run / "plan.json", plan)
        (self.work / "value.txt").write_text("delivered", encoding="utf-8")
        workflow.save(run / "dispatch-value-applied.json", {"value.txt": workflow._file_digest("delivered")})
        job = run / "task-value"
        job.mkdir()
        workflow.save(job / "state.json", {"status": "SUCCESS", "answer_sha256": "old-answer-digest"})
        evidence = {"request": state["request"], "criteria": plan["criteria"], "files": {"value.txt": "delivered"},
                    "assignments": [{"peer": "codex", "files": ["value.txt"], "status": "SUCCESS",
                                     "answer_sha256": "old-answer-digest"}], "checks": []}
        stamp = hashlib.sha256(workflow.compact(evidence).encode()).hexdigest()
        review = run / ("review-" + stamp[:16])
        review.mkdir()
        for peer in ("agy", "codex"):
            workflow.save(review / (peer + "-verdict.json"), {"sha256": stamp, "verdict": "pass", "findings": ["ok"]})
        (review / "summary.txt").write_text("saved legacy summary", encoding="utf-8")

        self.cli("--status", run)
        self.assertIn("saved legacy summary", self.cli("--resume", run))
        self.assertEqual(workflow.load(run / "progress.json")["status"], "passed")
        self.assertEqual(workflow.load(run / "result.json")["snapshot"], stamp)
        self.assertFalse(list(self.events.iterdir()))

    def test_quota_handoff_keeps_partial_edits_and_consult_identity(self):
        models = self.root / "models.json"
        workflow.save(models, {"work": {"codex": {"model": "primary", "fallback_models": ["backup"]}}})
        failures = {"codex": {"consult": {"*": "[quota]"}, "work": {"*": "[quota]"},
                              "judge": {"*": "[quota]"}}}
        with patch.dict(os.environ, WORKFLOW_TEST_FAILURES=json.dumps(failures)):
            run = self.start("--models", models, "--peer-fallback", "codex:qoder:chosen:low", "--profile", "quick")
        self.assertEqual((self.work / "value.txt").read_text("utf-8"), "partial from codex continued by qoder")
        self.assertEqual(self.counts("work"), {"codex": 2, "qoder": 1})
        self.assertEqual(self.counts("consult"), {"codex": 1, "qoder": 1})
        self.assertEqual(self.counts("judge"), {"codex": 1, "qoder": 1, "agy": 1})
        self.assertTrue((run / "consult-codex.peer-fallback.json").is_file())
        task = workflow.load(run / "initial" / "value.json")
        self.assertEqual(task["actual_peer"], "qoder")
        self.assertEqual(len(task["peer_fallback"][0]["jobs"]), 2)
        opts = workflow.load(run / "initial" / task["job"] / "job.json")
        self.assertEqual((opts["model"], opts["effort"]), ("chosen", "low"))
        outcome = workflow.load(run / "result.json")
        self.assertTrue(outcome["passed"])
        self.assertEqual(outcome["review_providers"], {"agy": ["agy"], "qoder": ["codex"]})
        self.assertEqual(outcome["verdicts"]["codex"]["peer_fallback"]["model"], "chosen")

    def test_resume_quota_judge_merges_with_delivered_seat(self):
        run = self.start("--until", "work", "--review-qoder")
        with patch.dict(os.environ, WORKFLOW_TEST_FAILURES=json.dumps({"codex": {"judge": {"*": "[quota]"}}})):
            with self.assertRaisesRegex(RuntimeError, "quota"):
                self.cli("--resume", run)
            before = self.counts("judge")
            self.assertEqual(before, {"agy": 1, "codex": 1, "qoder": 1})
            summary = self.cli("--resume", run, "--peer-fallback", "codex:qoder")
        self.assertIn("席位合并", summary)
        self.assertEqual(self.counts("judge"), before)
        result = workflow.load(run / "result.json")
        self.assertTrue(result["passed"])
        self.assertEqual(result["review_providers"], {"agy": ["agy"], "qoder": ["codex", "qoder"]})
        self.assertEqual(result["verdicts"]["codex"]["peer_fallback"]["shared_with"], "qoder")

    def test_mixed_model_failures_cannot_transfer_peer(self):
        models = self.root / "models.json"
        workflow.save(models, {"work": {"codex": {"model": "bad", "fallback_models": ["limited"]}}})
        failures = {"codex": {"work": {"bad": "model not found", "limited": "[quota]"}}}
        with patch.dict(os.environ, WORKFLOW_TEST_FAILURES=json.dumps(failures)):
            with self.assertRaisesRegex(RuntimeError, "quota"):
                self.start("--models", models, "--peer-fallback", "codex:qoder")
        self.assertEqual(self.counts("work"), {"codex": 2})
        self.assertFalse(list(self.runs.glob("run-*/initial/*.peer-fallback.json")))

    def test_resume_changed_effort_retries_whole_chain_then_transfers(self):
        models = self.root / "models.json"
        choices = {"model": "primary", "fallback_models": ["backup"], "effort": "high"}
        workflow.save(models, {"plan": {"codex": choices}})
        failures = {"codex": {"consult": {"*": "[quota]"}}}
        with patch.dict(os.environ, WORKFLOW_TEST_FAILURES=json.dumps(failures)):
            with self.assertRaisesRegex(RuntimeError, "quota"):
                self.start("--models", models, "--until", "plan")
            run, = self.runs.glob("run-*")
            choices["effort"] = "low"
            workflow.save(models, {"plan": {"codex": choices}})
            self.cli("--resume", run, "--models", models, "--peer-fallback", "codex:qoder", "--until", "plan")
        self.assertEqual(self.counts("consult"), {"codex": 4, "qoder": 1})
        for job in ("consult-codex", "consult-codex.model1"):
            self.assertEqual(workflow.load(run / job / "job.json")["effort"], "low")
        self.assertTrue((run / "plan.json").is_file())

    def test_historical_judge_profile_survives_recovery_and_profile_switch(self):
        run = self.start("--until", "work")
        failures = {"codex": {"judge": {"*": "[quota]"}}, "qoder": {"judge": {"*": "invalid API key"}}}
        with patch.dict(os.environ, WORKFLOW_TEST_FAILURES=json.dumps(failures)):
            with self.assertRaisesRegex(RuntimeError, "auth"):
                self.cli("--resume", run, "--peer-fallback", "codex:qoder")
        dest, = run.glob("accept-*/review-*")
        initial_signature = workflow.load(dest / "agy-verdict-receipt.agy-selection.json")["input"]
        # Historic panels only recorded AGY's request hash and each peer's actual input.
        (dest / "agy-verdict.json").unlink()
        for peer in ("agy", "codex"):
            (dest / (peer + "-review-profile.json")).unlink()
        self.cli("--resume", run, "--profile", "quick")
        self.assertTrue(workflow.load(run / "result.json")["passed"])
        self.assertEqual(self.counts("judge"), {"agy": 1, "codex": 1, "qoder": 2})
        self.assertEqual(workflow.load(dest / "agy-verdict-receipt.agy-selection.json")["input"], initial_signature)
        for peer in ("agy", "codex"):
            self.assertEqual(workflow.load(dest / (peer + "-review-profile.json")), "full")
        self.assertTrue((dest / "summary-quick.txt").is_file())

    def test_legacy_candidate_cursor_keeps_matching_prefix_only(self):
        import engine

        pref = {"model": "a", "fallback_models": ["b", "c"], "effort": "low"}
        state = {"models": {"plan": {"codex": pref}}, "runtime": {"peer_timeout": 30}, "providers": {}}
        prompt, name = "consult", "consult-codex"
        old_sig = engine.digest([["a", "b", "c"], prompt, str(self.work), "codex", False])
        selection = self.root / (name + ".selection.json")
        for job, model in ((name, "a"), (name + ".model1", "b")):
            folder = self.root / job
            folder.mkdir()
            workflow.save(folder / "state.json", {"status": "ERROR", "error": "quota"})
            workflow.save(folder / "job.json", {"peer": "codex", "model": model, "effort": "high",
                                              "workspace": str(self.work.resolve()), "prompt": prompt, "write": False})
        for model_effort, expected_index in (("low", 0), ("high", 2)):
            with self.subTest(model_effort=model_effort):
                pref["effort"] = model_effort
                workflow.save(selection, {"signature": old_sig, "index": 2})
                ticket = engine.Ticket(self.root, name, state, "plan", "codex", prompt, self.work)
                self.assertEqual(ticket.index, expected_index)
                self.assertEqual(workflow.load(selection), {"signature": ticket.signature, "index": expected_index})

    def test_live_old_effort_failure_retries_current_primary(self):
        import engine
        import handoff

        pref = {"model": "a", "fallback_models": ["b"], "effort": "low"}
        state = {"models": {"work": {"codex": pref}}, "runtime": {"peer_timeout": 30},
                 "providers": {}, "transport": "local"}
        job = self.root / "task-value"
        command = handoff.prepare(self.root, job.name, "codex", "edit", self.work,
                                  {"model": "a", "effort": "high", "write": True})
        workflow.save(job / "state.json", {"status": "RUNNING"})
        workflow.save(job / "submit-receipt.json", dict(handoff.dispatch_intent("local", job.name, command),
                                                       status="SUCCESS"))
        ticket = engine.Ticket(self.root, job.name, state, "work", "codex", "edit", self.work, write=True)
        with patch.object(handoff, "running", return_value=True), patch.object(handoff, "prepare", return_value=command):
            ticket.prepare()
        workflow.save(job / "state.json", {"status": "ERROR", "error": "quota"})
        self.assertIsNone(ticket.finish())
        ticket.prepare()
        self.assertEqual(ticket.job, job.name)
        self.assertEqual(workflow.load(job / "job.json")["effort"], "low")
