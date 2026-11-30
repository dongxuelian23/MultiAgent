from contextlib import ExitStack
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
import engine
import workflow as w


class PlanningTests(unittest.TestCase):
    def test_task_overrides_and_ordered_fallbacks(self):
        state = {"models": {"work": {"codex": {"model": "global", "effort": "max",
                                               "fallback_models": ["backup", "task"]}}}}
        self.assertEqual(w.settings(state, "work", "codex", {"model": "task", "effort": "low"}),
                         {"model": "task", "effort": "low"})
        self.assertEqual(w.settings(state, "work", "codex", {"model": " ", "effort": None}),
                         {"model": "global", "effort": "max"})
        self.assertEqual(w.settings(state, "plan", "codex", {"effort": ""}), {"effort": "high"})
        self.assertEqual(engine.candidates(state, "work", "codex", "task"), ["task", "backup"])
        self.assertEqual(engine.candidates(state, "work", "qoder", "task"), ["task", None])

    def test_existing_text_run_keeps_its_selected_model(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            state = {"models": {"work": {"codex": {"model": "global", "fallback_models": ["backup"]}}}}
            task = {"peer": "codex", "model": "task"}
            prior = {"peer": "codex", "candidates": ["global", "backup"],
                     "attempts": [{"model": "global", "status": "selected"}]}
            w.save(run / "task-impl-models.json", prior)
            options = w.settings(state, "work", "codex", task)
            self.assertEqual(w._worker_models(run, "task-impl", task, options, state), prior)

    def test_new_planning_environment_and_existing_prompts(self):
        checks = ["python check.py --fast", {"shell": True, "command": "echo ready | my-check"}]
        for version in (1, 2, 3):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as temp:
                run = Path(temp)
                state = {"workspace": temp, "request": "add a feature", "models": {}, "providers": {},
                         "demo": False, "consult": ["codex"], "checks": checks, "runtime": {"peer_timeout": 30}}
                task = {"id": "impl", "files": ["main.txt"], "peer": "codex", "depends_on": [],
                        "instructions": "implement"}
                w.save(run / "availability.json", {})
                if version < 3:
                    w.save(run / "plan-format.agy-selection.json", {"index": 0})
                    if version == 2:
                        w.save(run / "plan-format.prompt-version.json", 2)
                    w.save(run / "draft-input.json", "saved historical draft prompt")
                    (run / "consult-codex").mkdir()
                    w.save(run / "consult-codex" / "job.json", {"prompt": "saved historical consult prompt"})

                def check_environment(prompt):
                    raw = prompt.split("\n本机执行环境：")[1]
                    env, _ = json.JSONDecoder().raw_decode(raw)
                    self.assertEqual(env["用户按顺序指定的本地检查"], [
                        {"option": "--check", "command": checks[0]},
                        {"option": "--shell-check", "command": checks[1]["command"]}])
                    self.assertEqual(env["协调器 Python"], sys.executable)
                    self.assertEqual(env["平台"], sys.platform)
                    self.assertEqual(env["规划和顾问的工作目录"], temp)
                    self.assertEqual(env["实施和本地检查的工作目录"], str(run / "repo-tasks" / "<独立检出>" / "workspace"))

                def fake_consults(scope, state, phase, tickets, conversation):
                    ticket, = tickets
                    if version < 3:
                        self.assertEqual(ticket.prompt, "saved historical consult prompt")
                    else:
                        check_environment(ticket.prompt)
                    return {ticket.name: "advice"}

                def fake_agy(scope, state, phase, name, prompt, **kwargs):
                    if name == "draft-receipt":
                        if version < 3:
                            self.assertEqual(prompt, "saved historical draft prompt")
                        else:
                            check_environment(prompt)
                        w.save(run / "draft-session.json", "draft")
                        return "draft"
                    fields = kwargs["schema"]["properties"]["tasks"]["items"]
                    self.assertEqual("effort" in fields["required"], version >= 2)
                    self.assertEqual("depends_on 填 []" in prompt, version >= 2)
                    self.assertEqual("pattern" in fields["properties"]["id"], version >= 3)
                    self.assertEqual("pattern" in fields["properties"]["depends_on"]["items"], version >= 3)
                    if version == 3:
                        check_environment(prompt)
                    else:
                        self.assertNotIn("本机执行环境", prompt)
                    result = dict(task)
                    # Exercise the format retry for a fresh plan missing effort.
                    if name.endswith("-format1"):
                        result["effort"] = "medium"
                    return json.dumps({"criteria": ["passes"], "tasks": [result]})

                with ExitStack() as mocks:
                    agy = mocks.enter_context(patch.object(engine, "agy", side_effect=fake_agy))
                    mocks.enter_context(patch.object(engine, "run_tickets", side_effect=fake_consults))
                    mocks.enter_context(patch.object(engine.repo, "project_context", return_value="{}"))
                    result = engine.plan(run, state)
                self.assertEqual(result["tasks"][0].get("effort"), None if version == 1 else "medium")
                self.assertEqual(agy.call_count, 2 if version == 1 else 3)

    def test_inflight_final_plan_reuses_inputs_after_checks_change(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            state = {"workspace": temp, "request": "feature", "models": {}, "providers": {}, "demo": False,
                     "consult": ["codex"], "checks": ["first-check"], "runtime": {"peer_timeout": 30}}
            w.save(run / "availability.json", {})
            w.save(run / "draft.json", {"draft": "draft", "conversation": "existing"})
            consult_inputs, final_inputs = [], []

            def consult(scope, state, phase, tickets, conversation):
                ticket, = tickets
                consult_inputs.append(ticket.prompt)
                spec = run / ticket.name / "job.json"
                if not spec.exists():
                    spec.parent.mkdir()
                    w.save(spec, {"prompt": ticket.prompt})
                return {ticket.name: "advice"}

            def final(scope, state, phase, name, prompt, **options):
                final_inputs.append((prompt, options["schema"]))
                if len(final_inputs) == 1:
                    raise RuntimeError("simulated interruption")
                return json.dumps({"criteria": ["pass"], "tasks": [{"id": "a", "peer": "codex", "effort": "low",
                                   "files": ["a.txt"], "instructions": "implement", "depends_on": []}]})

            with patch.object(engine, "run_tickets", side_effect=consult), patch.object(engine, "agy", side_effect=final):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    engine.plan(run, state)
                state["checks"] = ["updated-check"]
                state["providers"] = {"extra": ["new-adapter"]}
                engine.plan(run, state)
            self.assertIn("first-check", final_inputs[0][0])
            self.assertEqual(final_inputs[0], final_inputs[1])
            self.assertEqual(consult_inputs[0], consult_inputs[1])

    def test_task_id_limits_match_the_new_json_schemas(self):
        fields = w.PLAN["properties"]["tasks"]["items"]["properties"]
        self.assertEqual(fields["id"], fields["depends_on"]["items"])
        self.assertEqual(fields["id"], engine.REPAIR["properties"]["tasks"]["items"]["properties"]["id"])
        self.assertEqual(fields["id"]["maxLength"], 40)
        with tempfile.TemporaryDirectory() as temp:
            for key, valid in (("a", True), ("a" * 40, True), ("a-0_1", True), ("a" * 41, False),
                               ("A", False), ("1start", False), ("two words", False), ("a\n", False)):
                with self.subTest(key=key):
                    self.assertEqual(bool(re.fullmatch(fields["id"]["pattern"], key)), valid)
                    task = {"id": key, "peer": "codex", "files": ["main.txt"], "depends_on": [], "instructions": "do"}
                    plan = {"criteria": ["pass"], "tasks": [task]}
                    if valid:
                        w.check_plan(plan, Path(temp), False)
                    else:
                        with self.assertRaisesRegex(ValueError, "任务 ID"):
                            w.check_plan(plan, Path(temp), False)

    def test_repair_preserves_paths_through_omitted_tasks(self):
        # a reaches c twice through b, and e must wait for c. The model returns
        # its changes in a different order from the original plan.
        dependencies = {"a": [], "z": [], "b": ["a"], "x": ["b", "z"], "y": ["b"],
                        "c": ["x", "y"], "d": ["c"], "e": ["d"]}
        plan = {"criteria": ["correct"], "tasks": [
            {"id": key, "peer": "codex", "files": [key + ".txt"], "instructions": "implement", "depends_on": deps}
            for key, deps in dependencies.items()]}
        decision = {"blocked": "", "tasks": [{"id": key, "instructions": "fix"} for key in ("e", "c", "z", "a")]}
        with tempfile.TemporaryDirectory() as temp, patch.object(engine, "agy", return_value=json.dumps(decision)):
            result = engine.repair_plan(Path(temp), {"demo": False, "request": "feature"}, plan,
                                        {"checks": [], "verdicts": {}})
            self.assertEqual([(t["id"], t["depends_on"]) for t in result["tasks"]],
                             [("a", []), ("z", []), ("c", ["a", "z"]), ("e", ["c"])])
            w.check_plan(result, Path(temp), False)

    def test_repair_inheritance_reassignment_and_effort(self):
        with tempfile.TemporaryDirectory() as temp:
            base = {"peer": "codex", "model": "codex-primary", "effort": "max",
                    "depends_on": [], "instructions": "implement"}
            plan = {"criteria": ["passes"], "tasks": [
                dict(base, id=name, files=[name + ".txt"]) for name in ("keep", "change", "switch", "lower")]}
            changes = [{"id": "keep"}, {"id": "change", "peer": "qoder"},
                       {"id": "switch", "peer": "qoder", "model": "q2", "effort": "medium"},
                       {"id": "lower", "effort": "low"}]
            decision = {"blocked": "", "tasks": [dict(c, instructions="fix") for c in changes]}
            state = {"demo": False, "request": "feature", "scope_policy": "strict"}
            with patch.object(engine, "agy", return_value=json.dumps(decision)):
                result = engine.repair_plan(Path(temp), state, plan, {"checks": [], "verdicts": {}})
            self.assertEqual(result["criteria"], plan["criteria"])
            config = [(t["peer"], t.get("model"), t.get("effort")) for t in result["tasks"]]
            self.assertEqual(config, [("codex", "codex-primary", "max"), ("qoder", None, None),
                                      ("qoder", "q2", "medium"), ("codex", "codex-primary", "low")])
            self.assertEqual(plan["tasks"][1]["peer"], "codex")
            decision["tasks"][0]["peer"] = "absent"
            with patch.object(engine, "agy", return_value=json.dumps(decision)):
                with self.assertRaisesRegex(ValueError, "未注册"):
                    engine.repair_plan(Path(temp), state, plan, {"checks": [], "verdicts": {}})


ADAPTER = """
import json
from pathlib import Path
import sys
req = json.load(sys.stdin)
assert req["write"]
Path("main.txt").write_text(req["model"] + "/" + req["effort"], encoding="utf-8")
if "repair-neighbor" in req["prompt"]:
    Path("neighbor.txt").write_text("repaired", encoding="utf-8")
print(json.dumps({"answer": "neighbor.txt is required for the repair"}))
"""


class RepairScopeTests(unittest.TestCase):
    def test_repair_expansion_requires_approval_and_respects_inherit(self):
        for policy in ("default", "inherit"):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as temp:
                work = Path(temp).resolve() / "project"
                run = Path(temp).resolve() / "run"
                work.mkdir()
                run.mkdir()
                adapter = Path(temp) / "adapter.py"
                adapter.write_text(ADAPTER, encoding="utf-8")
                state = {"workspace": str(work), "request": "correct the code", "demo": False,
                         "models": {"work": {"fake": {"model": "stage", "effort": "max"}}},
                         "providers": {"fake": [sys.executable, "-X", "utf8", "-B", str(adapter)]},
                         "runtime": {"peer_timeout": 30}, "workers": 1, "transport": "local",
                         "scope_policy": "strict"}
                if policy == "inherit":
                    state["repair_scope_policy"] = policy
                plan = {"criteria": ["correct result"], "tasks": [
                    {"id": "impl", "peer": "fake", "model": "task", "effort": "medium", "depends_on": [],
                     "instructions": "implement", "files": ["main.txt"]}]}
                w.save(run / "initial-tree.json", engine.repo.capture(run, work))
                w.save(run / "plan.json", plan)
                engine.execute_round(run, state, run / "initial", plan)
                self.assertEqual((work / "main.txt").read_text(encoding="utf-8"), "task/medium")
                self.assertEqual(w.load(run / "initial" / "impl.json")["scope_policy"], "strict")
                repair = run / "accept-1" / "repair-1"
                repair.parent.mkdir()
                fix = dict(plan, tasks=[dict(plan["tasks"][0], instructions="repair-neighbor", effort="low")])
                with patch.object(engine, "agy", return_value='{"approve":true,"reason":"required"}') as approval:
                    if policy == "inherit":
                        with self.assertRaisesRegex(RuntimeError, "分工以外"):
                            engine.execute_round(run, state, repair, fix)
                        approval.assert_not_called()
                        self.assertFalse((work / "neighbor.txt").exists())
                        continue
                    engine.execute_round(run, state, repair, fix)
                    engine.execute_round(run, state, repair, fix)
                    approval.assert_called_once()
                    self.assertIn("neighbor.txt", approval.call_args.args[4])
                delivery = w.load(repair / "impl.json")
                self.assertTrue(delivery["applied"])
                self.assertEqual(delivery["scope_approval"]["files"], ["neighbor.txt"])
                self.assertEqual((work / "main.txt").read_text(encoding="utf-8"), "task/low")
                self.assertEqual((work / "neighbor.txt").read_text(encoding="utf-8"), "repaired")
                self.assertEqual(engine.effective_plan(run, plan)["tasks"][0]["files"], ["main.txt", "neighbor.txt"])


if __name__ == "__main__":
    unittest.main()
