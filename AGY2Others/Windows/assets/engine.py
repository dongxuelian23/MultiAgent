"""Checkpointed execution for new runs. Historical text-only runs retain their entry point."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid

import workflow as w
import handoff
import repository as repo
from peers import failure_category
from runtime_lock import exclusive
from workflow import model_candidates as candidates


def digest(value):
    return hashlib.sha256(w.compact(value).encode()).hexdigest()


def note(text, limit=3000):
    return text if len(text) <= limit else text[:limit // 2] + "\n…\n" + text[-limit // 2:]


def agy_input_digest(folder, prompt, commands, conversation, schema, dependency_paths=None):
    inputs = [str(folder), prompt, commands, conversation, schema]
    if dependency_paths:
        inputs.append(dependency_paths)
    return digest(inputs)


def agy(scope, state, phase, name, prompt, *, cwd=None, allowed=(), conversation=None, schema=None):
    from runtime_lock import claim, release
    folder = Path(cwd or state["workspace"]).resolve()
    commands = tuple(allowed)
    options = {}
    if cwd and phase == "review":
        options["readonly_tmp"] = scope / (name + ".tmp")
    if cwd and phase in ("work", "review") and state.get("dependency_paths"):
        options["dependency_paths"] = state["dependency_paths"]
    sig = agy_input_digest(folder, prompt, commands, conversation, schema, options.get("dependency_paths"))
    effort = w.settings(state, phase, "agy").get("effort")
    models = candidates(state, phase, "agy")
    policy = digest([models, effort])
    journal = scope / (name + ".agy-selection.json")
    previous = w.load(journal) if journal.is_file() else {}
    # Migrate existing receipts written before this journal was introduced.
    if not previous:
        legacy = {0: scope / (name + ".json")}
        for path in scope.glob(name + "-m[0-9]*.json"):
            suffix = path.stem[len(name) + 2:]
            if suffix.isdigit():
                legacy[int(suffix)] = path
        for index, path in sorted(legacy.items()):
            report = w.load(path) if path.is_file() else {}
            if report.get("request_sha256") != sig:
                continue
            model = report.get("model")
            matches = index < len(models) and model == models[index] and report.get("effort") == effort
            previous = {"input":sig, "policy":policy if matches else None, "index":index, "generation":0}
    same_input = previous.get("input") == sig
    unchanged = same_input and previous.get("policy") == policy
    generation = int(previous.get("generation",0)) + int(bool(previous) and not unchanged)

    def receipt(gen, index):
        return scope / (name + (f"-g{gen}" if gen else "") + (f"-m{index}" if index else "") + ".json")

    def finish(answer, path):
        if name == "draft-receipt":
            w.save(scope / "draft-session.json", w.load(path).get("conversation_id"))
        return answer

    if same_input:
        # Wait on the old recorder's real lease before deciding whether to start
        # a model from a changed policy. A failure here must not replay the old model.
        old_path = receipt(previous.get("generation",0), previous["index"])
        lock_path = old_path.with_suffix(".agy-lock")
        live = False
        if lock_path.is_file():
            with lock_path.open("a") as lock:
                try:
                    claim(lock, False)
                except BlockingIOError:
                    live = True
                    claim(lock)
                release(lock)
        report = w.load(old_path) if old_path.is_file() else {}
        cache = old_path.with_suffix(".answer.json")
        # A dispatcher may explicitly request a fresh launch after a worker was
        # re-armed; it owns validation of tool receipts. Never substitute a stale ACK.
        if (report.get("request_sha256") == sig and report.get("status") == "SUCCESS" and cache.is_file()
                and (not commands or live or not name.startswith("submit-"))):
            saved = w.load(cache)
            if saved.get("request_sha256") == sig and isinstance(saved.get("answer"),str):
                return finish(saved["answer"], old_path)
    start = previous["index"] if unchanged else 0
    for index in range(start, len(models)):
        path = receipt(generation, index)
        w.save(journal, {"input":sig, "policy":policy, "generation":generation, "index":index,
                         "model":models[index], "effort":effort})
        for attempt in range(2):
            try:
                answer = w.run_agy(prompt, folder, model=models[index], effort=effort, allowed=commands,
                                   conversation=conversation, schema=schema,
                                   timeout=state["runtime"]["agy_timeout"], receipt=path, **options)
                return finish(answer, path)
            except (OSError, RuntimeError, TimeoutError) as error:
                cat = failure_category(error, str(error))
                if cat in ("auth", "permission"):
                    raise
                if cat in ("timeout", "provider") and attempt == 0:
                    continue
                if index + 1 < len(models) and cat in ("timeout", "provider", "model_unavailable", "quota"):
                    break
                raise


def structured(scope, state, phase, name, prompt, schema, validator, **kwargs):
    for attempt in range(3):
        label = name if attempt == 0 else f"{name}-format{attempt}"
        raw = agy(scope, state, phase, label, prompt, schema=schema, **kwargs)
        try:
            value = w.response_json(raw)
            validator(value)
            return value
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            if attempt == 2:
                raise ValueError(f"{name} 连续三次返回无效结构：{error}") from error
            prompt += "\n上次的结构校验问题：" + str(error) + "。请保留原任务目标并更正。"


class SharedReviewSeat(RuntimeError):
    """The explicitly selected substitute already has a seat with the same settings."""

    def __init__(self, target):
        super().__init__(target)
        self.target = target


class Ticket:
    def __init__(self, scope, name, state, phase, peer, prompt, workspace, *, write=False,
                 model=None, effort=None):
        self.scope, self.name, self.state, self.phase = scope, name, state, phase
        self.prompt, self.workspace, self.write = prompt, workspace, write
        self.source = peer
        self.routes = [rule for rule in state.get("peer_fallbacks", []) if rule["source"] == peer]
        self.switch_log = scope / (name + ".peer-fallback.json")
        self.task_key = digest([peer, prompt, str(Path(workspace).resolve()), write])
        self.switches = []
        if self.switch_log.is_file():
            saved = w.load(self.switch_log)
            if saved["task"] != self.task_key:
                raise ValueError(f"{name} 的接管记录与当前工单不一致")
            self.switches = saved["switches"]
            if any(item["rule"] not in self.routes for item in self.switches):
                raise ValueError(f"{name} 缺少原先授权的 --peer-fallback 设置")
        if self.switches:
            rule = self.switches[-1]["rule"]
            peer, model, effort = rule["target"], rule.get("model"), rule.get("effort")
        self.select_peer(peer, model, effort)

    def select_peer(self, peer, model, effort):
        state, phase = self.state, self.phase
        self.peer = peer
        self.stem = self.name + (f".fallback{len(self.switches)}" if self.switches else "")
        self.models = candidates(state, phase, peer, model)
        self.options = w.settings(state, phase, peer, {"model": model, "effort": effort})
        self.options.update(timeout=state["runtime"]["peer_timeout"], write=self.write, retries=1)
        if phase in ("work", "review") and state.get("dependency_paths"):
            self.options["dependency_paths"] = state["dependency_paths"]
        if peer in state["providers"]:
            self.options["adapter"] = state["providers"][peer]
        self.selection = self.scope / (self.stem + ".selection.json")
        old_inputs = [self.models, self.prompt, str(self.workspace), peer, self.write]
        self.policy = {key: self.options.get(key) for key in ("effort", "adapter", "dependency_paths")}
        self.signature = digest([*old_inputs, self.policy])
        selected = w.load(self.selection) if self.selection.exists() else {}
        self.index = 0
        index = selected.get("index", 0)
        if type(index) is int and 0 <= index < len(self.models):
            if selected.get("signature") == self.signature:
                self.index = index
            elif selected.get("signature") == digest(old_inputs):
                # Old cursors omitted effort and adapter settings. Keep only the
                # prefix actually attempted under the current configuration.
                for i in range(index):
                    job = self.scope / self.model_job(i)
                    if not (job / "state.json").is_file() or not (job / "job.json").is_file():
                        break
                    if w.load(job / "state.json").get("status") != "ERROR" or not self.matches_attempt(
                            w.load(job / "job.json"), self.models[i]):
                        break
                    self.index = i + 1
                w.save(self.selection, {"signature": self.signature, "index": self.index})
        self.command = None
        self.receipt = None

    def model_job(self, index):
        return f"{self.stem}.model{index}" if index else self.stem

    def matches_attempt(self, spec, model):
        return (spec.get("model") == model and spec.get("peer") == self.peer
                and spec.get("prompt") == self.prompt and bool(spec.get("write")) == self.write
                and Path(spec["workspace"]) == Path(self.workspace).resolve()
                and all(spec.get(k) == v for k, v in self.policy.items()))

    def next_route(self):
        tried = [item["rule"] for item in self.switches]
        return next((rule for rule in self.routes if rule not in tried), None)

    def switch_after_quota(self):
        rule = self.next_route()
        if not rule:
            return False
        # Persisted failures also support adding a substitute on --resume. Check every
        # model and its real launch receipt before transferring this working copy.
        exhausted = []
        for index, model in enumerate(self.models):
            job = self.model_job(index)
            directory = self.scope / job
            try:
                status = w.load(directory / "state.json")
                spec = w.load(directory / "job.json")
                receipt = w.load(directory / "submit-receipt.json")
            except FileNotFoundError:
                return False
            if (status.get("status") != "ERROR" or status.get("error") != "quota"
                    or not self.matches_attempt(spec, model)
                    or not handoff._valid_submission(receipt, job, handoff.command_for(self.scope, job))):
                return False
            exhausted.append(job)
        self.switches.append({"from": self.peer, "reason": "quota", "jobs": exhausted, "rule": rule})
        w.save(self.switch_log, {"task": self.task_key, "switches": self.switches})
        self.select_peer(rule["target"], rule.get("model"), rule.get("effort"))
        return True

    def attribute_verdict(self, value):
        verdict = {key: value[key] for key in w.VERDICT["required"]}
        if self.switches:
            spec = w.load(self.scope / self.job / "job.json")
            verdict["peer_fallback"] = {"source": self.source, "target": self.peer, "reason": "quota",
                                        "model": spec.get("model"), "effort": spec.get("effort"), "job": self.job}
        return verdict

    def prepare(self):
        # Separate attempts keep provider evidence while retaining the same editable checkout.
        self.restarted = False
        self.job = self.model_job(self.index)
        self.adopted_other_settings = False
        # A different --models preference cannot supersede a running writer in
        # this checkout. Adopt a live or delivered attempt from the old policy first.
        attempts = [self.scope / self.stem, *sorted(self.scope.glob(self.stem + ".model[0-9]*"))]
        cached = None
        for job in attempts:
            if not (job / "job.json").is_file() or not (job / "state.json").is_file():
                continue
            status = w.load(job / "state.json").get("status")
            alive = status == "RUNNING" and handoff.running(self.scope, job.name)
            if status == "RUNNING" and not alive:
                status = w.load(job / "state.json").get("status")
            if not alive and status != "SUCCESS":
                continue
            spec = w.load(job / "job.json")
            same_task = (spec.get("peer") == self.peer and spec.get("prompt") == self.prompt
                         and Path(spec["workspace"]) == Path(self.workspace).resolve()
                         and bool(spec.get("write")) == self.write)
            if not same_task:
                if alive:
                    raise RuntimeError(f"{job.name} 仍在运行，需等待原工单后再调整其输入")
                continue
            if alive:
                cached = (job, spec)
                break
            if cached is None:
                cached = (job, spec)
        if cached:
            job, spec = cached
            self.job = job.name
            self.adopted_other_settings = not self.matches_attempt(spec, self.models[self.index])
            self.receipt = job / "submit-receipt.json"
            self.transport = self.original_transport(delivered=True)
            self.command = handoff.prepare(self.scope, self.job, self.peer, self.prompt, self.workspace, spec)
            return self.command
        # Adopt a surviving writer above even if a resumed policy removed its model.
        if self.switch_after_quota():
            return self.prepare()
        if self.switches and self.phase == "review" and self.peer in self.state["judges"]:
            rule = self.switches[-1]["rule"]
            base = w.settings(self.state, "review", self.peer)
            # A target with its own routes may end up represented by a different provider.
            # Resolve those paths independently so a shared seat cannot form a cycle.
            other_routes = any(r["source"] == self.peer for r in self.state["peer_fallbacks"])
            if not other_routes and not self.next_route() and all(
                    not rule.get(k) or rule[k] == base.get(k) for k in ("model", "effort")):
                raise SharedReviewSeat(self.peer)
        self.receipt = self.scope / self.job / "submit-receipt.json"
        old = self.receipt.with_name("state.json")
        previous = w.load(old).get("status") if old.exists() else None
        lost_worker = previous == "RUNNING" and not handoff.running(self.scope, self.job)
        # A failed attempt has no live worker. A retry may use the dispatch
        # mode requested on resume and will write its own new launch receipt.
        self.transport = (self.state.get("transport", "agy") if previous in ("ERROR", "INVALID")
                          else self.original_transport())
        options = {**self.options, "model": self.models[self.index]}
        if lost_worker or previous == "READY" and w.load(old).get("continuation"):
            command = handoff.command_for(self.scope, self.job)
            if handoff.restart_confirmed(self.scope, self.job, self.peer, self.prompt, self.workspace,
                                         options, self.transport, self.receipt):
                self.command = command
                self.restarted = True
                return command
        if previous in ("ERROR", "INVALID") or lost_worker or (previous == "READY" and self.receipt.exists()):
            self.receipt.unlink(missing_ok=True)
            command = handoff.command_for(self.scope, self.job)
            w.save(self.receipt.with_name("launch-plan.json"),
                   handoff.dispatch_intent(self.transport, self.job, command))
        self.command = handoff.prepare(self.scope, self.job, self.peer, self.prompt, self.workspace,
                                       options)
        return self.command

    def original_transport(self, delivered=False):
        command = handoff.command_for(self.scope, self.job)
        journal = self.receipt.with_name("launch-plan.json")
        request = w.load(journal) if journal.is_file() else {}
        trace = w.load(self.receipt) if self.receipt.is_file() else None
        recorded = trace.get("transport", "agy") if handoff._valid_submission(trace, self.job, command) else None
        intended = None
        if request:
            if request.get("transport") in ("local", "agy"):
                intended = request["transport"]
                expected = handoff.dispatch_intent(intended, self.job, command)
                if not all(request.get(k) == v for k, v in expected.items()):
                    raise ValueError(f"{self.job} 的派工记录与工单命令不符")
            elif isinstance(request.get("stage"), str) and command in request.get("commands", []):
                intended = "agy"
            else:
                raise ValueError(f"{self.job} 的派工记录缺少可核实的命令")
        if recorded and intended and recorded != intended:
            raise ValueError(f"{self.job} 的派工回执与启动记录不一致")
        if not recorded and intended == "local":
            if delivered and not handoff._valid_submission(request, self.job, command):
                # The detached worker may still be starting while the coordinator resumes.
                # Its journal is written before the provider starts; wait on the existing lease.
                with handoff._locked(self.receipt.parent):
                    request = w.load(journal)
            trace = request
        elif not recorded and intended == "agy" and "stage" in request:
            trace = observed_submission(self.scope, request["stage"], command)
            if delivered and trace is None:
                # An AGY recorder may outlive its coordinator and still own the original trace.
                wait_for_submit_recorder(self.scope, request["stage"])
                trace = observed_submission(self.scope, request["stage"], command)
        if not recorded and handoff._valid_submission(trace, self.job, command):
            w.save(self.receipt, trace)
            recorded = trace.get("transport", "agy")
        if delivered and not recorded:
            raise RuntimeError(f"{self.job} 已经启动，但缺少可验证的原始派工回执，请核对运行记录。")
        return recorded or intended or self.state.get("transport", "agy")

    def finish(self):
        handoff.wait_for_completion(self.scope, self.job, self.receipt)
        outcome = w.load(self.scope / self.job / "state.json")
        if outcome.get("status") == "ERROR":
            cat = outcome.get("error", "provider")
            if self.adopted_other_settings and cat in ("quota", "model_unavailable", "timeout", "provider"):
                return None
            if cat in ("quota", "model_unavailable", "timeout", "provider") and self.index + 1 < len(self.models):
                self.index += 1
                w.save(self.selection, {"signature":self.signature, "index":self.index})
                return None
            if cat == "quota" and self.switch_after_quota():
                return None
        return handoff.verify(self.scope, self.job, self.command, self.receipt)


def observed_submission(scope, stage, command):
    hashed = hashlib.sha256(command.encode()).hexdigest()
    for path in scope.glob(stage + "*.json"):
        if path.name.endswith(".answer.json"):
            continue
        trace = w.load(path)
        if isinstance(trace, dict) and any(isinstance(item, dict) and item.get("ok") is True
                and item.get("command_sha256") == hashed for item in trace.get("tools", [])):
            return {"status": "SUCCESS", "transport": "agy", "conversation_id": trace.get("conversation_id"),
                    "parent_status": trace.get("status"), "tools": trace["tools"]}


def wait_for_submit_recorder(scope, stage):
    for path in scope.glob(stage + "*.agy-lock"):
        with path.open("a") as lock, exclusive(lock):
            pass


def submit(scope, state, phase, tickets, conversation=None):
    pending = []
    for t in tickets:
        t.prepare()
        if t.restarted:
            continue
        if t.receipt.exists():
            saved = w.load(t.scope / t.job / "state.json")
            if saved["status"] == "SUCCESS" or (saved["status"] == "RUNNING" and handoff.running(t.scope, t.job)):
                continue
        pending.append(t)
    if not pending:
        return
    for t in pending:
        if t.transport == "local":
            handoff.launch_local(t.scope, t.job, t.command, t.receipt)
    pending = [t for t in pending if t.transport == "agy"]
    if not pending:
        return
    def new_request(group):
        request = {"stage": "submit-" + uuid.uuid4().hex[:16], "commands": [t.command for t in group]}
        for t in group:
            w.save(t.receipt.with_name("launch-plan.json"), request)
        return request

    def recover_or_submit(group, request):
        stage = request["stage"]
        wait_for_submit_recorder(scope, stage)
        def record_observed(tickets, previously_started):
            missing = []
            for t in tickets:
                trace = observed_submission(scope, stage, t.command)
                status = w.load(t.receipt.with_name("state.json"))["status"]
                if previously_started and not trace and status in ("RUNNING", "SUCCESS", "ERROR"):
                    raise RuntimeError(f"{t.job} 已经启动，但 AGY 原始派工中缺少可验证的回执。")
                if trace is None or (previously_started and status not in ("SUCCESS", "RUNNING", "ERROR")):
                    missing.append(t)
                else:
                    w.save(t.receipt, trace)
            return missing
        outstanding = record_observed(group, previously_started=True)
        if not outstanding:
            return []
        commands = [t.command for t in outstanding]
        if set(commands) != set(request["commands"]) or any(observed_submission(scope, stage, c) for c in commands):
            # An earlier batch can have confirmed some siblings already. Authorize
            # only its missing commands and retain the original journal of confirmed jobs.
            stage = new_request(outstanding)["stage"]
        failure = None
        try:
            agy(scope, state, phase, stage, w.instructions(commands), allowed=tuple(commands), conversation=conversation)
        except (RuntimeError, OSError) as exc:
            failure = exc
        missing = record_observed(outstanding, previously_started=False)
        if missing and failure:
            raise failure
        return missing

    for attempt in range(2):
        groups = {}
        fresh = []
        for ticket in pending:
            journal = ticket.receipt.with_name("launch-plan.json")
            req = w.load(journal) if not attempt and journal.exists() else {}
            if "stage" in req:
                groups.setdefault(req["stage"], (req, []))[1].append(ticket)
            else:
                fresh.append(ticket)
        if fresh:
            request = new_request(fresh)
            groups[request["stage"]] = (request, fresh)
        pending = [ticket for request, group in groups.values() for ticket in recover_or_submit(group, request)]
        if not pending:
            return
    raise RuntimeError("缺少确切的派工回执，可恢复并核对这些工单：" + ", ".join(t.name for t in pending))


def run_tickets(scope, state, phase, tickets, conversation=None):
    answers = {}
    pending = list(tickets)
    while pending:
        submit(scope, state, phase, pending, conversation)
        retry = []
        for ticket in pending:
            answer = ticket.finish()
            if answer is None:
                retry.append(ticket)
            else:
                answers[ticket.name] = answer
        pending = retry
    return answers


def plan(run, state):
    return _plan_round(run, state, run, "")


def revise_plan(run, state, scope, prior, feedback):
    """Keep one human-requested revision and its native planning sessions together."""
    scope.mkdir(parents=True, exist_ok=True)
    context = ("\n上一版计划：" + w.compact(prior) + "\n本轮人工修改意见：" + feedback
               + "\n请逐项回应修改意见，把采纳的要求写入新版分工或验收条件。")
    return _plan_round(run, state, scope, context)


def planning_call_version(scope, name):
    # The recorder keys a running or finished call by the exact prompt and schema.
    # Keep its format across upgrades, including the window before its answer is saved.
    marker = scope / (name + ".prompt-version.json")
    if marker.is_file():
        return w.load(marker)
    started = (any(scope.glob(name + "*.json")) or (scope / (name + ".agy-lock")).is_file())
    version = 1 if started else 3
    w.save(marker, version)
    return version


def planning_environment(run, state):
    checks = []
    for spec in state.get("checks", []):
        command = spec["command"] if isinstance(spec, dict) else spec
        option = "--shell-check" if isinstance(spec, dict) and spec.get("shell") is True else "--check"
        checks.append({"option": option, "command": command})
    return ("\n本机执行环境：" + w.compact({
        "平台": sys.platform, "协调器 Python": sys.executable, "Python 版本": sys.version.split()[0],
        "规划和顾问的工作目录": str(state["workspace"]),
        "实施和本地检查的工作目录": str(run / "repo-tasks" / "<独立检出>" / "workspace"),
        "用户按顺序指定的本地检查": checks,
        "--shell-check 的解释器": (os.environ.get("ComSpec") or "cmd.exe") if os.name == "nt" else "/bin/sh",
    }) + "。相对路径从各自的项目检出根解析。--check 直接启动命令指定的程序。")


def _plan_round(run, state, scope, revision):
    work = Path(state["workspace"])
    from model_settings import validate_models
    path = run / "availability.json"
    if not path.exists():
        w.save(path, w.availability())
    limits = w.load(path)
    validate_models(state["models"], limits)
    peers = [*w.PEERS, *state["providers"]]
    def validate(value, require_effort=False):
        w.check_plan(value, work, state["demo"], peers, True)
        if require_effort:
            for task in value["tasks"]:
                if not isinstance(task.get("effort"), str) or not task["effort"].strip():
                    raise ValueError(f"请按任务难度填写 {task['id']} 的 effort")
                if task.get("model") is not None and not isinstance(task["model"], str):
                    raise ValueError(f"{task['id']} 的 model 应是模型名称或 null")

    checkout_context = ("实现、自测和验收各自在有 .git 元数据的独立检出中运行。"
                        "文件范围按交付 Git 树与初始树的差异核对，.git 属于协调器，始终保留。"
                        "验收条件须来自用户需求。工单回复、测试和验收意见由协调器自动保存。")
    planning_rules = ("在相关工单的 instructions 中先约定跨模块调用的函数签名、数据结构和输入输出。"
                      "据此把文件互不重叠的实现工单并行安排，depends_on 填 []；"
                      "仅给确实需要前序交付的集成测试或最终汇总工单列出依赖。"
                      "每张工单显式填写该 CLI 支持的 effort 档位：核心复杂实现用 high 或 max，"
                      "常规测试和小改动用 medium，纯文档或配置同步用 low。"
                      "本机缺少运行时、硬件或服务的验证须单列为外部验证，不得列为自动本地验收门禁。")
    result_path = scope / "plan.json"
    if result_path.is_file():
        saved = w.load(result_path)
        validate(saved)
        return saved
    environment = planning_environment(run, state)
    draft_path = scope / "draft.json"
    if not draft_path.exists():
        source = scope / "draft-input.json"
        if not source.exists():
            granularity = ("\n若一名执行者就能完成，优先安排一张工单，分工由你决定。"
                           if state.get("profile") == "quick" and not state["demo"] else "")
            prompt = ("你是 AGY。先结合项目结构制定简短草案，说明分工、依赖、验收条件。此轮只规划。"
                      "允许同一文件不同区域分别交付，需写清各自改动范围。根据实际能力和额度选择执行模型。"
                      + checkout_context + planning_rules + granularity + "\n需求：" + state["request"] + "\n项目概览：" + repo.project_context(work, run)
                      + "\n模型偏好：" + w.compact(state["models"]) + "\n可用信息：" + w.compact(limits) + revision + environment)
            w.save(source, prompt)
        draft = agy(scope, state, "plan", "draft-receipt", w.load(source))
        session = w.load(scope / "draft-session.json")
        if not session:
            raise ValueError("AGY 没有返回可恢复的规划会话 ID")
        w.save(draft_path, {"draft": draft, "conversation": session})
    draft = w.load(draft_path)
    consult = ("评议 AGY 的草案，指出影响实施和验收的问题；必要时阅读现有项目。\n" +
               state["request"] + "\n" + draft["draft"] + revision)
    tickets = []
    for peer in state["consult"]:
        name = "consult-" + peer
        spec = scope / name / "job.json"
        # A started consult owns its original prompt, even if checks changed on resume.
        prompt = w.load(spec)["prompt"] if spec.is_file() else consult + environment
        tickets.append(Ticket(scope, name, state, "plan", peer, prompt, work))
    answers = run_tickets(scope, state, "plan", tickets, draft["conversation"])
    for ticket in tickets:
        if ticket.switches:
            answers[ticket.name] = {"actual_peer": ticket.peer, "reason": "quota", "answer": answers[ticket.name]}
    version = planning_call_version(scope, "plan-format")
    legacy = version == 1
    schema = w.plan_schema(constrain_ids=version >= 3)
    schema["properties"]["tasks"]["items"]["properties"]["peer"]["enum"] = peers
    if legacy:
        model_rule = "若执行方没有指定模型且清单未知，model 填 null 并省略 effort，由执行方使用默认设置。"
    else:
        schema["properties"]["tasks"]["items"]["required"].append("effort")
        model_rule = "若执行方没有指定模型且清单未知，model 填 null。" + planning_rules
    prompt = ("结合本规划会话的草案和顾问实际意见，输出最终计划，指定每方要修改的相对文件名。"
              "涉及重命名时列出源和目标。相同文件可按独立区域协作，冲突时按依赖串行。"
              "执行模型只填写实际运行阶段配置或该 CLI 可用清单中的模型 ID，思考档位沿用 CLI 拼写。"
              + model_rule + checkout_context + "\n用户需求：" + state["request"] + "\n已保存的 AGY 草案：" + draft["draft"] +
              "\n已有意见：" + w.compact(answers) + revision)
    if version >= 3:
        source = scope / "plan-format-input.json"
        if not source.is_file():
            w.save(source, {"prompt": prompt + environment, "schema": schema})
        saved = w.load(source)
        prompt, schema = saved["prompt"], saved["schema"]
    value = structured(scope, state, "plan", "plan-format", prompt, schema,
                       lambda result: validate(result, require_effort=not legacy), conversation=draft["conversation"])
    w.save(result_path, value)
    return value


def delivery_rounds(run):
    return [run / "initial", *sorted(run.glob("accept-*/repair-*"))]


def scope_signature(plan):
    history = [(t["id"], t["scope_approvals"]) for t in plan["tasks"] if t.get("scope_approvals")]
    return digest(history) if history else None


def effective_plan(run, plan, *, include_reserved=False):
    """Keep the agreed plan immutable. Only published grants count towards review."""
    rounds = delivery_rounds(run)
    tasks = []
    for task in plan["tasks"]:
        files, approvals = list(task["files"]), []
        for folder in rounds:
            path = folder / (task["id"] + ".json")
            if not path.is_file():
                continue
            delivery = w.load(path)
            grant = delivery.get("scope_approval")
            if grant and (delivery.get("applied") or include_reserved and delivery.get("tree")):
                files.extend(p for p in grant["files"] if p not in files)
                approvals.append(dict(grant, round=folder.relative_to(run).as_posix()))
        tasks.append(dict(task, files=files, scope_approvals=approvals) if approvals else task)
    return dict(plan, tasks=tasks)


def collect_delivery(run, state, scope, task, rec, ticket, answer):
    name, base, files = rec["checkout"], rec["base"], task["files"]
    try:
        return repo.collect_task(run, name, base, files), None
    except repo.ScopeExceeded as error:
        if state.get("scope_policy", "strict") != "agy" or state["demo"]:
            raise
        plan = effective_plan(run, w.load(run / "plan.json"), include_reserved=True)
        assigned = {p for t in plan["tasks"] for p in t["files"]}
        patch = repo.expansion_evidence(run, Path(state["workspace"]), name, base, error, assigned)
        with patch.open("rb") as f:
            excerpt = f.read(4096).decode("utf-8", errors="replace")
        label = "scope-approval-" + digest([task["id"], base, error.tree, error.paths])[:24]
        schema = {"type":"object", "required":["approve", "reason"], "properties":{
            "approve":{"type":"boolean"}, "reason":{"type":"string"}}}
        def validate(choice):
            if (not isinstance(choice, dict) or type(choice.get("approve")) is not bool
                    or not isinstance(choice.get("reason"), str) or not choice["reason"].strip()):
                raise ValueError("扩权决定需要明确的批准或驳回，并给出理由")
        prompt = ("你是 AGY，审核当前工单申请的额外文件范围，只作判断。根据原需求、分工和实际补丁，"
                  "仅在列出的每一项都确有必要时整体批准。检查是否夹带其他改动；不得扩大需求或更换验收条件。"
                  "\n需求 " + state["request"] + "\n工单 " + w.compact(task)
                  + "\n原验收标准 " + w.compact(plan["criteria"])
                  + "\n申请的完整路径清单 " + w.compact(error.paths) + "\n执行方说明 " + note(answer, 1500)
                  + "\n完整追加文件补丁 " + str(patch) + "\n补丁摘录\n" + excerpt)
        decision = structured(scope, state, "work", label, prompt, schema, validate, cwd=ticket.workspace)
        if not decision["approve"]:
            raise repo.ScopeExceeded(error.paths, error.tree, "AGY 驳回：" + decision["reason"]) from error
        tree = repo.collect_task(run, name, base, [*files, *error.paths])
        if tree != error.tree:
            raise RuntimeError("审批期间工单内容发生变化，请恢复运行后重新核对补丁")
        return tree, {"files":error.paths, "reason":decision["reason"], "receipt":label, "tree":tree}


def publish_delivery(run, work, rec):
    extra = rec.get("scope_approval", {}).get("files", [])
    repo.apply_task(run, work, rec["checkout"], rec["base"], rec["tree"], expanded=extra)


def _serial_batch(ready, active, unfinished, live, paths, slots):
    """Reserve overlapping paths until the owning checkout has been published."""
    reserved = {p for key in unfinished for p in paths[key]}
    occupied = {p for key in active for p in paths[key]}
    selected = []
    # Adopt surviving workers first. Existing checkouts keep their base on resume.
    for task in sorted(ready, key=lambda t: (t["id"] not in live, t["id"] not in unfinished)):
        if len(selected) == slots:
            break
        key = task["id"]
        unavailable = occupied if key in unfinished else occupied | reserved
        # Two jobs may already be running in parallel when --resume switches to
        # serialization. Attach both and count both against the concurrency limit.
        if key not in live and any(repo.paths_overlap(p, q) for p in paths[key] for q in unavailable):
            continue
        occupied.update(paths[key])
        selected.append(task)
    return selected


def repair_scope_policy(state):
    if state.get("repair_scope_policy", "agy") == "inherit":
        return state.get("scope_policy", "strict")
    return "agy"


def execute_round(run, state, scope, plan):
    """Submit every currently-ready task, then unlock dependents on each committed result."""
    if scope != run / "initial":
        state = dict(state, scope_policy=repair_scope_policy(state))
    work = Path(state["workspace"])
    tasks = {t["id"]: t for t in plan["tasks"]}
    done, active, waiting = set(), {}, {}
    failures = {}
    scope.mkdir(exist_ok=True)
    serialize = state.get("shared_files") == "serialize"
    if serialize:
        paths = {key: {repo.path_key(p) for p in t["files"]} for key, t in tasks.items()}
        unfinished = set()
        for key in tasks:
            record = scope / (key + ".json")
            if record.exists():
                if w.load(record).get("applied"):
                    done.add(key)
                else:
                    unfinished.add(key)
        live = {folder.name[5:].split(".")[0] for folder in scope.glob("task-*")
                if folder.is_dir() and handoff.running(scope, folder.name)}
    with ThreadPoolExecutor(max_workers=state["workers"]) as pool:
        while len(done) + len(failures) < len(tasks):
            ready = [t for k, t in tasks.items() if k not in done | failures.keys() | active.keys()
                     and set(t["depends_on"]) <= done]
            tickets = []
            restored = False
            slots = max(0, state["workers"] - len(active))
            batch = ready[:slots]
            if serialize:
                batch = _serial_batch(ready, active, unfinished - done - failures.keys(), live, paths, slots)
                unfinished.update(t["id"] for t in batch)
                live.difference_update(t["id"] for t in batch)
            batch_base = None
            for t in batch:
                key = t["id"]
                name = "edit-" + digest([str(scope.relative_to(run)), key])[:24]
                path = scope / (key + ".json")
                if path.exists():
                    rec = w.load(path)
                else:
                    if batch_base is None:
                        batch_base = repo.capture(run, work)
                    rec = {"base": batch_base, "scope_policy": state.get("scope_policy", "strict")}
                legacy_name = scope.name + "-" + key
                name = rec.get("checkout", legacy_name if (run / "repo-tasks" / legacy_name / "base.json").exists() else name)
                rec["checkout"] = name
                if rec.get("applied"):
                    done.add(key)
                    restored = True
                    continue
                if rec.get("tree"):
                    # Resuming can publish a saved delivery between two new checkouts.
                    batch_base = None
                    try:
                        publish_delivery(run, work, rec)
                    except (ValueError, RuntimeError, OSError) as error:
                        failures[key] = str(error)
                        continue
                    w.save(path, dict(rec, applied=True))
                    done.add(key)
                    restored = True
                    continue
                w.save(path, rec)
                cwd = repo.checkout_task(run, name, rec["base"])
                prompt = ("在当前独立 Git 工作副本中直接编辑分配的文件，检查现有代码并尽可能运行相关测试。"
                          "已有未提交修改可能来自上次中断，先检查 git diff，按现状继续。"
                          "交付以磁盘改动为准，最终回复只需说明改动和自测。\n需求 " + state["request"]
                          + "\n验收 " + w.compact(plan["criteria"]) + "\n任务 " + w.compact(t))
                if rec.get("scope_policy") == "agy" and not state["demo"]:
                    prompt += ("\n若原需求确实要追加普通文件到工单范围，允许在本副本中草拟，"
                               "在交付说明中逐个解释必要性。追加文件由 AGY 审批后才可发布。")
                suffix = ""
                if rec.get("scope_correction"):
                    suffix = ".scope"
                    prompt += "\n上次交付超出范围。检查本工作副本的实际差异，整理本工单产生的多余改动后再交付。\n" + rec["scope_correction"]
                ticket = Ticket(scope, "task-" + key + suffix, state, "work", t["peer"], prompt, cwd,
                                write=True, model=t.get("model"), effort=t.get("effort"))
                active[key] = (ticket, rec, name, path)
                tickets.append((key, ticket))
            if tickets:
                submit(scope, state, "work", [t for _, t in tickets])
                for k, ticket in tickets:
                    waiting[pool.submit(ticket.finish)] = k
            if restored and len(active) < state["workers"]:
                continue
            if not waiting:
                if not batch:
                    break
                continue
            completed, _ = wait(waiting, return_when=FIRST_COMPLETED)
            for future in completed:
                k = waiting.pop(future)
                ticket, rec, name, path = active[k]
                try:
                    answer = future.result()
                    if answer is None:
                        submit(scope, state, "work", [ticket])
                        waiting[pool.submit(ticket.finish)] = k
                        continue
                    try:
                        tree, grant = collect_delivery(run, state, scope, tasks[k], rec, ticket, answer)
                    except repo.ScopeExceeded as error:
                        if not rec.get("scope_correction"):
                            w.save(path, dict(rec, scope_correction=str(error)))
                            del active[k]
                            continue
                        raise RuntimeError(f"{error}。独立工作副本：{ticket.workspace}") from error
                    rec.update(tree=tree, job=ticket.job, actual_peer=ticket.peer)
                    if ticket.switches:
                        rec["peer_fallback"] = ticket.switches
                    if grant:
                        rec["scope_approval"] = grant
                    w.save(path, rec)
                    publish_delivery(run, work, rec)
                    w.save(path, dict(rec, applied=True))
                    done.add(k)
                except (OSError, ValueError, RuntimeError) as error:
                    failures[k] = str(error)
                del active[k]
    if failures or done != tasks.keys():
        raise RuntimeError("尚有工单未交付：" + w.compact(failures or sorted(tasks.keys() - done)))


def guarded_judge(run, dest, peer, tree, brief, invoke):
    name = "judge-" + digest([str(dest), peer])[:20]
    journal = dest / (peer + "-checkout.json")
    record = w.load(journal) if journal.exists() else {}
    violations = record.get("violations", 0)
    while True:
        try:
            folder = repo.checkout_task(run, name, tree, reset_review=record.get("reset_pending", False))
        except repo.MissingCheckout:
            # The coordinator may have died after a detached reviewer removed
            # .git but before recording the violation. Join its lease before reset.
            if peer == "agy":
                wait_for_submit_recorder(dest, "agy-verdict-receipt")
            else:
                for spec in dest.glob(peer + "-judge-*/job.json"):
                    job = spec.parent
                    launch = job / "launch-plan.json"
                    stage = w.load(launch).get("stage") if launch.is_file() else None
                    if stage:
                        wait_for_submit_recorder(dest, stage)
                    with handoff._submission_gate(job), handoff._locked(job):
                        pass
        else:
            if record.get("reset_pending"):
                record["reset_pending"] = False
                w.save(journal, record)
            if violations >= 2:
                raise RuntimeError(f"{peer} 两次修改验收副本，已还原快照。请核对评委环境并使用 --recheck 重新验收。")
            warning = "\n上次执行写入了验收副本。已还原原始快照，请严格只读复核。"
            try:
                with repo.protect_review_checkout(folder):
                    value = invoke(folder, ".readonly-retry" if violations else "",
                                   brief + warning if violations else brief)
            except Exception:
                if repo.review_checkout_intact(run, folder, tree):
                    raise
            else:
                if repo.review_checkout_intact(run, folder, tree):
                    return value
        violations += 1
        print(f"警告：{peer} 写入了验收副本，正在还原原始快照。", file=sys.stderr, flush=True)
        record = {"violations": violations, "reset_pending": True}
        w.save(journal, record)


def review_panel(dest, judges, judge):
    opinions, shared = {}, {}
    with ThreadPoolExecutor(max_workers=len(judges)) as pool:
        jobs = {peer: pool.submit(judge, peer) for peer in judges}
        for peer, future in jobs.items():
            try:
                opinions[peer] = future.result()
            except SharedReviewSeat as merge:
                shared[peer] = merge.target
    for peer, target in shared.items():
        verdict = dict(opinions[target], peer_fallback={"source": peer, "target": target,
                            "reason": "quota", "shared_with": target})
        w.save(dest / (peer + "-verdict.json"), verdict)
        opinions[peer] = verdict
    return {peer: opinions[peer] for peer in judges}


def review_providers(opinions):
    providers = {}
    for seat, verdict in opinions.items():
        actual = verdict.get("peer_fallback", {}).get("target", seat) if seat != "agy" else seat
        providers.setdefault(actual, []).append(seat)
    return providers


def review(run, state, plan, branch, tree):
    from checks import demo_check, run_checks
    work = Path(state["workspace"])
    files = {name for task in plan["tasks"] for name in task["files"]}
    initial = w.load(run / "initial-tree.json")
    evidence = repo.review_evidence(run, work, initial, tree, files)
    suite_id = digest([tree, state["checks"], state["runtime"]["check_timeout"], state["runtime"]["check_output_bytes"],
                       state.get("review_epoch", 0)])
    suite = run / ("checks-" + suite_id[:20])
    suite.mkdir(exist_ok=True)
    saved_checks = suite / "checks.json"
    if not saved_checks.exists():
        sandbox = repo.checkout_task(run, "test-" + uuid.uuid4().hex[:20], tree)
        # Explicit checks run on a pristine copy. Preserve the user's working tree.
        checks = ([demo_check(sandbox)] if state["demo"] else []) + run_checks(
            sandbox, state["checks"], timeout=state["runtime"]["check_timeout"],
            output_bytes=state["runtime"]["check_output_bytes"], log_dir=suite / "logs",
            dependency_paths=state.get("dependency_paths"))
        tested = repo.capture(run, sandbox)
        if tested != tree:
            delta = repo.review_evidence(run, sandbox, tree, tested, files)
            checks.append({"command": "测试后的工作副本变更", "exit_code": 0,
                           "output": f"检查产生了 {delta['changed_count']} 处变化，详见 {delta['manifest']}。"})
        w.save(saved_checks, checks)
    checks = w.load(saved_checks)
    assignments = []
    delivery_scopes = delivery_rounds(run)
    for task in plan["tasks"]:
        history = []
        for scope in delivery_scopes:
            record = scope / (task["id"] + ".json")
            if not record.exists():
                continue
            item = w.load(record)
            if not item.get("applied") or not item.get("job"):
                continue
            receipt = scope / item["job"] / "submit-receipt.json"
            delivery = {"job": item["job"], "tree": item["tree"], "applied": True,
                        "receipt": str(receipt) if receipt.exists() else None}
            if item.get("actual_peer", task["peer"]) != task["peer"] or item.get("peer_fallback"):
                delivery["actual_peer"] = item["actual_peer"]
            if item.get("peer_fallback"):
                delivery["peer_fallback"] = item["peer_fallback"]
            if item.get("scope_approval") or (scope != run / "initial" and scope.parent != branch):
                delivery["round"] = scope.relative_to(run).as_posix()
            history.append(delivery)
        assignment = {"id":task["id"], "peer":task["peer"], "files":task["files"], "deliveries":history}
        if task.get("scope_approvals"):
            assignment["scope_approvals"] = task["scope_approvals"]
        assignments.append(assignment)
    packet = {"request": state["request"], "criteria": plan["criteria"], "repository": evidence,
              "checks": [{"command": c["command"], "exit_code": c["exit_code"],
                          "output": c["output"], "log": c.get("log")} for c in checks],
              "tasks": assignments}
    stamp = digest(packet)
    dest = branch / ("review-" + stamp[:20])
    dest.mkdir(exist_ok=True)
    # Keep historical prompt bytes so a detached judge or its successful raw
    # receipt can be adopted even if its final verdict has not yet been saved.
    protection = dest / "readonly-brief.json"
    if not (dest / "snapshot.json").exists():
        w.save(protection, {"version": 1})
    w.save(dest / "snapshot.json", dict(packet, sha256=stamp))
    gate_failure = None
    if any(c["exit_code"] != 0 for c in checks):
        gate_failure = "check_failed"
    elif evidence["unplanned_count"]:
        gate_failure = "unplanned_files"
    outcome = {"passed": False, "tree": tree, "snapshot": stamp, "review": dest.relative_to(run).as_posix(),
               "checks": checks, "verdicts": {}, "unplanned": evidence["unplanned_count"]}
    # A pre-upgrade panel may already own live jobs, verdicts, or a repair
    # decision keyed to those verdicts. Finish that panel with its original inputs.
    resume_panel = not protection.exists() and (
        any(dest.glob("*-verdict.json")) or any(dest.glob("*-judge-*/job.json"))
        or any(dest.glob("agy-verdict-receipt*.json")))
    if gate_failure and not state.get("review_on_check_fail") and not resume_panel:
        outcome.update(skipped_judges_reason=gate_failure, unplanned_paths=evidence["unplanned_paths"])
    else:
        opinions = independent_reviews(run, state, dest, tree, stamp, packet)
        providers = review_providers(opinions)
        if len(providers) < 2:
            raise RuntimeError("验收至少需要两个不同的独立评审方")
        if any(seats != [actual] for actual, seats in providers.items()):
            outcome["review_providers"] = providers
        outcome["verdicts"] = opinions
        outcome["passed"] = gate_failure is None and all(v["verdict"] == "pass" for v in opinions.values())
    if repo.capture(run, work) != tree:
        raise RuntimeError("验收期间工作区有新改动，保存了原检查记录，恢复后按新版本验收")
    if grant_hash := scope_signature(plan):
        outcome["scope_sha256"] = grant_hash
    w.save(dest / "result.json", outcome)
    w.save(run / "result.json", outcome)
    return dest, outcome


def independent_reviews(run, state, dest, tree, stamp, packet):
    brief = ("独立验收。当前工作目录是本次验收的不可变输入树的独立检出。"
             "检出中的 .git 目录由协调器创建并保留；交付文件范围以证据中的 Git 树和补丁为准。可用文件读取工具查看完整源码；"
             "完整差异和文件清单保存在证据中标出的路径。逐项核对需求与测试，不看另一方评语。"
             "只输出 JSON：verdict 为 pass 或 fail，sha256 原样填给定验收摘要，findings 为非空依据数组。"
              "\n完整证据 " + str(dest / "snapshot.json") + "\n验收摘要 " + stamp + "\n" + note(w.compact(packet), 22000))
    briefs = {"full": brief, "quick": brief + "\n请用一句面向用户的中文写首条 findings，概括你实际验证的交付或发现的阻塞。"}
    if (dest / "readonly-brief.json").is_file():
        readonly = ("\n当前目录为只读验收快照，严禁创建、修改或删除任何文件。"
                    "--check 已在独立沙盒运行完毕，请勿在当前目录重跑会产生写入的命令。")
        briefs = {profile: prompt + readonly for profile, prompt in briefs.items()}

    def seat_profile(peer, folder, suffix, warning, command, terminal_note):
        checkpoint = dest / (peer + "-review-profile.json")
        if checkpoint.is_file():
            return w.load(checkpoint)
        profile = "quick" if state.get("profile") == "quick" else "full"
        # Before the checkpoint existed a seat recorded either its actual peer
        # prompt or the AGY recorder's input digest. Recover that seat's choice.
        attempts = [(suffix, warning), ("", "")] if suffix else [("", "")]
        for ending, hint in attempts:
            if peer == "agy":
                name = "agy-verdict-receipt" + ending
                selected = dest / (name + ".agy-selection.json")
                receipt = dest / (name + ".json")
                if selected.is_file():
                    original = w.load(selected).get("input")
                elif receipt.is_file():
                    original = w.load(receipt).get("request_sha256")
                else:
                    continue
                inputs = {p: agy_input_digest(folder, text + hint + terminal_note, [command], None,
                                             w.VERDICT, state.get("dependency_paths")) for p, text in briefs.items()}
            else:
                spec = dest / (peer + "-judge-0" + ending) / "job.json"
                if not spec.is_file():
                    continue
                original = w.load(spec).get("prompt")
                inputs = {p: text + hint for p, text in briefs.items()}
            match = next((p for p, value in inputs.items() if value == original), None)
            if match:
                profile = match
                break
        w.save(checkpoint, profile)
        return profile

    def validate(value):
        if (not isinstance(value, dict) or value.get("sha256") != stamp or value.get("verdict") not in ("pass","fail")
                or not value.get("findings") or not isinstance(value["findings"], list)
                or not all(isinstance(v, str) and v.strip() for v in value["findings"])):
            raise ValueError("验收需要有效判定、正确的快照摘要及依据")

    def judge(peer):
        path = dest / (peer + "-verdict.json")
        if path.exists():
            val = w.load(path)
            validate(val)
            # Older reviewers could return additional JSON keys. Only the
            # coordinator's switch journal identifies a substitute for a seat.
            if "peer_fallback" in val and not any(dest.glob(peer + "-judge-*.peer-fallback.json")):
                val = {key: val[key] for key in w.VERDICT["required"]}
            return val

        def invoke(folder, suffix, warning):
            inspect, terminal_note = None, ""
            if peer == "agy":
                python_flags = ["-B", "-E"] if "PYTHONPATH" in state.get("dependency_paths", {}) else ["-B"]
                argv = [sys.executable, *python_flags, "-X", "utf8", str(w.ASSETS / "inspect_tree.py"),
                        str(dest / "snapshot.json"), str(folder)]
                inspect = w.terminal_command(argv)
                terminal_note = "\n如需终端复核，原样执行已授权的只读命令：" + inspect
            profile = seat_profile(peer, folder, suffix, warning, inspect, terminal_note)
            instructions = briefs[profile] + warning + terminal_note
            if peer == "agy":
                val = structured(dest, state, "review", "agy-verdict-receipt" + suffix,
                                 instructions, w.VERDICT, validate, cwd=folder, allowed=[inspect])
                return {key: val[key] for key in w.VERDICT["required"]}
            for attempt in range(3):
                name = peer + "-judge-" + str(attempt) + suffix
                ticket = Ticket(dest, name, state, "review", peer, instructions, folder)
                raw = run_tickets(dest, state, "review", [ticket])[name]
                try:
                    val = w.response_json(raw)
                    validate(val)
                    return ticket.attribute_verdict(val)
                except (TypeError, ValueError) as error:
                    if attempt == 2:
                        raise ValueError(f"{peer} 三次验收格式均无效：{error}") from error
        val = guarded_judge(run, dest, peer, tree, "", invoke)
        w.save(path, val)
        return val
    return review_panel(dest, state["judges"], judge)


def repair_schema(version=3):
    fields = {"id": w.TASK_ID if version >= 3 else {"type": "string"}, "instructions": {"type": "string"}}
    if version >= 2:
        fields.update(peer={"type": "string"}, model={"type": ["string", "null"]}, effort={"type": "string"})
    return {"type": "object", "required": ["tasks", "blocked"], "properties": {
        "blocked": {"type": "string"}, "tasks": {"type": "array", "items": {
            "type": "object", "required": ["id", "instructions"], "properties": fields}}}}


REPAIR = repair_schema()


def repair_dependencies(task, by_id, selected, order):
    """Retain each dependency path up to its nearest task in this repair round."""
    pending = list(task["depends_on"])
    visited, required = set(), set()
    while pending:
        key = pending.pop()
        if key in visited:
            continue
        visited.add(key)
        if key in selected:
            required.add(key)
        else:
            pending.extend(by_id[key]["depends_on"])
    return sorted(required, key=order.__getitem__)


def repair_plan(dest, state, plan, outcome):
    by_id = {t["id"]: t for t in plan["tasks"]}
    peers = [*w.PEERS, *state.get("providers", {})]
    def validate(choice):
        if not isinstance(choice.get("blocked"), str) or not isinstance(choice["tasks"], list):
            raise ValueError("返工建议格式无效")
        if not choice["tasks"] and not choice["blocked"].strip():
            raise ValueError("需指定返工任务或具体阻塞原因")
        ids = [t["id"] for t in choice["tasks"]]
        if len(set(ids)) != len(ids) or any(k not in by_id for k in ids):
            raise ValueError("返工需引用已有任务 ID")
        if not all(isinstance(t["instructions"], str) and t["instructions"].strip() for t in choice["tasks"]):
            raise ValueError("返工任务缺少修复要求")
        if legacy:
            return
        for task in choice["tasks"]:
            for key in ("peer", "model", "effort"):
                if task.get(key) is not None and not isinstance(task[key], str):
                    raise ValueError(f"返工项 {task['id']} 的 {key} 需要文字")
            peer = (task.get("peer") or "").strip()
            if peer and peer not in peers:
                raise ValueError(f"返工执行方 {peer!r} 未注册")
    version = planning_call_version(dest, "repair-decision")
    legacy = version == 1
    policy = state.get("scope_policy") if legacy else repair_scope_policy(state)
    scope_rule = ("如确需追加普通文件，可以让原负责人在副本中拟稿，逐项说明必要性并接受扩权审查。"
                  if policy == "agy" and not state["demo"] else "只能修改已分工的文件。")
    if not legacy:
        scope_rule += ("返工项默认继承原工单，可用 effort 降低小修档位，按需填写 model 或切换 peer。"
                       "换执行方时，未填的模型和档位按新执行方设置。可选执行方：" + w.compact(peers) + "。")
    prompt = ("你是 AGY。根据失败的测试和独立审查，把修复交给对应原负责人。" + scope_rule +
              "保留原验收标准、测试命令和其他用户改动。如需要用户决定，填 blocked；其余情况填空字符串。"
              "\n需求 " + state["request"] + "\n原分工 " + w.compact(plan["tasks"]) +
              "\n验收意见 " + w.compact(outcome["verdicts"]) +
              "\n测试摘要 " + w.compact([{**c, "output": note(c["output"], 1800)} for c in outcome["checks"]]))
    schema = REPAIR if version >= 3 else repair_schema(version)
    fix = structured(dest, state, "work", "repair-decision", prompt, schema, validate)
    if fix["blocked"].strip():
        raise ValueError("AGY 需要补充信息：" + fix["blocked"])
    changes = {t["id"]: t for t in fix["tasks"]}
    order = {key: index for index, key in enumerate(by_id)}
    tasks = []
    for key, original in by_id.items():
        if key not in changes:
            continue
        change = changes[key]
        task = dict(original)
        if not legacy:
            peer = (change.get("peer") or "").strip() or task["peer"]
            if peer != task["peer"]:
                task["peer"] = peer
                task.pop("model", None)
                task.pop("effort", None)
            for key in ("model", "effort"):
                if value := (change.get(key) or "").strip():
                    task[key] = value
        task["instructions"] += "\n返工要求：" + change["instructions"]
        task["depends_on"] = repair_dependencies(task, by_id, changes, order)
        tasks.append(task)
    return {"criteria": plan["criteria"], "tasks": tasks}


def quick_summary(outcome):
    opinions = outcome["verdicts"]
    names = {"agy": "AGY", "codex": "Codex", "qoder": "QoderCN"}
    providers = review_providers(opinions)
    results = "、".join(names.get(peer, peer) + (" 通过" if all(opinions[s]["verdict"] == "pass" for s in seats)
                                              else " 未通过") for peer, seats in providers.items())
    lines = [("验收通过。" if outcome["passed"] else "验收未通过。") + results + "。",
             opinions["agy"]["findings"][0]]
    for peer, seats in providers.items():
        if peer != "agy":
            for finding in dict.fromkeys(opinions[s]["findings"][0] for s in seats if opinions[s]["verdict"] == "fail"):
                lines.append(f"{names.get(peer, peer)} 的意见：{finding}")
    for check in outcome["checks"]:
        if check["exit_code"] != 0:
            lines.append(f"检查失败（退出码 {check['exit_code']}）：{check['command']}")
    if outcome["unplanned"]:
        lines.append(f"工作区有 {outcome['unplanned']} 项计划外改动。")
    return "\n".join(lines)


def run_native(run, state, until):
    work = Path(state["workspace"])
    initial = run / "initial-tree.json"
    if not initial.exists():
        w.save(initial, repo.capture(run, work))
    saved = run / "plan.json"
    if state.get("plan_review"):
        from plan_review import review_before_work
        original, state, waiting = review_before_work(run, state)
        if waiting:
            return waiting
    else:
        original = w.load(saved) if saved.exists() else plan(run, state)
    w.check_plan(original, work, state["demo"], [*w.PEERS, *state["providers"]], True)
    if until == "plan":
        print("计划已保存 " + str(saved), flush=True)
        return
    execute_round(run, state, run / "initial", original)
    policy = [state["checks"], state["judges"], state["models"].get("review"), state["runtime"]["check_timeout"],
              state["runtime"]["check_output_bytes"], state.get("review_epoch", 0)]
    branch = run / ("accept-" + digest(policy)[:16])
    final = run / "result.json"
    quick = state.get("profile") == "quick"
    summary_name = "summary-quick.txt" if quick else "summary.txt"
    if final.exists():
        previous = w.load(final)
        review_dir = run / previous.get("review", "")
        summary = review_dir / summary_name
        if (previous.get("passed") is True and review_dir.parent == branch and summary.is_file()
                and set(previous.get("verdicts", {})) == set(state["judges"])
                and previous.get("scope_sha256") == scope_signature(effective_plan(run, original))
                and previous.get("tree") == repo.capture(run, work)):
            print(summary.read_text(encoding="utf-8").strip(), flush=True)
            return {"status": "passed"} if until == "work" else None
    if until == "work":
        print(f"首轮工单已合入 {work}。外部验证后用 --resume \"{run}\" --until review 继续验收。", flush=True)
        return {"status": "worked"}
    branch.mkdir(exist_ok=True)
    for round_no in range(state["repair_rounds"] + 1):
        next_scope = branch / ("repair-" + str(round_no + 1))
        if round_no and (branch / ("repair-" + str(round_no)) / "plan.json").is_file():
            repair_scope = branch / ("repair-" + str(round_no))
            execute_round(run, state, repair_scope, w.load(repair_scope / "plan.json"))
        if round_no < state["repair_rounds"] and (next_scope / "plan.json").exists():
            continue
        accepted = effective_plan(run, original)
        dest, outcome = review(run, state, accepted, branch, repo.capture(run, work))
        if outcome["passed"] or round_no == state["repair_rounds"] or outcome["unplanned"]:
            if outcome.get("skipped_judges_reason"):
                lines = ["本地验收未通过，已跳过独立评审。"]
                for check in outcome["checks"]:
                    if check["exit_code"] != 0:
                        lines.append(f"检查失败（退出码 {check['exit_code']}）：{check['command']}\n{note(check['output'], 800)}")
                if outcome["unplanned"]:
                    lines.append(f"请核对 {outcome['unplanned']} 项计划外改动：" + "、".join(outcome["unplanned_paths"]))
                report = dest / "summary-gate.txt"
                report.write_text("\n".join(lines) + "\n", encoding="utf-8")
                print("\n".join(lines), flush=True)
                raise RuntimeError("本地验收未通过，详见 " + str(dest / "result.json"))
            report = dest / summary_name
            if not report.exists():
                content = quick_summary(outcome) if quick else agy(dest, state, "review", "summary-receipt",
                              "用三句日常中文说明交付、验证和确实存在的阻塞。通过就结束。省略摘要串、协议字段及用户未要求的后续工作。\n" +
                              w.compact({"passed":outcome["passed"], "review":outcome["verdicts"],
                                         "unplanned":outcome["unplanned"], "checks":[[c["command"],c["exit_code"]] for c in outcome["checks"]]}))
                for actual, seats in outcome.get("review_providers", {}).items():
                    if len(seats) > 1:
                        content += f"\n因额度限制，{'、'.join(seats)} 的评审席位合并，由 {actual} 验收。"
                    elif actual != seats[0]:
                        content += f"\n因额度限制，{seats[0]} 的评审席位由 {actual} 接管。"
                report.write_text(content + "\n", encoding="utf-8")
            print(report.read_text(encoding="utf-8").strip(), flush=True)
            if not outcome["passed"]:
                raise RuntimeError("验收未通过，已保存实际报告 " + str(dest / "result.json"))
            return
        next_scope.mkdir(exist_ok=True)
        w.save(next_scope / "plan.json", repair_plan(dest, state, accepted, outcome))
