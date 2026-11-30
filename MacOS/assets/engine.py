"""Checkpointed execution for new runs. Historical text-only runs retain their entry point."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

import workflow as w
import handoff
import repository as repo
from peers import failure_category
from runtime_lock import exclusive


def digest(value):
    return hashlib.sha256(w.compact(value).encode()).hexdigest()


def note(text, limit=3000):
    return text if len(text) <= limit else text[:limit // 2] + "\n…\n" + text[-limit // 2:]


def candidates(state, phase, peer, chosen=None):
    pref = state["models"].get(phase, {}).get(peer, {})
    first = w.settings(state, phase, peer, {"model": chosen}).get("model")
    backups = pref.get("fallback_models", [])
    if not pref.get("model") and first:
        backups = [*backups, None]
    return list(dict.fromkeys([first, *backups]))


def agy_input_hash(folder, prompt, commands, conversation, schema, dependency_paths=None):
    inputs = [str(folder), prompt, commands, conversation, schema]
    if dependency_paths:
        inputs.append(dependency_paths)
    return digest(inputs)


def agy(scope, state, phase, name, prompt, *, cwd=None, allowed=(), conversation=None, schema=None):
    from runtime_lock import claim, release
    folder = Path(cwd or state["workspace"]).resolve()
    commands = tuple(allowed)
    options = {}
    if cwd and phase in ("work", "review") and state.get("dependency_paths"):
        options["dependency_paths"] = state["dependency_paths"]
    if cwd and phase == "review":
        options["readonly"] = True
    sig = agy_input_hash(folder, prompt, commands, conversation, schema, options.get("dependency_paths"))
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


class Ticket:
    def __init__(self, scope, name, state, phase, peer, prompt, workspace, *, write=False,
                 model=None, effort=None):
        if write and peer in w.disabled_workers(state):
            raise ValueError(f"{peer} 的工作阶段已设为不使用，无法派发工单 {name}")
        self.scope, self.name, self.state, self.phase, self.peer = scope, name, state, phase, peer
        self.prompt, self.workspace, self.write = prompt, workspace, write
        self.models = candidates(state, phase, peer, model)
        self.options = w.settings(state, phase, peer, {"model": model, "effort": effort})
        self.options.update(timeout=state["runtime"]["peer_timeout"], write=write, retries=1)
        if phase in ("work", "review") and state.get("dependency_paths"):
            self.options["dependency_paths"] = state["dependency_paths"]
        if peer in state["providers"]:
            self.options["adapter"] = state["providers"][peer]
        self.selection = scope / (name + ".selection.json")
        self.signature = digest([self.models, prompt, str(workspace), peer, write])
        selected = w.load(self.selection) if self.selection.exists() else {}
        self.index = 0
        index = selected.get("index", 0)
        if selected.get("signature") == self.signature and type(index) is int and 0 < index < len(self.models):
            effort = self.options.get("effort")
            previous_effort = selected.get("effort", effort)
            if "effort" not in selected:
                # Older journals advanced directly after this attempt's recorded error.
                spec = scope / self.attempt_name(index - 1) / "job.json"
                if spec.is_file():
                    previous_effort = w.load(spec).get("effort")
                    w.save(self.selection, dict(selected, effort=previous_effort))
            if previous_effort == effort:
                self.index = index
        self.command = None
        self.receipt = None

    def attempt_name(self, index):
        return f"{self.name}.model{index}" if index else self.name

    def prepare(self):
        # Separate attempts keep provider evidence while retaining the same editable checkout.
        self.already_submitted = False
        self.job = self.attempt_name(self.index)
        self.adopted_options = False
        # A different --models preference cannot supersede a running writer in
        # this checkout. Adopt a live or delivered attempt from the old policy first.
        attempts = [self.scope / self.name, *sorted(self.scope.glob(self.name + ".model[0-9]*"))]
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
            self.adopted_options = (spec.get("model") != self.models[self.index] or
                                    spec.get("effort") != self.options.get("effort"))
            self.receipt = job / "submit-receipt.json"
            self.transport = self.original_transport(delivered=True)
            # The worker can finish while we recover its receipt. Preparing it again
            # would turn a just-recorded quota error into READY under the old effort.
            self.command = handoff.command_for(self.scope, self.job)
            self.already_submitted = True
            return self.command
        self.receipt = self.scope / self.job / "submit-receipt.json"
        old = self.receipt.with_name("state.json")
        previous = w.load(old).get("status") if old.exists() else None
        lost_worker = previous == "RUNNING" and not handoff.running(self.scope, self.job)
        self.transport = self.original_transport()
        options = {**self.options, "model": self.models[self.index]}
        if lost_worker or previous == "READY" and w.load(old).get("continuation"):
            command = handoff.command_for(self.scope, self.job)
            if handoff.restart_confirmed(self.scope, self.job, self.peer, self.prompt, self.workspace,
                                         options, self.transport, self.receipt):
                self.command = command
                self.already_submitted = True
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
            if self.adopted_options and cat in ("quota", "model_unavailable", "timeout", "provider"):
                return None
            if cat in ("quota", "model_unavailable", "timeout", "provider") and self.index + 1 < len(self.models):
                self.index += 1
                w.save(self.selection, {"signature":self.signature, "index":self.index,
                                        "effort":self.options.get("effort")})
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
        if t.already_submitted:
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


def _plan_round(run, state, scope, revision):
    work = Path(state["workspace"])
    from model_settings import resolve_models
    peers = w.work_peers(state, planning=True)
    path = run / "availability.json"
    if not path.exists():
        w.save(path, w.availability())
    limits = w.load(path)
    models = resolve_models(state["models"], limits, disabled_work_peers=w.disabled_workers(state),
                            allow_display_names=state.get("work_order_version") != 1)
    if models != state["models"]:
        state["models"] = models
        # A detached restart may skip planning. Persist only the resolved settings,
        # since a revision can add temporary feedback to its in-memory request.
        request = run / "request.json"
        if request.is_file():
            w.save(request, dict(w.load(request), models=models))
    def validate(value):
        w.check_plan(value, work, state["demo"], peers, True)

    result_path = scope / "plan.json"
    if result_path.is_file():
        saved = w.load(result_path)
        validate(saved)
        return saved
    check_context, schema = w.planning_inputs(scope, state, peers)
    draft_path = scope / "draft.json"
    guidance = ""
    if state.get("work_order_version") != 1:
        guidance = ("跨模块工单先在 instructions 约定接口签名和数据结构。能按约定独立交付的工单用空 depends_on 并行；"
                    "只有依赖另一工单的实际产物或有写入冲突时才排序。按执行模型支持的档位填写 effort："
                    "复杂实现选 high 或更高，常规测试与小改动选 medium，文档和配置同步选 low。"
                    "自动门禁只列本机可执行的检查，需远端环境的验收单独注明并保留用户要求。")
        if w.disabled_workers(state):
            guidance += "本次可派工的执行方为 " + "、".join(peers) + "。"
    if not draft_path.exists():
        source = scope / "draft-input.json"
        if not source.exists():
            granularity = ("\n若一名执行者就能完成，优先安排一张工单，分工由你决定。"
                           if state.get("profile") == "quick" and not state["demo"] else "")
            prompt = ("你是 AGY。先结合项目结构制定简短草案，说明分工、依赖、验收条件。此轮只规划。"
                      "允许同一文件不同区域分别交付，需写清各自改动范围。根据实际能力和额度选择执行模型。"
                      + guidance + granularity + "\n需求：" + state["request"] + "\n项目概览：" + repo.project_context(work, run)
                      + "\n模型偏好：" + w.compact(state["models"]) + "\n可用信息：" + w.compact(limits) + revision + check_context)
            w.save(source, prompt)
        draft = agy(scope, state, "plan", "draft-receipt", w.load(source))
        session = w.load(scope / "draft-session.json")
        if not session:
            raise ValueError("AGY 没有返回可恢复的规划会话 ID")
        w.save(draft_path, {"draft": draft, "conversation": session})
    draft = w.load(draft_path)
    consult = ("评议 AGY 的草案，指出影响实施和验收的问题；必要时阅读现有项目。\n" +
               state["request"] + "\n" + draft["draft"] + revision + check_context)
    tickets = [Ticket(scope, "consult-" + p, state, "plan", p, consult, work) for p in state["consult"]]
    answers = run_tickets(scope, state, "plan", tickets, draft["conversation"])
    prompt = ("结合本规划会话的草案和顾问实际意见，输出最终计划，指定每方要修改的相对文件名。"
              "涉及重命名时列出源和目标。相同文件可按独立区域协作，冲突时按依赖串行。"
              + guidance + "\n用户需求：" + state["request"] + "\n已保存的 AGY 草案：" + draft["draft"] +
              "\n已有意见：" + w.compact(answers) + revision + check_context)
    value = structured(scope, state, "plan", "plan-format", prompt, schema, validate, conversation=draft["conversation"])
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
            path = w.delivery_record(folder, task["id"])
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


def execute_round(run, state, scope, plan, *, original_plan=None):
    """Submit every currently-ready task, then unlock dependents on each committed result."""
    work = Path(state["workspace"])
    tasks = {t["id"]: t for t in plan["tasks"]}
    prerequisites = {key: set(t["depends_on"]) for key, t in tasks.items()}
    if original_plan is not None:
        # An old repair plan may omit edges through unselected tasks. Preserve its signed
        # instructions and existing checkouts, but establish the right base for unstarted jobs.
        by_id = {t["id"]: t for t in original_plan["tasks"]}
        for key in tasks:
            if not w.delivery_record(scope, key).exists():
                prerequisites[key].update(repair_dependencies(by_id[key], by_id, tasks))
    done, active, waiting = set(), {}, {}
    failures = {}
    scope.mkdir(exist_ok=True)
    serialize = state.get("shared_files") == "serialize"
    if serialize:
        paths = {key: {repo.path_key(p) for p in t["files"]} for key, t in tasks.items()}
        unfinished = set()
        for key in tasks:
            record = w.delivery_record(scope, key)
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
                     and prerequisites[k] <= done]
            tickets = []
            restored = False
            slots = max(0, state["workers"] - len(active))
            batch = ready[:slots]
            if serialize:
                batch = _serial_batch(ready, active, unfinished - done - failures.keys(), live, paths, slots)
                unfinished.update(t["id"] for t in batch)
                live.difference_update(t["id"] for t in batch)
            # Peers write their private checkouts. New tickets in this batch can share
            # a base until the coordinator publishes a recovered delivery to the workspace.
            batch_base = None
            for t in batch:
                key = t["id"]
                name = "edit-" + digest([str(scope.relative_to(run)), key])[:24]
                path = w.delivery_record(scope, key)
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
                    rec.update(tree=tree, job=ticket.job, peer=ticket.peer)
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


def review(run, state, plan, branch, tree, *, can_repair=False):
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
            record = w.delivery_record(scope, task["id"])
            if not record.exists():
                continue
            item = w.load(record)
            if not item.get("applied") or not item.get("job"):
                continue
            receipt = scope / item["job"] / "submit-receipt.json"
            delivery = {"job": item["job"], "tree": item["tree"], "applied": True,
                        "receipt": str(receipt) if receipt.exists() else None}
            if item.get("peer", task["peer"]) != task["peer"]:
                delivery["peer"] = item["peer"]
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
    guidance = "当前检出目录为只读验收快照，禁止创建、修改或删除文件。已配置的检查已在独立副本运行，请查阅日志，勿在此重跑会写入文件的命令。"
    guidance_path = dest / "judge-guidance.json"
    if not (dest / "snapshot.json").exists():
        # Save the exact instruction before the snapshot so resumed workers keep their signed input.
        w.save(guidance_path, guidance)
    w.save(dest / "snapshot.json", dict(packet, sha256=stamp))
    brief = ("独立验收。当前工作目录是本次验收的不可变输入树的独立检出。可用文件读取工具查看完整源码；"
             "完整差异和文件清单保存在证据中标出的路径。逐项核对需求与测试，不看另一方评语。"
             "只输出 JSON：verdict 为 pass 或 fail，sha256 原样填给定验收摘要，findings 为非空依据数组。"
              "\n完整证据 " + str(dest / "snapshot.json") + "\n验收摘要 " + stamp + "\n" + note(w.compact(packet), 22000))
    quick_brief = brief + "\n请用一句面向用户的中文写首条 findings，概括你实际验证的交付或发现的阻塞。"
    current_brief, other_brief = (quick_brief, brief) if state.get("profile") == "quick" else (brief, quick_brief)
    def validate(value):
        if (not isinstance(value, dict) or value.get("sha256") != stamp or value.get("verdict") not in ("pass","fail")
                or not value.get("findings") or not isinstance(value["findings"], list)
                or not all(isinstance(v, str) and v.strip() for v in value["findings"])):
            raise ValueError("验收需要有效判定、正确的快照摘要及依据")

    def request_verdict(peer, folder, suffix, extra):
        instruction, alternate = current_brief + extra, other_brief + extra
        if peer == "agy":
            python_flags = ["-B", "-E"] if "PYTHONPATH" in state.get("dependency_paths", {}) else ["-B"]
            argv = [sys.executable, *python_flags, str(w.ASSETS / "inspect_tree.py"), str(dest / "snapshot.json"), str(folder)]
            inspect = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
            terminal = "\n如需终端复核，原样执行已授权的只读命令：" + inspect
            name = "agy-verdict-receipt" + suffix
            journal = dest / (name + ".agy-selection.json")
            if journal.is_file():
                signatures = [w.load(journal).get("input")]
            else:
                # Early AGY runs kept only the request hashes in their provider receipts.
                receipts = [dest / (name + ".json"), *dest.glob(name + "-m[0-9]*.json")]
                signatures = [w.load(p).get("request_sha256") for p in receipts if p.is_file()]
            if signatures and agy_input_hash(folder.resolve(), alternate + terminal, [inspect], None, w.VERDICT,
                                             state.get("dependency_paths")) in signatures:
                instruction = alternate
            return structured(dest, state, "review", name, instruction + terminal, w.VERDICT, validate,
                              cwd=folder, allowed=[inspect])
        for attempt in range(3):
            name = peer + "-judge-" + str(attempt) + suffix
            # A profile switch changes reporting style. A submitted seat keeps
            # the exact signed request; only accept the other known profile variant.
            spec = dest / name / "job.json"
            prompt = alternate if spec.is_file() and w.load(spec).get("prompt") == alternate else instruction
            ticket = Ticket(dest, name, state, "review", peer, prompt, folder)
            raw = run_tickets(dest, state, "review", [ticket])[name]
            try:
                val = w.response_json(raw)
                validate(val)
                return val
            except (TypeError, ValueError) as error:
                if attempt == 2:
                    raise ValueError(f"{peer} 三次验收格式均无效：{error}") from error

    def judge(peer):
        path = dest / (peer + "-verdict.json")
        if path.exists():
            val = w.load(path)
            validate(val)
            return val
        warnings = dest / (peer + "-checkout-warnings.json")
        changes = w.load(warnings) if warnings.exists() else []
        checkout = "judge-" + digest([str(dest), peer])[:20]
        while len(changes) < 2:
            suffix = "-retry" if changes else ""
            # Historical snapshots have no guidance file. Keep their original prompt and receipt.
            extra = ""
            if guidance_path.exists():
                extra += "\n" + w.load(guidance_path)
            if changes:
                extra += "\n上次验收副本发生了改动。请在本次全新只读副本上复核，仅使用读取操作。"
            try:
                folder = repo.checkout_task(run, checkout + suffix, tree)
            except repo.MissingCheckout as error:
                # A detached judge can still own this damaged checkout on coordinator restart.
                if peer == "agy":
                    wait_for_submit_recorder(dest, "agy-verdict-receipt" + suffix)
                else:
                    for lock in dest.glob(peer + "-judge-*/.lock"):
                        with lock.open("a") as handle, exclusive(handle):
                            pass
                problem = {"error": str(error)}
            else:
                failure = None
                try:
                    val = request_verdict(peer, folder, suffix, extra)
                except (OSError, ValueError, RuntimeError) as error:
                    failure = error
                problem = repo.review_checkout_change(run, folder, tree, work)
                if problem is None:
                    if failure is not None:
                        raise failure
                    w.save(path, val)
                    return val
            changes.append({"checkout": f"repo-tasks/{checkout}{suffix}/workspace", "expected": tree, **problem})
            w.save(warnings, changes)
            if not suffix:
                print(f"{peer} 修改了验收副本，保留现场并在原始快照的新副本上重试。", file=sys.stderr, flush=True)
        raise RuntimeError(f"{peer} 连续两次修改验收副本，已拒绝其评审。详见 {warnings}")
    checks_failed = any(c["exit_code"] != 0 for c in checks)
    skip_reason = None
    if can_repair and not state.get("review_on_check_fail") and (checks_failed or evidence["unplanned_count"]):
        # A coordinator may have stopped after launching judges under the old policy.
        # Finish that review against its original snapshot and receipts.
        started = (any(dest.glob("*-judge-*")) or any(dest.glob("*-verdict.json"))
                   or any(dest.glob("agy-verdict-receipt*")))
        if not started:
            skip_reason = "check_failed" if checks_failed else "unplanned_changes"
    opinions = {}
    if not skip_reason:
        judges = state["judges"]
        with ThreadPoolExecutor(max_workers=len(judges)) as pool:
            opinions = dict(zip(judges, pool.map(judge, judges)))
    if repo.capture(run, work) != tree:
        raise RuntimeError("验收期间工作区有新改动，保存了原审查记录，恢复后按新版本验收")
    passed = (not evidence["unplanned_count"] and not checks_failed
              and all(v["verdict"] == "pass" for v in opinions.values()))
    outcome = {"passed": passed, "tree": tree, "snapshot": stamp, "review": dest.relative_to(run).as_posix(),
               "checks": checks, "verdicts": opinions, "unplanned": evidence["unplanned_count"]}
    if skip_reason:
        outcome["skipped_judges_reason"] = skip_reason
        if evidence["unplanned_count"]:
            outcome["unplanned_paths"] = evidence["unplanned_paths"]
            outcome["manifest"] = evidence["manifest"]
    if grant_hash := scope_signature(plan):
        outcome["scope_sha256"] = grant_hash
    w.save(dest / "result.json", outcome)
    w.save(run / "result.json", outcome)
    return dest, outcome


LEGACY_REPAIR = {"type":"object","required":["tasks","blocked"],"properties":{
    "blocked":{"type":"string"},"tasks":{"type":"array","items":{"type":"object","required":["id","instructions"],
    "properties":{"id":{"type":"string"},"instructions":{"type":"string"}}}}}}
REPAIR = json.loads(json.dumps(LEGACY_REPAIR))
REPAIR["properties"]["tasks"]["items"]["properties"].update({
    "peer": {"type": "string", "enum": list(w.PEERS)},
    "model": {"type": ["string", "null"]}, "effort": {"type": ["string", "null"]}})


def repair_scope_policy(state):
    if state.get("repair_scope_policy") == "agy":
        return "agy"
    return state.get("scope_policy", "strict")


def repair_dependencies(task, by_id, selected):
    """Contract omitted tasks, stopping each dependency path at its nearest selected predecessor."""
    pending = list(reversed(task["depends_on"]))
    found, seen = [], set()
    while pending:
        key = pending.pop()
        if key in seen:
            continue
        seen.add(key)
        if key in selected:
            found.append(key)
        else:
            pending.extend(reversed(by_id[key]["depends_on"]))
    return found


def repair_plan(dest, state, plan, outcome):
    by_id = {t["id"]: t for t in plan["tasks"]}
    peers = w.work_peers(state)
    if not peers:
        raise ValueError("返工需要可用的工单执行方，请用 --resume 与 --models 启用至少一方。")
    allow_overrides = state.get("work_order_version") != 1
    schema = LEGACY_REPAIR
    guidance = ""
    if allow_overrides:
        schema = json.loads(json.dumps(REPAIR))
        schema["properties"]["tasks"]["items"]["properties"]["peer"]["enum"] = peers
        guidance = ("通常沿用原工单的执行方、模型和思考档位。小修可选择较低 effort；必要时可显式指定 model 或 peer。"
                    "更换执行方时，未填的模型和档位采用新执行方的工作阶段配置。")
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
        if allow_overrides:
            for task in choice["tasks"]:
                peer = task.get("peer", by_id[task["id"]]["peer"])
                if peer not in peers or (state["demo"] and peer != by_id[task["id"]]["peer"]):
                    raise ValueError("返工执行方须符合本次任务的分工要求")
                if any(task.get(k) is not None and not isinstance(task[k], str) for k in ("model", "effort")):
                    raise ValueError("返工模型和思考档位须为文字")
    scope_rule = ("如确需追加普通文件，可以让原负责人在副本中拟稿，逐项说明必要性并接受扩权审查。"
                  if repair_scope_policy(state) == "agy" and not state["demo"] else "只能修改已分工的文件。")
    prompt = ("你是 AGY。根据失败的测试和独立审查，把修复交给对应原负责人。" + scope_rule + guidance +
              "保留原验收标准、测试命令和其他用户改动。如需要用户决定，填 blocked；其余情况填空字符串。"
              "\n需求 " + state["request"] + "\n原分工 " + w.compact(plan["tasks"]) +
              "\n验收意见 " + w.compact(outcome["verdicts"]) +
              "\n测试摘要 " + w.compact([{**c, "output": note(c["output"], 1800)} for c in outcome["checks"]]))
    if outcome.get("skipped_judges_reason") == "check_failed":
        prompt += "\n本轮因本地检查失败已跳过独立评审，请依据上述失败日志分派修复。"
    fix = structured(dest, state, "work", "repair-decision", prompt, schema, validate)
    if fix["blocked"].strip():
        raise ValueError("AGY 需要补充信息：" + fix["blocked"])
    selected = {t["id"] for t in fix["tasks"]}
    tasks = []
    for correction in fix["tasks"]:
        task = dict(by_id[correction["id"]])
        task["instructions"] += "\n返工要求：" + correction["instructions"]
        task["depends_on"] = repair_dependencies(task, by_id, selected)
        if allow_overrides:
            if correction.get("peer", task["peer"]) != task["peer"]:
                task["peer"] = correction["peer"]
                task.pop("model", None)
                task.pop("effort", None)
            for key in ("model", "effort"):
                if (correction.get(key) or "").strip():
                    task[key] = correction[key].strip()
        tasks.append(task)
    return {"criteria": plan["criteria"], "tasks": tasks}


def quick_summary(outcome):
    opinions = outcome["verdicts"]
    names = {"agy": "AGY", "codex": "Codex", "qoder": "QoderCN"}
    results = "、".join(names.get(peer, peer) + (" 通过" if v["verdict"] == "pass" else " 未通过")
                       for peer, v in opinions.items())
    if outcome.get("skipped_judges_reason"):
        lines = ["验收未通过，本轮已跳过独立评审。"]
    else:
        lines = [("验收通过。" if outcome["passed"] else "验收未通过。") + results + "。",
                 opinions["agy"]["findings"][0]]
    for peer, verdict in opinions.items():
        if peer != "agy" and verdict["verdict"] == "fail":
            lines.append(f"{names.get(peer, peer)} 的意见：{verdict['findings'][0]}")
    for check in outcome["checks"]:
        if check["exit_code"] != 0:
            lines.append(f"检查失败（退出码 {check['exit_code']}）：{check['command']}")
    if outcome["unplanned"]:
        lines.append(f"工作区有 {outcome['unplanned']} 项计划外改动。")
        if outcome.get("unplanned_paths"):
            lines.append("请核对以下路径：" + "、".join(outcome["unplanned_paths"]))
            lines.append("完整清单 " + outcome["manifest"])
    return "\n".join(lines)


def acceptance_branch(run, state):
    policy = [state["checks"], state["judges"], state["models"].get("review"), state["runtime"]["check_timeout"],
              state["runtime"]["check_output_bytes"], state.get("review_epoch", 0)]
    if state.get("review_provider_revision"):
        policy.append(state["review_provider_revision"])
    return run / ("accept-" + digest(policy)[:16])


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
    w.check_open_assignments(run / "initial", original, w.disabled_workers(state))
    if until == "plan":
        print("计划已保存 " + str(saved), flush=True)
        return
    execute_round(run, state, run / "initial", original)
    if until == "work":
        return
    branch = acceptance_branch(run, state)
    branch.mkdir(exist_ok=True)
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
            return
    for round_no in range(state["repair_rounds"] + 1):
        next_scope = branch / ("repair-" + str(round_no + 1))
        if round_no and (branch / ("repair-" + str(round_no)) / "plan.json").is_file():
            repair_scope = branch / ("repair-" + str(round_no))
            repair_state = dict(state, scope_policy=repair_scope_policy(state))
            execute_round(run, repair_state, repair_scope, w.load(repair_scope / "plan.json"), original_plan=original)
        if round_no < state["repair_rounds"] and (next_scope / "plan.json").exists():
            continue
        accepted = effective_plan(run, original)
        dest, outcome = review(run, state, accepted, branch, repo.capture(run, work),
                               can_repair=round_no < state["repair_rounds"])
        if outcome["passed"] or round_no == state["repair_rounds"] or outcome["unplanned"]:
            skipped = outcome.get("skipped_judges_reason")
            report = dest / ("summary-skipped.txt" if skipped else summary_name)
            if not report.exists():
                content = quick_summary(outcome) if quick or skipped else agy(dest, state, "review", "summary-receipt",
                              "用三句日常中文说明交付、验证和确实存在的阻塞。通过就结束。省略摘要串、协议字段及用户未要求的后续工作。\n" +
                              w.compact({"passed":outcome["passed"], "review":outcome["verdicts"],
                                         "unplanned":outcome["unplanned"], "checks":[[c["command"],c["exit_code"]] for c in outcome["checks"]]}))
                report.write_text(content + "\n", encoding="utf-8")
            print(report.read_text(encoding="utf-8").strip(), flush=True)
            if not outcome["passed"]:
                raise RuntimeError("验收未通过，已保存实际报告 " + str(dest / "result.json"))
            return
        next_scope.mkdir(exist_ok=True)
        w.save(next_scope / "plan.json", repair_plan(dest, state, accepted, outcome))
