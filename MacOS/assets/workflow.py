#!/usr/bin/env python3
"""Run an AGY-led planning conversation, dispatch text-file tasks and review a common snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile

from capacity import availability
from gravity import run_agy
from handoff import prepare, verify
from model_settings import disabled_workers, load_models


ASSETS = Path(__file__).resolve().parent
PEERS = ("codex", "qoder")
DEMO = """创建运行状态的两份本地化资源 en.json 和 zh.json，供同一个界面使用。
每份都是仅含 queued、running、done 三个键的 UTF-8 JSON 对象。
英文值依次为 Queued、Running、Done，简体中文值依次为 排队中、运行中、已完成。
本次实验要求 Codex 和 QoderCN 各负责一份，哪方写哪份由 AGY 决定。两份可并行。"""
EXPECTED = {"en.json": dict(queued="Queued", running="Running", done="Done"),
            "zh.json": dict(queued="排队中", running="运行中", done="已完成")}
STRINGS = {"type": "array", "items": {"type": "string"}}
TASK_ID_PATTERN = r"^[a-z][a-z0-9_-]{0,39}$"
TASK = {"type": "object", "required": ["id", "peer", "files", "instructions", "depends_on"],
        "properties": {"id": {"type": "string", "pattern": TASK_ID_PATTERN},
                       "peer": {"type": "string", "enum": list(PEERS)},
                       "files": STRINGS, "instructions": {"type": "string"},
                       "depends_on": {"type": "array", "items": {"type": "string", "pattern": TASK_ID_PATTERN}},
                       "effort": {"type": "string"}, "model": {"type": ["string", "null"]}}}
PLAN = {"type": "object", "required": ["criteria", "tasks"],
        "properties": {"criteria": STRINGS, "tasks": {"type": "array", "items": TASK}}}
VERDICT = {"type": "object", "required": ["verdict", "sha256", "findings"],
           "properties": {"verdict": {"type":"string", "enum":["pass", "fail"]},
                          "sha256": {"type":"string"}, "findings": STRINGS}}


def save(path, data):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    Path(f.name).replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True)


def response_json(text):
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*)\n```", text, re.S | re.I)
    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"JSON 包含重复的键 {key!r}")
            obj[key] = value
        return obj
    return json.loads(fence[1] if fence else text, object_pairs_hook=unique_keys)


def work_peers(state, *, planning=False):
    disabled = disabled_workers(state)
    peers = [peer for peer in (*PEERS, *state.get("providers", {})) if peer not in disabled]
    missing = disabled.intersection(PEERS)
    if planning and state.get("demo") and missing:
        raise ValueError("双 CLI 示例要求 Codex 和 QoderCN 都能实施，已禁用：" + "、".join(sorted(missing))
                         + "。请用 --models 提供两方有效的工作阶段设置，或修改 agent.md 模型表后新建运行。")
    if planning and not peers:
        raise ValueError("所有工单执行方均已禁用，请用 --models 启用至少一方，或修改 agent.md 后新建运行。")
    return peers


def delivery_record(scope, key):
    """Keep per-task state apart from round plans, AGY receipts and Windows device names."""
    if not isinstance(key, str) or not re.fullmatch(TASK_ID_PATTERN, key):
        raise ValueError("任务 ID 无效")
    original = scope / (key + ".json")
    # Task IDs are lowercase ASCII and have no extension or whitespace.
    device = re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[1-9]", key) is not None
    if key == "plan" and scope.name != "initial":
        return scope / "delivery.plan.json"
    if not device and not key.startswith(("submit-", "scope-approval-")):
        return original
    safe = scope / ("delivery." + key + ".json")
    # Older POSIX runs could use a device name. A legacy AGY receipt at this
    # path, however, has no task base and must never be reused as delivery state.
    if not safe.exists() and not (device and os.name == "nt") and original.is_file():
        saved = load(original)
        if isinstance(saved, dict) and isinstance(saved.get("base"), str):
            return original
    return safe


def check_open_assignments(scope, plan, disabled):
    blocked = {}
    for task in plan["tasks"]:
        if task["peer"] in disabled:
            path = delivery_record(scope, task["id"])
            if not path.is_file() or load(path).get("applied") is not True:
                blocked[task["id"]] = task["peer"]
    if blocked:
        jobs = "、".join(f"{key}（{peer}）" for key, peer in blocked.items())
        raise ValueError(f"这些未合入工单的执行方已设为不使用：{jobs}。请用 --models 保留其工作阶段设置，或新建运行重新分工。")


def settings(state, phase, peer, choice=None):
    preference = state["models"].get(phase, {}).get(peer, {})
    if state.get("work_order_version") == 1:
        # Reproduce the settings already bound to historical jobs and model journals.
        chosen = dict(choice or {})
        if phase == "plan":
            chosen.setdefault("effort", "high")
        chosen.update(preference)
        return {k: v for k, v in chosen.items() if k in ("model", "effort") and v}
    chosen = {"effort": "high"} if phase == "plan" else {}
    for source in (preference, choice or {}):
        for key in ("model", "effort"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                chosen[key] = value.strip()
    return chosen


def agy(run, state, phase, name, prompt, commands=(), conversation=None, schema=None):
    return run_agy(prompt, state["workspace"], allowed=commands, conversation=conversation,
                   receipt=run / (name + ".json"), timeout=480, schema=schema, **settings(state, phase, "agy"))


def instructions(commands):
    return ("以下是即时提交命令。使用终端工具逐条原样执行，每条执行一次。"
            "所有启动回执收到后，只回复「已提交」并立即结束本轮。"
            "协调程序会在子任务退出后接收结果；请勿查询进度、读取结果文件或等待下游模型。\n"
            + "\n".join(commands))


def _submit_jobs(run, state, phase, stage, commands, conversation=None):
    """Submit uncached assignments in a short AGY turn, then wait outside the model."""
    from handoff import wait_for_completion

    stage_receipt = run / (stage + ".json")
    receipts = {name: run / name / "submit-receipt.json" for name in commands}
    pending = {}
    for name, cmd in commands.items():
        if load(run / name / "state.json").get("status") == "SUCCESS":
            # Older runs kept one receipt per batch. Retain it before a partial retry.
            saved = receipts[name] if receipts[name].exists() else stage_receipt
            if saved.exists():
                try:
                    verify(run, name, cmd, saved)
                except (OSError, ValueError, RuntimeError):
                    pass
                else:
                    if saved != receipts[name]:
                        save(receipts[name], load(saved))
                    continue
        pending[name] = cmd
    if not pending:
        return receipts

    agy(run, state, phase, stage, instructions(pending.values()), tuple(pending.values()), conversation)
    trace = load(stage_receipt)
    observed = {event.get("command_sha256") for event in trace.get("tools", [])
                if event.get("ok") is True and trace.get("status") == "SUCCESS"}
    missing = []
    for name, cmd in pending.items():
        if hashlib.sha256(cmd.encode()).hexdigest() not in observed:
            missing.append(name)
            continue
        save(receipts[name], trace)
        wait_for_completion(run, name)
    if missing:
        raise RuntimeError("AGY 未提交以下任务：" + "、".join(missing))
    return receipts


def path_in_workspace(work, name):
    work = work.resolve()
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"无效交付路径 {name!r}")
    path = work / name
    if path == work or path.resolve() != path or any(p in (".git", "..") for p in Path(name).parts):
        raise ValueError(f"交付路径越界或含符号链接 {name!r}")
    if Path(name).as_posix() != name or (path.exists() and not path.is_file()):
        raise ValueError(f"交付路径无效 {name!r}")
    return path


def check_plan(plan, work, demo, peers=PEERS, shared_files=False):
    tasks = plan["tasks"]
    if (not isinstance(tasks, list) or not tasks or not isinstance(plan.get("criteria"), list)
            or not plan["criteria"] or not all(isinstance(s, str) and s.strip() for s in plan["criteria"])):
        raise ValueError("计划需要验收条件和分工")
    by_id, owners, paths = {}, set(), set()
    for t in tasks:
        key = t["id"]
        if not isinstance(key, str) or not re.fullmatch(TASK_ID_PATTERN, key) or key in by_id:
            raise ValueError("任务 ID 无效或重复")
        if (t["peer"] not in peers or not isinstance(t["files"], list) or not t["files"]
                or not isinstance(t.get("depends_on"), list) or not isinstance(t["instructions"], str)
                or not t["instructions"].strip() or not all(isinstance(v, str) for v in t["depends_on"])):
            raise ValueError(f"任务分工无效 {key}")
        by_id[key] = t
        owners.add(t["peer"])
        for name in t["files"]:
            path_in_workspace(work, name)
            if (name in paths and not shared_files) or t["files"].count(name) > 1:
                raise ValueError(f"多个任务写同一文件 {name}")
            paths.add(name)
    if demo and (owners != set(PEERS) or paths != set(EXPECTED) or len(tasks) != 2):
        raise ValueError("本次双 CLI 实验需要双方各负责一种语言")
    done = set()
    while len(done) < len(tasks):
        ready = {k for k, t in by_id.items() if k not in done and set(t["depends_on"]) <= done}
        if not ready:
            raise ValueError("任务依赖有环或引用不存在的任务")
        done.update(ready)


def planning_inputs(scope, state, peers):
    """Pin the planning round's local checks so every participant sees the same input on resume."""
    schema = deepcopy(PLAN)
    properties = schema["properties"]["tasks"]["items"]["properties"]
    properties["peer"]["enum"] = list(peers)
    path = scope / "planning-checks.json"
    if path.is_file():
        return load(path), schema
    if (scope / "draft.json").is_file() or (scope / "draft-input.json").is_file() or any(scope.glob("draft-receipt*")):
        # Runs started before checks were included already have signed prompts and a signed schema.
        del properties["id"]["pattern"]
        del properties["depends_on"]["items"]["pattern"]
        return "", schema
    commands = []
    for spec in state.get("checks", []):
        if isinstance(spec, dict):
            flag = "--shell-check" if spec.get("shell") is True else "--check"
            commands.append(f"{flag} {spec['command']}")
        else:
            commands.append("--check " + spec)
    context = ("\n本机协调器的 Python 解释器：" + sys.executable +
               "\n用户指定的本地验收命令（按顺序在独立检出中执行，规划时仅据此制定验收条件）：\n" +
               "\n".join(commands or ["（未指定）"]))
    save(path, context)
    return context, schema


def plan_run(run, state):
    work = Path(state["workspace"])
    check_context, schema = planning_inputs(run, state, PEERS)
    draft_path = run / "draft.json"
    if not draft_path.exists():
        limits = availability()
        save(run / "availability.json", limits)
        prompt = ("你是方案负责人 AGY。请只制定一份简短草案，写明分工、依赖与可观察验收条件。"
                  "不要调用外部模型或改文件。未指定的执行模型按难度与实际可见额度选择。"
                  "额度未知时保持未知，模型名称未知时用提供方默认模型。\n"
                  + state["request"] + "\n容量信息 " + compact(limits) + "\n用户设置 " + compact(state["models"]) + check_context)
        draft = agy(run, state, "plan", "draft-receipt", prompt)
        cid = load(run / "draft-receipt.json")["conversation_id"]
        if not cid:
            raise ValueError("未取得独立规划会话 ID")
        save(draft_path, {"conversation": cid, "draft": draft})
    draft = load(draft_path)
    consult = "请独立评议 AGY 的草案，指出会影响分工或验收的问题，给出修改建议。只讨论。\n" + state["request"] + "\n" + draft["draft"] + check_context
    commands = {"consult-" + p: prepare(run, "consult-" + p, p, consult, work, settings(state, "plan", p))
                for p in state["consult"]}
    receipts = _submit_jobs(run, state, "plan", "plan-receipt", commands, draft["conversation"])
    feedback = {p: verify(run, "consult-" + p, commands["consult-" + p], receipts["consult-" + p])
                for p in state["consult"]}
    result = agy(run, state, "plan", "plan-format", "所有顾问均已完成。请结合初稿与以下实际评议，"
                 "用给定的 JSON Schema 确定最终任务分工和验收条件。每个文件只有一个负责人，"
                 "未知的模型名称用 null。评议全文\n" + compact(feedback) + check_context,
                 conversation=draft["conversation"], schema=schema)
    (run / "structured-plan.txt").write_text(result, encoding="utf-8")
    plan = response_json(result)
    check_plan(plan, work, state["demo"])
    save(run / "plan.json", plan)
    print("方案已定稿：" + "，".join(t["peer"] + " → " + ", ".join(t["files"]) for t in plan["tasks"]), flush=True)
    return plan


def read_text(work, name):
    path = path_in_workspace(work, name)
    return path.read_bytes().decode("utf-8") if path.is_file() else None


def _file_digest(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest() if content is not None else None


def _worker_files(answer, task, demo):
    report = response_json(answer)
    files = report.get("files") if isinstance(report, dict) else None
    if not isinstance(files, dict) or set(files) != set(task["files"]):
        raise ValueError("交付文件清单与分工不一致")
    for name, content in files.items():
        if not isinstance(content, str):
            raise ValueError(f"{name} 的内容不是文本")
        content.encode("utf-8")
        if demo and json.loads(content) != EXPECTED[name]:
            raise ValueError(f"{name} 的状态资源与实验要求不符")
    return files


def _write_delivery(work, name, content, before):
    import os

    target = path_in_workspace(work, name)
    current = read_text(work, name)
    if current == content:
        return
    if current != before:
        raise ValueError(f"{name} 在分派后已被修改，停止覆盖")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content.encode("utf-8"))
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if before is None:
            # Creating via a hard link cannot replace a file created by another writer.
            os.link(tmp, target)
        else:
            tmp.chmod(target.stat().st_mode & 0o777)
            if read_text(work, name) != before:
                raise ValueError(f"{name} 在提交前已改变，停止覆盖")
            tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def _worker_models(run, name, task, options, state):
    preference = state["models"].get("work", {}).get(task["peer"], {})
    model = options.get("model")
    if preference.get("model"):
        backups = preference.get("fallback_models", [])
        if not isinstance(backups, list) or not all(isinstance(m, str) and m.strip() for m in backups):
            raise ValueError("fallback_models 必须是模型名称的列表")
    else:
        backups = [None] if model else []
    candidates = list(dict.fromkeys([model, *backups]))
    path = run / (name + "-models.json")
    if path.exists():
        record = load(path)
        if record["peer"] != task["peer"] or record["candidates"] != candidates:
            raise ValueError(f"{name} 保存的候选模型与本次设置不一致")
    else:
        record = {"peer": task["peer"], "candidates": candidates,
                  "attempts": [{"model": model, "status": "selected"}]}
        save(path, record)
    return record


def _record_model_result(run, name, record):
    """Observe the peer's durable result; advance only after an eligible provider error."""
    status_path = run / name / "state.json"
    spec_path = run / name / "job.json"
    if not status_path.exists() or not spec_path.exists():
        return False, None
    state = load(status_path)
    attempt = record["attempts"][-1]
    if state.get("status") not in ("SUCCESS", "ERROR") or load(spec_path).get("model") != attempt["model"]:
        return False, None
    path = run / (name + "-models.json")
    if state["status"] == "SUCCESS":
        if attempt["status"] != "success":
            attempt["status"] = "success"
            save(path, record)
        return False, None
    failure = state.get("error", "provider")
    attempt["status"] = failure
    candidates = record["candidates"]
    next_index = len(record["attempts"])
    can_switch = failure in ("model_unavailable", "quota") and next_index < len(candidates)
    if can_switch:
        record["attempts"].append({"model": candidates[next_index], "status": "selected"})
    save(path, record)
    if can_switch:
        return True, None
    tried = " → ".join(entry["model"] or "提供方默认模型" for entry in record["attempts"])
    return False, f"{name}（{record['peer']}，{tried}）：{state.get('message') or failure}"


def _implement_group(run, state, plan, work, group):
    from handoff import invalidate
    from peers import FAILURE_MESSAGES, failure_category

    stage = "dispatch-" + group[0]["id"]
    manifest = run / (stage + "-applied.json")
    applied = load(manifest) if manifest.exists() else {}
    filenames = {s for task in group for s in task["files"]}
    if not isinstance(applied, dict) or not applied.keys() <= filenames:
        raise ValueError(f"{stage} 的交付记录与计划不一致")
    for name, digest in applied.items():
        if not isinstance(digest, str) or _file_digest(read_text(work, name)) != digest:
            raise ValueError(f"{name} 在交付后已改变，保留当前文件并停止恢复")
    if applied.keys() == filenames:
        return

    specs, before, models = {}, {}, {}
    for task in group:
        name = "task-" + task["id"]
        baseline = run / (name + "-before.json")
        if not baseline.exists():
            save(baseline, {s: read_text(work, s) for s in task["files"]})
        initial = load(baseline)
        before.update(initial)
        payload = {"task": task, "criteria": plan["criteria"], "initial_files": initial,
                   "dependencies": {s: read_text(work, s) for dep in task["depends_on"]
                                    for other in plan["tasks"] if other["id"] == dep for s in other["files"]}}
        prompt = ("你负责实现以下任务。输出单个 JSON 对象，唯一字段 files 是路径到完整 UTF-8 文本内容的映射。"
                  "交付所有分配给你的文件，调度器会将原文写入磁盘。\n需求 " + state["request"] +
                  "\n分工 " + compact(payload))
        options = settings(state, "work", task["peer"], {"model": task.get("model"), "effort": task.get("effort")})
        specs[name] = (task, prompt, options)
        models[name] = _worker_models(run, name, task, options, state)

    for name, record in models.items():
        # Recover a result recorded by the peer just before the dispatcher was interrupted.
        _record_model_result(run, name, record)
    malformed = set()
    while True:
        commands = {name: prepare(run, name, task["peer"], prompt, work,
                                  {**options, "model": models[name]["attempts"][-1]["model"]})
                    for name, (task, prompt, options) in specs.items()}
        dispatch_error = None
        try:
            receipts = _submit_jobs(run, state, "work", stage, commands)
        except (OSError, RuntimeError) as exc:
            dispatch_error = exc
        outcomes = [_record_model_result(run, name, record) for name, record in models.items()]
        errors = [reason for _, reason in outcomes if reason]
        outer_failure = failure_category(dispatch_error) if dispatch_error else None
        if outer_failure in ("auth", "permission"):
            errors.append("AGY：" + FAILURE_MESSAGES[outer_failure])
        if errors:
            raise RuntimeError("；".join(errors)) from dispatch_error
        if any(switched for switched, _ in outcomes):
            continue
        if dispatch_error:
            raise dispatch_error
        edits, invalid = {}, []
        for name, (task, _, _) in specs.items():
            answer = verify(run, name, commands[name], receipts[name])
            try:
                edits.update(_worker_files(answer, task, state["demo"]))
            except ValueError as exc:
                invalidate(run, name)
                if name in malformed:
                    raise ValueError(f"{name} 重新作答后仍未交付有效内容：{exc}") from exc
                malformed.add(name)
                invalid.append(name)
        if not invalid:
            break

    for name, content in edits.items():
        current = read_text(work, name)
        if name in applied and _file_digest(current) != applied[name]:
            raise ValueError(f"{name} 在交付后已改变，停止恢复")
        if current not in (content, before[name]):
            raise ValueError(f"{name} 在分派后已改变，停止覆盖")
    for name, content in edits.items():
        if name not in applied:
            _write_delivery(work, name, content, before[name])
            applied[name] = _file_digest(content)
            save(manifest, applied)


def implement(run, state, plan):
    work = Path(state["workspace"])
    pending = {t["id"]: t for t in plan["tasks"]}
    done = set()
    while pending:
        group = [t for t in pending.values() if set(t["depends_on"]) <= done]
        _implement_group(run, state, plan, work, group)
        for task in group:
            done.add(task["id"])
            del pending[task["id"]]


def review(run, state, plan):
    work = Path(state["workspace"])
    from checks import demo_check, run_checks
    checks = ([demo_check(work)] if state["demo"] else []) + run_checks(work, state.get("checks", []))
    def snapshot():
        content = {s: read_text(work, s) for t in plan["tasks"] for s in t["files"]}
        authors = []
        for t in plan["tasks"]:
            status = load(run / ("task-" + t["id"]) / "state.json")
            authors.append({"peer": t["peer"], "files": t["files"], "status": status["status"],
                            "answer_sha256": status.get("answer_sha256")})
        evidence = {"request": state["request"], "criteria": plan["criteria"], "files": content,
                    "assignments": authors, "checks": checks}
        if state.get("text_review_epoch"):
            evidence["review_epoch"] = state["text_review_epoch"]
        if state["demo"] and work == run / "workspace":
            evidence["workspace_files"] = sorted(p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file())
            if evidence["workspace_files"] != sorted(EXPECTED):
                raise ValueError("本地验收失败：独立实验目录的文件清单与计划不一致")
        return evidence
    evidence = snapshot()
    files = evidence["files"]
    if state["demo"] and {p: response_json(s) for p, s in files.items()} != EXPECTED:
        raise ValueError("本地验收失败：中英文状态资源与需求不符")
    digest = hashlib.sha256(compact(evidence).encode()).hexdigest()
    current = run / ("review-" + digest[:16])
    current.mkdir(exist_ok=True)
    packet = dict(evidence, sha256=digest)
    save(current / "snapshot.json", packet)
    inspect = shlex.join([sys.executable, "-B", str(ASSETS / "checks.py"), str(current / "snapshot.json"), str(work)])
    prompt = ('独立验收实际交付。已提供机器实测结果、分工回执与文件全文。逐条核对验收标准，独立形成结论。'
              '如需终端复核，可运行以下已授权的只读命令，原样执行即可；除此之外不需要其他工具。\n' + inspect + '\n'
              '输出 JSON，格式 {"verdict":"pass 或 fail","sha256":"输入摘要","findings":["你的独立验证依据"]}。\n' +
              compact(packet))
    def judge(peer):
        verdict_path = current / (peer + "-verdict.json")
        if verdict_path.exists():
            return load(verdict_path)
        isolated = current / ("workspace-" + peer)
        isolated.mkdir(exist_ok=True)
        if peer == "agy":
            raw = agy(current, dict(state, workspace=str(isolated)), "review", "agy-review", prompt, [inspect], schema=VERDICT)
        else:
            cmd = prepare(current, "codex", "codex", prompt, isolated, settings(state, "review", "codex"))
            receipts = _submit_jobs(current, state, "review", "codex-dispatch", {"codex": cmd})
            raw = verify(current, "codex", cmd, receipts["codex"])
        try:
            value = response_json(raw)
            if (not isinstance(value, dict) or value.get("sha256") != digest or value.get("verdict") not in ("pass", "fail")
                    or not isinstance(value.get("findings"), list) or not value["findings"]
                    or not all(isinstance(s, str) and s.strip() for s in value["findings"])):
                raise ValueError(f"{peer} 验收未提供有效结论、摘要及依据")
        except ValueError:
            if peer == "codex":
                from handoff import invalidate
                invalidate(current, "codex")
            raise
        save(verdict_path, value)
        return value
    with ThreadPoolExecutor(max_workers=2) as pool:
        verdicts = dict(zip(("agy", "codex"), pool.map(judge, ("agy", "codex"))))
    if evidence != snapshot():
        raise ValueError("交付物在验收期间发生变化，请重新验收")
    passed = all(c["exit_code"] == 0 for c in checks) and all(v["verdict"] == "pass" for v in verdicts.values())
    save(run / "result.json", {"passed": passed, "snapshot": digest, "verdicts": verdicts,
                               "workspace": str(work), "review": current.name})
    report = current / "summary.txt"
    if not report.exists():
        summary = agy(current, state, "review", "summary-receipt",
                      "你是向用户汇报的 AGY。直接用日常中文写一个短段落，通常三句话就够。"
                      "先说交付和是否通过，再说谁完成了什么、验证了哪些具体行为。通过即可结束，"
                      "不必询问是否接收。只有确有分歧时才列出复现步骤和要用户决定的问题。"
                      "不用技术摘要串、会话 ID、绝对路径、Markdown 模板或工具调用。\n" +
                      compact({"request": state["request"], "verdicts": verdicts, "checks": checks, "passed": passed}))
        report.write_text(summary + "\n", encoding="utf-8")
    print(report.read_text(encoding="utf-8").strip(), flush=True)
    if not passed:
        raise ValueError("双方验收未全部通过，详见 result.json 中的具体意见")
    print("双方独立验收通过。结果 " + str(run / "result.json"), flush=True)


def main():
    import operations
    from provider_plugins import load_providers
    from runtime_lock import exclusive
    parser = argparse.ArgumentParser(description="反重力规划、派工和同版双验收")
    parser.add_argument("--resume", type=Path, help="恢复一项运行，可以覆盖尚待运行阶段的设置")
    parser.add_argument("--status", type=Path, help="显示运行进度与工单会话，不调用模型")
    parser.add_argument("--request", help="自定义需求，默认运行双语资源示例")
    parser.add_argument("--workspace", type=Path, help="目标目录，默认使用本次运行的独立目录")
    parser.add_argument("--models", type=Path, help="用此 JSON 覆盖 agent.md 模型表")
    parser.add_argument("--providers", type=Path, help="可选本地适配器，JSON 内容为名称到 argv 数组的映射")
    parser.add_argument("--consult-qoder", action="store_true", help="邀请 QoderCN 一起讨论")
    parser.add_argument("--consult", action="append", default=[], help="额外讨论方，可重复指定")
    parser.add_argument("--extra-review", action="append", default=[], help="在 AGY + Codex 之外邀请额外验收方")
    parser.add_argument("--review-qoder", action=argparse.BooleanOptionalAction,
                        help="选择是否邀请 QoderCN 独立验收，新任务默认不邀请，恢复时沿用上次选择")
    parser.add_argument("--check", action=operations.CheckAction, default=[], help="验收时执行的命令，可重复指定")
    parser.add_argument("--clear-checks", action="store_true", help="恢复时清空以往的检查命令")
    parser.add_argument("--recheck", action="store_true", help="忽略上次测试和评审缓存，重新验证同一版")
    parser.add_argument("--review-on-check-fail", action=argparse.BooleanOptionalAction,
                        help="在有返工余额时，即使测试失败或有计划外文件也启动独立评审")
    parser.add_argument("--archive-on-pass", action="store_true", help="成功验收后自动创建校验过的归档")
    parser.add_argument("--profile", choices=("full", "quick"),
                        help="quick 直接用独立验收意见汇报；两个预设都由 AGY 与 Codex 讨论和验收")
    parser.add_argument("--dispatch", choices=("agy","local"), help="由本地协调器或 AGY 启动工单。新运行默认 local，恢复时沿用原设置")
    parser.add_argument("--scope-policy", choices=("strict", "agy"), help="使用静态文件清单，或允许 AGY 审批具体新增路径")
    parser.add_argument("--repair-scope-policy", choices=("inherit", "agy"),
                        help="返工工单的文件范围策略。默认继承 --scope-policy，agy 允许逐项审批额外路径")
    parser.add_argument("--shared-files", choices=("parallel", "serialize"), help="允许同文件并行合并，或串行调度重叠工单")
    parser.add_argument("--workers", type=operations.positive, help="同时执行的最大工单数，默认 3")
    parser.add_argument("--repair-rounds", type=int, help="最多自动返工次数，默认 2，0 表示仅验收")
    parser.add_argument("--until", choices=("plan", "work", "review"), default="review",
                        help="停止在计划定稿、初始工单合入或最终验收（默认）")
    parser.add_argument("--plan-review", action="store_true", help="计划定稿后等待人确认，默认直接实施")
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--approve-plan", type=int, metavar="VERSION", help="批准所看的版本并继续")
    decision.add_argument("--plan-feedback", nargs=2, metavar=("VERSION", "意见"),
                          help="请 AGY 和 Codex 按人的意见修订该版计划，再交人检查")
    operations.add_options(parser)
    args = parser.parse_args()
    has_decision = args.approve_plan is not None or args.plan_feedback is not None
    if has_decision:
        if not args.resume or args.status or args.archive or args.compact:
            parser.error("提交计划决定请使用 --resume 运行目录")
        if args.plan_feedback:
            number, message = args.plan_feedback
            if not re.fullmatch(r"[1-9][0-9]*", number) or not message.strip():
                parser.error("--plan-feedback 需要正整数版本号和非空意见")
            args.plan_feedback = (int(number), message.strip())
        elif args.approve_plan < 1:
            parser.error("--approve-plan 需要正整数版本号")
    if args.review_qoder is False and "qoder" in args.extra_review:
        parser.error("--no-review-qoder 与 --extra-review qoder 不能同时指定")
    if args.repair_rounds is not None and args.repair_rounds < 0:
        parser.error("--repair-rounds 不能为负数")
    if getattr(args, "compact", None):
        archive, count = operations.compact_run(args.compact)
        if archive:
            print(f"归档已校验，本次释放 {count} 份独立工作副本。归档 {archive}")
        else:
            print("当前运行没有可清理的工作副本。")
        return
    if args.archive:
        print("已校验的归档", operations.archive_run(args.archive))
        return
    if args.status:
        run = args.status.resolve()
        state = load(run / "request.json")
        progress = load(run / "progress.json") if (run / "progress.json").exists() else {}
        try:
            with (run / ".workflow.lock").open("a") as lock, exclusive(lock, blocking=False):
                active = False
        except BlockingIOError:
            active = True
        if not active and progress.get("status") == "running":
            progress = dict(progress, status="coordinator_offline", resume="--resume " + str(run))
        report = {"run": str(run), "workspace": state["workspace"], "progress": progress}
        if state.get("plan_review") and (run / "plan-review.json").is_file():
            gate = load(run / "plan-review.json")
            decision = "approved" if gate.get("approved_version") else "awaiting_plan_review"
            if gate.get("pending_feedback"):
                decision = "revision_requested"
            report["plan_review"] = {"version": len(gate["versions"]), "decision": decision}
            if not active and progress.get("status") == "awaiting_plan_review" and decision != "awaiting_plan_review":
                report["progress"] = dict(progress, status="ready_to_resume", resume="--resume " + str(run))
        print(compact(report))
        for directory in sorted(operations.coordinator_records(run, state["workspace"])):
            phase = load(directory / "state.json")
            sid = load(directory / "session.json") if (directory / "session.json").exists() else {}
            print(directory.relative_to(run), phase.get("status"), sid.get("id") or sid.get("session_id") or "—")
        return
    old = args.resume.resolve() if args.resume else None
    oldstate = load(old / "request.json") if old else {}
    fork = bool(old and ((args.request is not None and args.request != oldstate["request"])
                         or (args.workspace and args.workspace.resolve() != Path(oldstate["workspace"]))
                         or ((args.consult or args.consult_qoder) and (old / "plan.json").exists()
                             and not set(args.consult + (["qoder"] if args.consult_qoder else [])) <= set(oldstate["consult"]))))
    providers = load_providers(args.providers) if args.providers else oldstate.get("providers", {})
    if fork and has_decision:
        parser.error("计划决定只能用于原运行；更换需求、工作区或讨论组后请先查看新计划。")
    models = (load_models(ASSETS.parent / "agent.md", args.models, providers=providers) if args.models or not old
              else oldstate.get("models", {}))
    known = set(PEERS) | set(providers)
    if set(args.consult + args.extra_review) - known:
        parser.error("额外参与方须为內置 CLI 或 --providers 显式注册的名称")
    demo = args.request is None and oldstate.get("demo", True)
    if fork or not old:
        work_peers({"work_order_version": 2, "models": models, "providers": providers, "demo": demo}, planning=True)
    run = operations.new_run(args) if fork or not old else old
    with (run / ".workflow.lock").open("a") as lock, exclusive(lock, blocking=False):
        state = load(run / "request.json") if old and not fork else {}
        if not state:
            work = (args.workspace or (Path(oldstate["workspace"]) if old else run / "workspace")).resolve()
            work.mkdir(parents=True, exist_ok=True)
            state = {"format":2,"request":args.request or oldstate.get("request", DEMO),"workspace":str(work),
                     "demo": demo,
                     "consult":oldstate.get("consult", ["codex"]),"judges":oldstate.get("judges", ["agy","codex"]),
                     "checks":oldstate.get("checks", []),"transport":oldstate.get("transport","agy") if old else "local"}
            state["work_order_version"] = 2
            if fork:
                state["forked_from"] = str(old)
                print("需求、工作区或已定稿的参与方有变，另建运行，原记录保留。", flush=True)
        state.setdefault("work_order_version", 1)
        prior_providers = state.get("providers", {})
        state.update(models=models, providers=providers)
        if args.review_on_check_fail is not None and state.get("format") != 2:
            parser.error("--review-on-check-fail 适用于原生工作副本流程")
        if state.get("format") != 2 and any((args.profile, args.scope_policy, args.repair_scope_policy, args.shared_files,
                                             args.review_qoder, "qoder" in args.extra_review,
                                             args.plan_review, has_decision)):
            parser.error("这些选项适用于原生工作副本流程；历史文本交付任务使用原有模式恢复")
        profile = args.profile or state.get("profile", oldstate.get("profile", "full"))
        state["profile"] = profile
        if args.plan_review or state.get("plan_review") or (fork and oldstate.get("plan_review")):
            if not state.get("plan_review") and (run / "initial").exists():
                parser.error("此运行已开始实施，无法再为原计划开启实施前审核")
            state["plan_review"] = True
        state["scope_policy"] = args.scope_policy or state.get("scope_policy", oldstate.get("scope_policy", "strict"))
        state["repair_scope_policy"] = (args.repair_scope_policy or state.get("repair_scope_policy")
                                        or oldstate.get("repair_scope_policy", "inherit"))
        state["shared_files"] = args.shared_files or state.get("shared_files", oldstate.get("shared_files", "parallel"))
        operations.configure_resources(args, state, oldstate, run)
        if args.archive_on_pass: state["archive_on_pass"] = True
        state["consult"] = list(dict.fromkeys(state["consult"] + args.consult + (["qoder"] if args.consult_qoder else [])))
        state["judges"] = list(dict.fromkeys(state.get("judges", ["agy","codex"]) + args.extra_review))
        if args.review_qoder is True and "qoder" not in state["judges"]:
            state["judges"].append("qoder")
        elif args.review_qoder is False:
            state["judges"] = [peer for peer in state["judges"] if peer != "qoder"]
        if (set(state["consult"] + state["judges"]) - {"agy"} - known):
            parser.error("当前任务有参与方缺少适配器，请保留对应的 --providers 项")
        if args.providers and state.get("format") == 2 and any(
                peer in prior_providers and prior_providers[peer] != providers[peer] for peer in state["judges"]):
            state["review_provider_revision"] = state.get("review_provider_revision", 0) + 1
        if args.dispatch: state["transport"] = args.dispatch
        if args.check or args.shell_check or args.clear_checks: state["checks"] = operations.check_specs(args)
        state["runtime"] = operations.runtime_options(args, state.get("runtime", oldstate.get("runtime")))
        state["workers"] = args.workers or state.get("workers", oldstate.get("workers",3))
        state["repair_rounds"] = (args.repair_rounds if args.repair_rounds is not None else
                                  state.get("repair_rounds", oldstate.get("repair_rounds",2)))
        if args.recheck:
            # Historical text runs could contain an unused review_epoch. Keep their cached
            # verdicts until the user explicitly requests fresh reviewers.
            key = "review_epoch" if state.get("format") == 2 else "text_review_epoch"
            state[key] = state.get(key, 0) + 1
        if state.get("format") == 2:
            state["review_on_check_fail"] = (args.review_on_check_fail if args.review_on_check_fail is not None else
                                             state.get("review_on_check_fail", oldstate.get("review_on_check_fail", False)))
        if args.models and old and state.get("format") == 2:
            from model_settings import resolve_models
            disabled = disabled_workers(state)
            if (run / "plan.json").is_file() and disabled:
                from engine import acceptance_branch
                check_open_assignments(run / "initial", load(run / "plan.json"), disabled)
                branch = acceptance_branch(run, state)
                for path in branch.glob("repair-*/plan.json"):
                    number = path.parent.name.removeprefix("repair-")
                    if number.isdecimal() and int(number) <= state["repair_rounds"]:
                        check_open_assignments(path.parent, load(path), disabled)
            elif not (run / "plan.json").is_file():
                work_peers(state, planning=True)
            limits = availability()
            state["models"] = resolve_models(models, limits, disabled_work_peers=disabled)
            save(run / "availability.json", limits)
        if has_decision:
            from plan_review import record_decision
            if not state.get("plan_review"):
                parser.error("此运行尚未开启人工审核，请先用 --resume 运行目录 --plan-review 查看计划")
            record_decision(run, args.approve_plan, args.plan_feedback)
        save(run / "request.json", state)
        print("运行目录 " + str(run), flush=True)
        if not args.detach:
            try:
                save(run / "progress.json", {"status":"running","until":args.until})
                if state.get("format") == 2:
                    from engine import run_native
                    waiting = run_native(run, state, args.until)
                    if waiting:
                        save(run / "progress.json", waiting)
                        return
                else:
                    plan = load(run / "plan.json") if (run / "plan.json").exists() else plan_run(run,state)
                    check_plan(plan, Path(state["workspace"]), state["demo"])
                    if args.until in ("work", "review"):
                        implement(run,state,plan)
                    if args.until == "review":
                        review(run,state,plan)
                status = {"plan": "planned", "work": "worked", "review": "passed"}[args.until]
                save(run / "progress.json", {"status":status})
                if args.until == "work":
                    print("初始工单已合入工作区 " + state["workspace"] + "。使用 --resume 恢复验收。", flush=True)
            except BaseException as exc:
                save(run / "progress.json", {"status":"interrupted" if isinstance(exc, KeyboardInterrupt) else "stopped",
                                             "reason":str(exc)[-1500:]})
                raise
    if args.detach:
        pid, log = operations.detach_run(run, args.until, Path(__file__))
        print(f"后台协调器 PID {pid}，日志 {log}", flush=True)
    elif args.until == "review" and state.get("compact_on_pass"):
        archive, count = operations.compact_run(run)
        print(f"已释放 {count} 份可再生成的工作副本。" + (f" 归档 {archive}" if archive else ""), flush=True)
    elif args.until == "review" and state.get("archive_on_pass"):
        index = run / "auto-archive.json"
        saved = load(index) if index.exists() else {}
        version = hashlib.sha256(compact(load(run / "result.json")).encode()).hexdigest()
        if saved.get("version") != version or not Path(saved["archive"]).is_file():
            saved = {"version":version, "archive":str(operations.archive_run(run))}
            save(index, saved)
        print("已校验的归档", saved["archive"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        sys.exit(str(error))
