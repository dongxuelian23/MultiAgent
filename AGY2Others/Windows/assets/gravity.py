"""Run one Antigravity conversation and retain a small execution receipt."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import queue
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import sys
import threading
import time

from runtime_lock import NO_WINDOW


_POWERSHELL_SINGLE_QUOTES = str.maketrans({quote: quote * 2 for quote in "'‘’‚‛"})


def terminal_command(argv):
    """Format an argv for PowerShell on Windows or a POSIX shell elsewhere."""
    if os.name == "nt":
        return "& " + " ".join("'" + arg.translate(_POWERSHELL_SINGLE_QUOTES) + "'" for arg in argv)
    return shlex.join(argv)


def _executable():
    override = os.environ.get("AGY_BIN")
    candidates = [override] if override else [
        "agy",
        "~/.local/bin/agy",
        "/Applications/Gemini.app/Contents/Helpers/agy",
    ]
    for candidate in candidates:
        binary = shutil.which(os.path.expanduser(candidate))
        if binary:
            return os.path.abspath(binary)
    raise FileNotFoundError("找不到 AGY。请用 AGY_BIN 指定可执行文件。")


def _public_text(value):
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", str(value))
    text = text.replace(str(Path.home()) + "/", "~/")
    text = re.sub(r"(?i)(https?://)[^/\s@]+:[^/\s@]+@", r"\1[redacted]@", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[email]", text)
    text = re.sub(r"(https?://[^\s?#]+)[?#]\S+", r"\1", text)
    text = re.sub(r"(?i)\b((?:bearer|basic)\s+)[\w./+=-]+", r"\1[redacted]", text)
    text = re.sub(r"(?i)\bsk-[a-z0-9_-]{12,}", "[redacted]", text)
    text = re.sub(r"(?i)([\x22\x27]?[\w-]*(?:token|password|secret|api[_-]?key|cookie|authorization)[\w-]*"
                  r"[\x22\x27]?\s*[=:]\s*)(?:[\x22][^\x22]*[\x22]|[\x27][^\x27]*[\x27]|[^\s,;]+)",
                  r"\1[redacted]", text)
    return text



_CONVERSATION_ID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_TIME = rb"\d{4}-\d{2}-\d{2}T[0-9:.]+(?:Z|[+-]\d\d:\d\d)"
_TERMINAL_HEADER = re.compile(rb"Created At: " + _TIME + rb"\r?\nCompleted At: " + _TIME +
                              rb"\r?\nCommand exited with code (-?\d{1,5})\.(?:\r?\n|$)")


def _managed_exit(conversation, index):
    """Read only the AGY-generated completion header for this exact native step."""
    if not isinstance(conversation, str) or not _CONVERSATION_ID.fullmatch(conversation):
        return None
    if type(index) is not int or index < 0:
        return None
    root = Path.home().resolve() / ".gemini" / "antigravity-cli" / "brain"
    path = root / conversation / ".system_generated" / "steps" / str(index) / "output.txt"
    try:
        if path.resolve(strict=True) != path:
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            header = _TERMINAL_HEADER.match(handle.read(512))
            return int(header[1]) if header else None
    except (OSError, RuntimeError):
        return None


def _tool_record(step, allowed, conversation=None):
    info = step.get("tool_info") or {}
    name = step.get("tool_name") or info.get("name")
    record = {"name": name, "ok": not bool(info.get("error"))}
    sid = step.get("conversation_id") or conversation
    index = step.get("step_index")
    if isinstance(sid, str) and len(sid) <= 128:
        record["conversation_id"] = sid
    if type(index) is int and index >= 0:
        record["step_index"] = index
    call_id = step.get("tool_call_id") or info.get("tool_call_id")
    if isinstance(call_id, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", call_id):
        record["tool_call_id"] = call_id
    params = info.get("parameters") or {}
    command = params.get("CommandLine") or params.get("command")
    if not isinstance(command, str):
        return record
    if info.get("error"):
        record["tool_error"] = True
    # DONE means that the terminal tool returned. Its child command may have
    # failed. Never parse stdout or follow a path supplied in tool output.
    code = info.get("exit_code", step.get("exit_code"))
    if type(code) is not int:
        code = _managed_exit(sid, index) if not conversation or sid == conversation else None
    record["exit_code"] = code
    record["ok"] = record["ok"] and code == 0
    record["command_sha256"] = hashlib.sha256(command.encode("utf-8")).hexdigest()
    try:
        args = shlex.split(command)
    except ValueError:
        args = []
    version_query = len(args) == 2 and args[1] == "--version"
    if command in allowed or version_query:
        record["command"] = _public_text(command)[:1600]
    else:
        # Unexpected shell arguments can contain a prompt, local data, or credentials.
        record["command"] = _public_text(args[0] if args else "(shell)")[:200] + " […]"
    if version_query:
        version = re.search(r"\bv?\d+(?:\.\d+){1,3}(?:[-+][\w.-]+)?\b",
                            str(info.get("output", "")))
        if version:
            record["version_output"] = version.group()
    return record


def _finished_tool(report, step, allowed):
    if (step.get("conversation_id") and report.get("conversation_id")
            and step["conversation_id"] != report["conversation_id"]):
        return
    item = _tool_record(step, allowed, report.get("conversation_id"))
    if item.get("conversation_id"):
        for i, previous in enumerate(report["tools"]):
            if previous.get("conversation_id") != item["conversation_id"]:
                continue
            if any(k in item and previous.get(k) == item[k] for k in ("step_index", "tool_call_id")):
                # A repeated DONE notification can arrive before or after AGY
                # finishes publishing the terminal receipt. Keep established evidence.
                if previous.get("exit_code") is None or item.get("exit_code") is not None:
                    report["tools"][i] = item
                return
    report["tools"].append(item)


def _refresh_exits(report):
    # AGY may flush the step's on-disk output slightly later than its DONE event.
    for item in report["tools"]:
        if (item.get("name") != "run_command" or "exit_code" not in item
                or item["exit_code"] is not None or item.get("tool_error")):
            continue
        code = _managed_exit(item.get("conversation_id"), item.get("step_index"))
        if code is not None:
            item.update(exit_code=code, ok=code == 0)


def _read_events(output, allowed):
    receipt = {"conversation_id": None, "status": "INCOMPLETE", "tools": []}
    result = {}
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("event") == "init":
            receipt["conversation_id"] = event.get("conversation_id") or (event.get("init") or {}).get("conversation_id")
        elif event.get("event") == "step_update":
            step = event.get("step_update") or {}
            if step.get("step_type") == "tool" and step.get("state") == "DONE":
                _finished_tool(receipt, step, allowed)
        elif event.get("event") == "result":
            result = event.get("result") or {}
            receipt["conversation_id"] = result.get("conversation_id") or receipt["conversation_id"]
            receipt["status"] = result.get("status", "INCOMPLETE")
    _refresh_exits(receipt)
    return result, receipt


def _write_receipt(target, value):
    if target is None:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix="." + path.name + ".", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _stop_group(process):
    # Submissions deliberately have their own process group and survive an
    # interrupted dispatch turn. Only stop AGY and members of its group.
    if os.name == "nt":
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        except (OSError, ValueError):
            process.terminate()
        try:
            process.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            process.kill()
    else:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            if sig == signal.SIGTERM:
                try:
                    process.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    pass
    process.wait(timeout=3)


def _load_json(path):
    if path is None:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _capture(process, deadline, report, receipt, commands, requested_id):
    events = queue.Queue()
    stderr = bytearray()

    def read_stdout():
        try:
            with process.stdout as pipe:
                for line in pipe:
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if isinstance(event, dict) and (event.get("event") in ("init", "result") or
                            (event.get("event") == "step_update" and
                             (event.get("step_update") or {}).get("step_type") == "tool" and
                             (event.get("step_update") or {}).get("state") == "DONE")):
                        events.put(event)
        finally:
            events.put(None)

    def read_stderr():
        try:
            with process.stderr as pipe:
                while True:
                    chunk = pipe.readline(4096)
                    if not chunk:
                        break
                    line = chunk if isinstance(chunk, str) else chunk.decode("utf-8", errors="replace")
                    stderr.extend(line.encode("utf-8"))
                    del stderr[:-8192]
                    # Some CLI builds start a new conversation themselves after
                    # this warning. Checkpoint its ID as soon as init arrives.
                    if (requested_id and requested_id in line and re.search(r"(?i)\bwarn(?:ing)?\s*:", line)
                            and _lost_session(line, requested_id)):
                        events.put({"event": "missing_warning"})
        finally:
            events.put(None)

    threading.Thread(target=read_stdout, daemon=True).start()
    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()
    result, closed, missing_warning = {}, 0, False
    while closed < 2:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired("agy", 0)
        try:
            event = events.get(timeout=remaining)
        except queue.Empty:
            raise subprocess.TimeoutExpired("agy", 0) from None
        if event is None:
            closed += 1
            continue
        if event["event"] == "missing_warning":
            missing_warning = True
        elif event["event"] == "init":
            ident = event.get("conversation_id") or (event.get("init") or {}).get("conversation_id")
            if ident:
                report["conversation_id"] = ident
        elif event["event"] == "step_update":
            _finished_tool(report, event["step_update"], commands)
        else:
            result = event.get("result") or {}
            report["conversation_id"] = result.get("conversation_id") or report["conversation_id"]
        if (missing_warning and not report.get("lost_conversation_id") and report.get("conversation_id")
                and report["conversation_id"] != requested_id):
            report.update(lost_conversation_id=requested_id, recovery_mode="cli_replay")
        _write_receipt(receipt, report)
    process.wait(timeout=max(0, deadline-time.monotonic()))
    reader.join(timeout=min(1, max(0, deadline-time.monotonic())))
    _refresh_exits(report)
    return result, stderr.decode("utf-8", errors="replace"), missing_warning


def _lost_session(detail, session_id):
    """Match a missing *conversation*, never an unrelated endpoint or resource 404."""
    if not session_id:
        return False
    msg = str(detail)
    if re.search(r'(?i)\b(?:401|403|429|5\d\d)\b|unauthori[sz]ed|unauthenticated|'
                 r'permission denied|access denied|deadline exceeded|timed? out|connection (?:reset|refused|failed)|'
                 r'(?:network|transport) (?:error|unavailable)|(?:permission|authorization|authentication|login) required|'
                 r'权限不足|未登录|网络错误', msg):
        return False
    key = re.escape(str(session_id))
    entity = r'(?:conversation|session|trajectory)'
    ident = rf"(?:\s+(?:with\s+(?:the\s+)?)?(?:ID|UUID)[:=]?|[:=])?\s*[\x22\x27\x60]?{key}[\x22\x27\x60]?"
    failure = r'(?:not[ _]found|does not exist|no longer exists|(?:was |is |has been )?deleted)'
    end = r"(?=\s*(?:$|[.,;!}\]\)\x22\x27]|\n))"
    return bool(re.search(rf'(?i)\b{entity}(?:{ident})?\s*[:=-]?\s*(?:was |is )?{failure}\b|'
                          rf'\b(?:unknown|no such) {entity}(?:{ident})?{end}|'
                          rf'\b(?:could not find|cannot find) (?:the )?{entity}(?:{ident})?{end}|'
                          rf'\bno {entity} found(?: for{ident})?{end}|'
                          rf'(?:会话|对话)(?:\s*{key})?\s*(?:不存在|未找到|已删除)', msg))


def _run_agy(prompt, cwd, *, model=None, effort=None, allowed=(), timeout=420, receipt=None,
             conversation=None, schema=None, attached=False, lease_fd=None, dependency_paths=None):
    """Checkpoint the selected session. Replay only a confirmed missing ID once."""
    commands = tuple(allowed)
    if timeout <= 0:
        raise ValueError("AGY 超时时间必须大于零。")
    target = Path(receipt) if receipt is not None else None
    answer_path = target.with_suffix(".answer.json") if target else None
    inputs = [str(Path(cwd).resolve()), prompt, commands, conversation, schema]
    if dependency_paths:
        inputs.append(dependency_paths)
    signature = hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    previous = _load_json(target)
    if signature != previous.get("request_sha256"):
        previous = {}
    if previous.get("status") == "SUCCESS" and (not commands or attached):
        saved = _load_json(answer_path)
        if (previous.get("model") == model and previous.get("effort") == effort and
                saved.get("request_sha256") == signature and isinstance(saved.get("answer"), str)):
            return saved["answer"]

    lost_id = previous.get("lost_conversation_id")
    history = list(previous.get("tools", [])) if previous.get("status") != "SUCCESS" else []
    if lost_id:
        # A caller can still supply the original ID after a coordinator restart.
        # Rejoin the replacement; never recreate it again on this same receipt.
        conversation = previous.get("conversation_id")
        if not conversation or conversation == lost_id:
            raise RuntimeError("AGY 已尝试重建遗失的会话，但没有取得新的会话 ID。请查看该阶段回执。")
    elif previous.get("status") not in ("SUCCESS", "SESSION_MISMATCH") and not conversation:
        conversation = previous.get("conversation_id")

    while True:
        consumed = {t.get("command_sha256") for t in history if t.get("ok") and t.get("command_sha256")}
        pending = tuple(cmd for cmd in commands if hashlib.sha256(cmd.encode()).hexdigest() not in consumed)
        instruction = prompt
        if len(pending) != len(commands):
            # Match the longest complete command first. One work order's textual
            # command can be a prefix of another (for example worker IDs a, a2).
            pattern = "|".join(re.escape(cmd) for cmd in sorted(set(commands), key=len, reverse=True))
            instruction = re.sub(pattern, lambda m: m[0] if m[0] in pending else "[该命令已有成功回执，跳过]",
                                 instruction)
            instruction += "\n请沿用已完成的工具调用；只需执行剩余授权命令。"
        report = {"conversation_id": conversation, "status": "STARTING", "tools": list(history),
                  "request_sha256": signature, "model": model, "effort": effort, "recorder_pid": os.getpid()}
        if lost_id:
            report.update(lost_conversation_id=lost_id, recovery_mode=previous.get("recovery_mode", "replay"))
        try:
            return _agy_attempt(instruction, cwd, pending, model, effort, timeout, conversation,
                                schema, target, answer_path, signature, report, lease_fd, dependency_paths)
        except RuntimeError:
            if (lost_id or report.get("lost_conversation_id") or not conversation or report.get("status") == "SESSION_MISMATCH"
                    or not _lost_session(report.get("diagnostic", ""), conversation)):
                raise
            # The run document has the task inputs. A bounded fresh turn gets
            # that same prompt, with already-receipted side effects removed.
            lost_id, conversation = conversation, None
            history = list(report.get("tools", []))


@contextmanager
def _agy_invocation(argv, prompt, json_options):
    direct = list(argv)
    for flag, value in json_options.items():
        direct.extend([flag, value])
    direct.extend(["-p", prompt])
    # CreateProcessW counts UTF-16 code units, including the terminating NUL.
    if os.name != "nt" or len(subprocess.list2cmdline(direct).encode("utf-16-le")) // 2 < 32767:
        yield direct, subprocess.DEVNULL
        return

    with tempfile.TemporaryDirectory(prefix="agy-input-") as directory:
        streamed = [*argv, "--input-format", "stream-json"]
        for flag, value in json_options.items():
            path = Path(directory) / (flag[2:] + ".json")
            path.write_text(value, encoding="utf-8")
            streamed.extend([flag, str(path)])
        event = {"event": "user", "message": {"content": prompt}}
        with tempfile.TemporaryFile(mode="w+b", dir=directory) as source:
            source.write(json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n")
            source.seek(0)
            yield streamed, source


def _agy_attempt(prompt, cwd, commands, model, effort, timeout, conversation, schema,
                 target, answer_path, signature, report, lease_fd, dependency_paths=None):
    argv = [_executable(), "--output-format", "stream-json", "--print-timeout", f"{timeout}s"]
    if model:
        argv.extend(["--model", model])
    if effort:
        argv.extend(["--effort", effort])
    if conversation:
        argv.extend(["--conversation", conversation])
    json_options = {}
    if schema:
        json_options["--json-schema"] = json.dumps(schema, ensure_ascii=False)
    if commands:
        settings = {"permissions": {"allow": [f"command({cmd})" for cmd in commands]}}
        json_options["--settings"] = json.dumps(settings, ensure_ascii=False)
    _write_receipt(target, report)
    from peers import start_cli
    with _agy_invocation(argv, prompt, json_options) as (command, source):
        try:
            process, guard_write = start_cli(command, cwd, source, timeout, lease_fd,
                                             dependency_paths=dependency_paths)
        except OSError as exc:
            report.update(status="ERROR", diagnostic=_public_text(exc))
            _write_receipt(target, report)
            raise
        try:
            result, stderr, missing_warning = _capture(process, time.monotonic()+timeout, report, target, commands,
                                                       conversation)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            _stop_group(process)
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            report.update(status="TIMEOUT" if timed_out else "INTERRUPTED", exit_code=process.returncode)
            _write_receipt(target, report)
            if timed_out:
                raise TimeoutError(f"AGY 在 {timeout} 秒内没有完成。") from exc
            raise
        finally:
            if guard_write is not None:
                os.close(guard_write)
    report.update(exit_code=process.returncode, status=result.get("status", "INCOMPLETE"))
    response = result.get("structured_output", result.get("response")) if schema else result.get("response")
    if schema and isinstance(response, (dict, list)):
        response = json.dumps(response, ensure_ascii=False)
    automatic = report.get("recovery_mode") == "cli_replay" and report.get("lost_conversation_id") == conversation
    if conversation and report["status"] == "SUCCESS" and (
            (conversation != report["conversation_id"] and not automatic)
            or (missing_warning and report["conversation_id"] == conversation)):
        report["status"] = "SESSION_MISMATCH"
        if missing_warning and report["conversation_id"] == conversation and not report.get("lost_conversation_id"):
            report.update(lost_conversation_id=conversation, recovery_mode="cli_replay", conversation_id=None)
    if report.get("lost_conversation_id") and report["status"] == "SUCCESS" and (
            not report["conversation_id"] or report["conversation_id"] == report["lost_conversation_id"]):
        report["status"] = "SESSION_MISMATCH"
    complete = (report["status"] == "SUCCESS" and not process.returncode and
                isinstance(response, str) and bool(response.strip()))
    if not complete:
        if report["status"] == "SUCCESS":
            report["status"] = "ERROR"
        report["diagnostic"] = _public_text(result.get("error") or stderr.strip() or "没有收到完整的 AGY 结果。")[-1800:]
        _write_receipt(target, report)
        raise RuntimeError(f"AGY {report['status']} (exit {process.returncode}): " + report["diagnostic"])
    _write_receipt(answer_path, {"request_sha256": signature, "answer": response})
    _write_receipt(target, report)
    return response



def _checkpoint_worker(params):
    # This recorder owns AGY and survives the loss of its coordinator. A
    # replacement coordinator can join it without querying the model.
    from runtime_lock import claim, release
    path = Path(params["receipt"])
    with path.with_suffix(".agy-lock").open("a") as lock:
        try:
            claim(lock, False)
            attached = False
        except BlockingIOError:
            claim(lock)
            attached = True
        try:
            _run_agy(**params, attached=attached, lease_fd=lock.fileno())
        except (OSError, RuntimeError, ValueError) as exc:
            report = _load_json(path)
            if report.get("status") not in ("ERROR", "INCOMPLETE", "TIMEOUT", "SESSION_MISMATCH"):
                report.update(status="ERROR")
            report.setdefault("diagnostic", _public_text(exc)[-1800:])
            _write_receipt(path, report)
            return 1
        finally:
            release(lock)
    return 0


def run_agy(prompt, cwd, *, model=None, effort=None, allowed=(), timeout=420, receipt=None,
            conversation=None, schema=None, dependency_paths=None, readonly_tmp=None):
    params = dict(prompt=prompt, cwd=str(Path(cwd).resolve()), model=model, effort=effort,
                  allowed=list(allowed), timeout=timeout, conversation=conversation, schema=schema)
    if dependency_paths:
        params["dependency_paths"] = dependency_paths
    if receipt is None:
        return _run_agy(**params)
    target = Path(receipt).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    params["receipt"] = str(target)
    flags = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | NO_WINDOW} if os.name == "nt"
             else {"start_new_session": True})
    if readonly_tmp is not None:
        from operations import readonly_environment
        flags["env"] = readonly_environment(readonly_tmp)
    helper = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "--record"],
                              stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              **flags)
    try:
        helper.communicate(json.dumps(params, ensure_ascii=False).encode("utf-8"))
    except KeyboardInterrupt:
        # An explicit stop interrupts the recorder gracefully; if the coordinator
        # itself is killed, the recorder instead finishes the already submitted turn.
        helper.terminate()
        helper.wait(timeout=5)
        raise
    report = _load_json(target)
    if helper.returncode or report.get("status") != "SUCCESS":
        detail = report.get("diagnostic") or "AGY 记录进程意外退出，请恢复运行。"
        if report.get("status") == "TIMEOUT":
            raise TimeoutError(detail)
        raise RuntimeError(f"AGY {report.get('status', 'INCOMPLETE')} (exit {helper.returncode}): {detail}")
    saved = _load_json(target.with_suffix(".answer.json"))
    if saved.get("request_sha256") != report.get("request_sha256") or not isinstance(saved.get("answer"), str):
        raise RuntimeError("AGY 成功回执缺少对应答复，请恢复运行。")
    return saved["answer"]


if __name__ == "__main__" and sys.argv[1:] == ["--record"]:
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(_checkpoint_worker(json.loads(sys.stdin.buffer.read().decode("utf-8"))))
