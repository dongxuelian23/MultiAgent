"""Submit durable peer jobs and reattach to native CLI conversations."""

import argparse
from contextlib import contextmanager, ExitStack
import threading

from gravity import terminal_command
from runtime_lock import claim, exclusive
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from peers import FAILURE_MESSAGES, failure_category


SCRIPT = Path(__file__).resolve()


def _job_dir(directory, name):
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("派工名称必须是单独的目录名。")
    root = Path(directory).resolve()
    job = root / name
    if job.is_symlink():
        raise ValueError("派工目录不能是符号链接。")
    return job


@contextmanager
def _submission_gate(job):
    if os.name == "nt":
        with (job / ".submission.lock").open("a") as lock, exclusive(lock):
            yield
    else:
        yield


def _command(job):
    argv = [sys.executable, "-B", str(SCRIPT), str(job)]
    if os.name == "nt":
        # Previously submitted jobs must retain the command bound to their receipts.
        legacy = subprocess.list2cmdline(argv)
        for name in ("submit-receipt.json", "launch-plan.json"):
            try:
                record = _read(job / name)
            except FileNotFoundError:
                continue
            if isinstance(record, dict):
                commands = record.get("commands")
                if (_valid_submission(record, job.name, legacy)
                        or record.get("command_sha256") == _sha(legacy)
                        or (isinstance(commands, list) and legacy in commands)):
                    return legacy
        argv[1:1] = ["-X", "utf8"]
    return terminal_command(argv)


def command_for(directory, name):
    return _command(_job_dir(directory, name))


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path, text):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(text)
        # Ordinary Windows readers (including --status) briefly deny rename.
        # Keep the same complete temp file and retry only sharing/access errors.
        deadline = time.monotonic() + 1
        while True:
            try:
                os.replace(temporary, path)
                break
            except OSError as error:
                if (os.name != "nt" or error.winerror not in (5, 32, 33)
                        or time.monotonic() >= deadline):
                    raise
                time.sleep(.02)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def _state(job, status, **details):
    _save(job / "state.json", json.dumps({"status": status, **details}, ensure_ascii=False))


@contextmanager
def _locked(job, blocking=True):
    with (job / ".lock").open("a") as lock, exclusive(lock, blocking):
        yield


def _answer(job, state):
    if state.get("status") == "ERROR":
        category = state.get("error")
        if category not in FAILURE_MESSAGES:
            category = "provider"
        suffix = f"诊断文件 {job / state['diagnostic']}" if state.get('diagnostic') else ''
        raise RuntimeError(f"[{category}] {FAILURE_MESSAGES[category]}{suffix}")
    if state.get("status") != "SUCCESS":
        raise RuntimeError("下游 CLI 尚无成功回执。")
    answer = (job / "answer.txt").read_bytes().decode("utf-8")
    if os.name == "nt" and "answer_format" not in state and _sha(answer) != state.get("answer_sha256"):
        # Older Windows workers translated every LF to CRLF after hashing the answer.
        answer = answer.replace("\r\n", "\n")
    if not answer.strip() or _sha(answer) != state.get("answer_sha256"):
        raise RuntimeError("下游 CLI 的回复为空或已改变。")
    return answer


def prepare(directory: Path, name: str, peer: str, prompt: str, workspace: Path, options: dict) -> str:
    workspace = Path(workspace).resolve()
    if peer not in {"codex", "qoder"}:
        from provider_plugins import is_registered
        if not options.get('adapter') or not is_registered(peer, options):
            raise ValueError(f'未注册的执行方 {peer}')
    if not prompt.strip() or not workspace.is_dir():
        raise ValueError("请提供有效的提示词和工作目录。")
    job = _job_dir(directory, name)
    job.mkdir(mode=0o700, parents=True, exist_ok=True)
    spec = {"peer": peer, "prompt": prompt, "workspace": str(workspace), "model": options.get("model"),
            "effort": options.get("effort"), "timeout": options.get("timeout", 300)}
    for field in ("write", "retries", "adapter", "dependency_paths"):
        if field in options:
            spec[field] = options[field]
    if type(spec["timeout"]) not in (float, int) or not 0 < spec["timeout"] < float("inf"):
        raise ValueError("timeout 必须为正数")
    if type(spec.get("retries", 1)) is not int or not 0 <= spec.get("retries", 1) <= 10:
        raise ValueError("retries 取值为 0 到 10")
    state_path = job / "state.json"
    spec_path = job / "job.json"
    try:
        with _submission_gate(job), _locked(job, blocking=False):
            state = _read(state_path) if state_path.exists() else {}
            old = _read(spec_path) if spec_path.exists() else {}
            key = lambda x: (x.get("peer"), x.get("workspace"), x.get("prompt"), bool(x.get("write")),
                             x.get("adapter"), x.get("dependency_paths"))
            if state.get("status") == "SUCCESS":
                # Timeout and retry changes are operational and do not invalidate a finished answer.
                if key(old) != key(spec):
                    raise ValueError("同名任务的内容已经变化，请给新任务独立命名。")
                _answer(job, state)
            else:
                if old and key(old) != key(spec) and (job / "session.json").exists():
                    (job / "session.json").replace(job / "previous-session.json")
                _save(spec_path, json.dumps(spec, ensure_ascii=False, indent=2))
                _state(job, "READY")
    except BlockingIOError:
        # The detached worker or its still-running CLI holds the same OS lock.
        # Join a live attempt even when a resumed run supplies new timeout/model preferences.
        old = _read(spec_path)
        if (old["peer"], old["workspace"], old["prompt"], old.get("write",False), old.get("adapter")) != (
                peer, str(workspace), prompt, spec.get("write",False), spec.get("adapter")):
            raise RuntimeError("仍在执行的工单与新的请求不一致。")
    return _command(job)


def running(directory, name):
    job = _job_dir(directory, name)
    state_path = job / "state.json"
    if not state_path.is_file():
        return False
    with _submission_gate(job):
        if _read(state_path).get("status") != "RUNNING":
            return False
        try:
            with _locked(job, blocking=False):
                return False
        except BlockingIOError:
            return True


def _continuation_proof(spec, trace):
    return _sha(json.dumps([spec, trace], sort_keys=True, ensure_ascii=False))


def restart_confirmed(directory, name, peer, prompt, workspace, options, transport, receipt):
    """Restart a lost worker using the original, unchanged dispatch authorization."""
    job = _job_dir(directory, name)
    command = _command(job)
    try:
        with _submission_gate(job), _locked(job, blocking=False):
            state = _read(job / "state.json")
            if state.get("status") not in ("RUNNING", "READY"):
                return False
            spec = _read(job / "job.json")
            expected = dict(peer=peer, prompt=prompt, workspace=str(Path(workspace).resolve()),
                            write=bool(options.get("write")), model=options.get("model"),
                            effort=options.get("effort"), adapter=options.get("adapter"),
                            timeout=options.get("timeout"), retries=options.get("retries"),
                            dependency_paths=options.get("dependency_paths"))
            if any(spec.get(k, False if k == "write" else None) != v for k, v in expected.items()):
                return False
            trace = _read(receipt)
            if not _valid_submission(trace, name, command) or trace.get("transport", "agy") != transport:
                return False
            proof = _continuation_proof(spec, trace)
            if state["status"] == "READY" and state.get("continuation") != proof:
                return False
            _state(job, "READY", continuation=proof)
    except (BlockingIOError, FileNotFoundError, ValueError):
        return False
    # After a coordinator crash on either side of this call, the next one
    # sees either a receipt-bound READY continuation, a leased RUNNING job, or its result.
    _submit(job)
    return True


def invalidate(directory, name):
    """Re-arm on the next prepare when a previously successful reply has an invalid shape."""
    job = _job_dir(directory, name)
    with _locked(job):
        state = _read(job / "state.json")
        if state.get("status") == "SUCCESS":
            _state(job, "INVALID")


def _fail(job, error, diagnostic=None):
    category = failure_category(error)
    _state(job, "ERROR", error=category, message=FAILURE_MESSAGES[category], diagnostic=diagnostic)


def _work_locked(job, lock, on_started=None):
    from peers import PeerError, run_peer

    state = _read(job / "state.json")
    if state.get("status") != "RUNNING":
        raise RuntimeError("工单尚未提交。")
    if state.get("local_launch") == _sha(_command(job)):
        _confirm_local(job)
    _state(job, "RUNNING", worker_pid=os.getpid())
    if on_started is not None:
        on_started()
    spec = _read(job / "job.json")
    session = job / "session.json"
    retries = spec.get("retries", 1)
    replayed_missing = False
    while True:
        prior = _read(session) if session.exists() else {}
        diagnostic = job / ("diagnostic-" + str(prior.get("attempt", 0) + 1) + ".json")
        options = dict(model=spec["model"], effort=spec["effort"], timeout=spec["timeout"],
                       write=spec.get("write", False), session_file=session)
        try:
            if spec["peer"] in ("codex", "qoder"):
                answer = run_peer(spec["peer"], spec["prompt"], Path(spec["workspace"]),
                                  diagnostic_file=diagnostic, lease_fd=lock.fileno(),
                                  dependency_paths=spec.get("dependency_paths"), **options)
            else:
                from provider_plugins import run_registered
                answer = run_registered(spec["peer"], spec["prompt"], Path(spec["workspace"]), options=spec,
                                        lease_fd=lock.fileno(), diagnostic_file=diagnostic, **options)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("empty response")
            _save(job / "answer.txt", answer)
            _state(job, "SUCCESS", answer_format="utf8", answer_sha256=_sha(answer))
            return 0
        except (Exception, KeyboardInterrupt) as error:
            category = failure_category(error)
            if isinstance(error, PeerError) and category == "session_missing" and not replayed_missing:
                replayed_missing = True
                continue
            if isinstance(error, PeerError) and category in ("provider", "timeout") and retries:
                retries -= 1
                continue
            _fail(job, error, diagnostic.name if diagnostic.exists() else None)
            return 1


def _work(job, lock_fd):
    with os.fdopen(lock_fd, "a") as lock:
        if not os.path.samestat(os.fstat(lock.fileno()), (job / ".lock").stat()):
            raise RuntimeError("派工锁与工单不一致。")
        claim(lock, False)
        return _work_locked(job, lock)


def _win_worker(job):
    # Windows byte-range locks belong to the acquiring process, not a shared
    # inherited file description. The launcher waits only for this handshake.
    with (job / ".lock").open("a") as lock, exclusive(lock):
        from runtime_lock import contain_windows_worker
        contain_windows_worker()
        def acknowledge():
            try:
                os.write(sys.stdout.fileno(), b"STARTED\n")
            except BrokenPipeError:
                # An interrupted launcher can recover the proof already on disk.
                pass
            finally:
                sys.stdout.close()
        return _work_locked(job, lock, on_started=acknowledge)


def _worker_environment(job):
    if _read(job / "job.json").get("write"):
        return None
    from operations import readonly_environment
    return readonly_environment(job / "tmp")


def _win_submit(job, launch):
    with _submission_gate(job):
        try:
            with _locked(job, blocking=False):
                state = _read(job / "state.json")
                if state["status"] == "SUCCESS":
                    return "工单已完成。"
                if state["status"] == "ERROR":
                    _answer(job, state)
                if state["status"] != "READY":
                    raise RuntimeError("工单未就绪，请恢复任务。")
                _state(job, "RUNNING", **launch)
        except BlockingIOError:
            return "工单已在处理。"
        process = subprocess.Popen([sys.executable, "-B", str(SCRIPT), str(job), "--windows-worker"],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
                    env=_worker_environment(job))
        ack = []
        reader = threading.Thread(target=lambda: ack.append(process.stdout.readline()), daemon=True)
        reader.start()
        reader.join(10)
        if not ack or ack[0].strip() != b"STARTED":
            process.kill()
            process.wait()
            process.stdout.close()
            raise RuntimeError("工作进程未确认启动。")
        process.stdout.close()
        threading.Thread(target=process.wait, daemon=True).start()
    return "工单已提交。"


def _submit(job, *, local=False):
    launch = {"local_launch": _sha(_command(job))} if local else {}
    if os.name == "nt":
        return _win_submit(job, launch)
    # Closing the launcher descriptor leaves the lock with the child. Neither
    # process explicitly unlocks it; the kernel releases it after both close.
    with (job / ".lock").open("a") as lock:
        try:
            claim(lock, False)
        except BlockingIOError:
            return "工单已在处理。"
        state = _read(job / "state.json")
        if state.get("status") == "SUCCESS":
            return "工单已完成。"
        if state.get("status") == "ERROR":
            _answer(job, state)
        if state.get("status") != "READY":
            raise RuntimeError("上次派工已中断或失效，请恢复任务后重新提交。")
        _state(job, "RUNNING", **launch)
        try:
            worker = subprocess.Popen(
                [sys.executable, "-B", str(SCRIPT), str(job), "--worker-fd", str(lock.fileno())],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True, pass_fds=(lock.fileno(),), env=_worker_environment(job),
            )
            threading.Thread(target=worker.wait, daemon=True).start()
        except OSError as error:
            _fail(job, error)
            _answer(job, _read(job / "state.json"))
    return "工单已提交。"


def wait_for_completion(directory, name, receipt=None):
    """Wait for a confirmed worker lease and recover a lost, receipted attempt once."""
    job = _job_dir(directory, name)
    for recover in (True, False):
        with ExitStack() as lease:
            # Windows hands the lease from the launcher to the detached child.
            # Sample it under the submission gate, then release that gate while
            # waiting so other coordinators can still observe a running job.
            with _submission_gate(job):
                try:
                    lease.enter_context(_locked(job, blocking=False))
                    busy = False
                except BlockingIOError:
                    busy = True
            if busy:
                lease.enter_context(_locked(job))
            state = _read(job / "state.json")
            if state.get("status") in {"SUCCESS", "ERROR"}:
                return state
            if state.get("status") != "RUNNING":
                raise RuntimeError("工单未提交或已失效，没有等待中的工作进程。")
            if not recover or not state.get("worker_pid"):
                raise RuntimeError("工作进程已退出但没有交付最终结果，请恢复任务以重试。")
            # Acquiring the lock proves the previous native process no longer owns the
            # job. Re-arm only this already-submitted attempt, retaining its session.
            prepared = {}
            if receipt is not None:
                trace = _read(receipt)
                if not _valid_submission(trace, name, _command(job)):
                    raise RuntimeError("无法在原派工回执中确认本工单，请恢复运行以核实。")
                prepared["continuation"] = _continuation_proof(_read(job / "job.json"), trace)
            _state(job, "READY", **prepared)
        _submit(job)


def dispatch_intent(transport, name, command):
    return {"transport": transport, "job": name, "command_sha256": _sha(command)}


def _confirm_local(job):
    # On Windows only the leased worker confirms. The POSIX launcher shares
    # its lock with the child and can also confirm the original launch immediately.
    trace = {**dispatch_intent("local", job.name, _command(job)), "status": "SUCCESS"}
    _save(job / "launch-plan.json", json.dumps(trace))
    return trace


def launch_local(directory, name, command, receipt):
    job = _job_dir(directory, name)
    if command != _command(job):
        raise ValueError("本地派工命令与任务不匹配。")
    journal = job / "launch-plan.json"
    intent = dispatch_intent("local", name, command)
    if journal.exists():
        prior = _read(journal)
        if not all(prior.get(key) == value for key, value in intent.items()):
            raise RuntimeError("本工单已有另一项派工记录。")
    elif _read(job / "state.json").get("status") == "READY":
        _save(journal, json.dumps(intent))
    else:
        raise RuntimeError("缺少可验证的原始本地派工记录。")
    ack = _submit(job, local=True)
    if os.name != "nt" and ack == "工单已提交。":
        trace = _confirm_local(job)
    else:
        trace = _read(journal)
    if not _valid_submission(trace, name, command):
        raise RuntimeError("未收到本地工作进程的启动确认，请续跑后核对。")
    _save(Path(receipt), json.dumps(trace))
    return ack


def execute_local(directory, name):
    job = _job_dir(directory, name)
    _submit(job)
    return result(directory, name)


def result(directory, name):
    job = _job_dir(directory, name)
    return _answer(job, wait_for_completion(directory, name))


def _valid_submission(trace, name, command):
    if not isinstance(trace, dict) or trace.get("status") != "SUCCESS":
        return False
    command_hash = _sha(command)
    if trace.get("transport") == "local":
        return trace.get("job") == name and trace.get("command_sha256") == command_hash
    if trace.get("transport", "agy") != "agy":
        return False
    events = trace.get("tools")
    return isinstance(events, list) and any(isinstance(tool, dict) and tool.get("command_sha256") == command_hash
                                           and tool.get("ok") is True for tool in events)


def verify(directory, name, command, receipt: Path) -> str:
    job = _job_dir(directory, name)
    if command != _command(job):
        raise RuntimeError("派工命令与任务不匹配。")
    with _locked(job):
        answer = _answer(job, _read(job / "state.json"))
        trace = _read(Path(receipt))
        if not _valid_submission(trace, name, command):
            raise RuntimeError("派工回执中缺少执行本工单命令的成功记录。")
        return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_directory", type=Path)
    parser.add_argument("--worker-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--windows-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        job = args.job_directory.resolve()
        if args.windows_worker and os.name == "nt":
            return _win_worker(job)
        if args.worker_fd is not None:
            # run_peer handles KeyboardInterrupt by stopping its CLI process group.
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            return _work(job, args.worker_fd)
        print(_submit(job), flush=True)
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
