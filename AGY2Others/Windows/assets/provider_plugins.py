"""Opt-in local CLI adapters. The executable reads one JSON request on stdin."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def load_providers(path):
    if path is None:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("适配器配置必须是名称到命令参数数组的对象")
    for name, argv in data.items():
        if (not re.fullmatch(r"[a-z][a-z0-9_-]{0,30}", name) or name in ("agy", "codex", "qoder")
                or not isinstance(argv, list) or not argv or not all(isinstance(v, str) and v for v in argv)):
            raise ValueError(f"无效的适配器配置 {name!r}")
        exe = shutil.which(argv[0])
        if not exe:
            raise ValueError(f"找不到适配器 {name} 的可执行文件")
        argv[0] = str(Path(exe).absolute())
    return data


def is_registered(peer, options):
    argv = options.get("adapter")
    return bool(peer not in ("agy", "codex", "qoder") and isinstance(argv, list) and argv
                and all(isinstance(v, str) and v for v in argv) and os.path.isabs(argv[0]))


def run_registered(peer, prompt, cwd, *, model, effort, write, timeout, options, session_file=None,
                   lease_fd=None, diagnostic_file=None):
    """An adapter can return an opaque session_id for use on subsequent attempts."""
    from peers import PeerError, _atomic, _stop, failure_category, safe_detail, start_cli

    if not is_registered(peer, options):
        raise ValueError(f"未注册执行方 {peer}")
    request = {"prompt": prompt, "workspace": str(cwd), "write": write, "model": model, "effort": effort}
    path = Path(session_file) if session_file else None
    state = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
    prior = state.get("session_id")
    if prior:
        request["session_id"] = prior
    state.update(peer=peer, mode="resume_requested" if prior else ("replay" if state else "new"),
                 attempt=state.get("attempt", 0) + 1)
    if path:
        _atomic(path, state)
    proc, owner = start_cli(options["adapter"], cwd, subprocess.PIPE, timeout, lease_fd,
                            dependency_paths=options.get("dependency_paths"))
    try:
        try:
            stdout, stderr = proc.communicate(json.dumps(request, ensure_ascii=False), timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
            _stop(proc)
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise PeerError("timeout") from None
    finally:
        if owner is not None:
            os.close(owner)

    def fail(message):
        category = failure_category(message)
        if diagnostic_file:
            _atomic(Path(diagnostic_file), {"category": category, "exit_code": proc.returncode,
                                         "mode":state["mode"], "message":safe_detail(message)})
        if prior and category == "session_missing" and path:
            state.update(session_id=None, missing_id=prior)
            _atomic(path, state)
        raise PeerError(category)

    try:
        payload = json.loads(stdout)
    except ValueError:
        fail(stderr or "适配器未返回有效 JSON")
    if not isinstance(payload, dict):
        fail("适配器返回的结果应为 JSON 对象")
    if proc.returncode or payload.get("error"):
        fail(payload.get("error") or stderr or f"适配器退出码 {proc.returncode}")
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        fail("适配器未返回有效 answer")
    ident = payload.get("session_id")
    if ident is not None and (not isinstance(ident, str) or not ident.isprintable() or len(ident)>512):
        fail("适配器报告的 session_id 无效")
    if path:
        state.update(session_id=ident or prior, resume_confirmed=bool(prior and prior == ident))
        _atomic(path,state)
    return answer
