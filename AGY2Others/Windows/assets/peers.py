"""Run an independent, non-interactive Codex or QoderCN session."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import signal
import select
import sys
import subprocess
import tempfile
import threading
import time
import uuid

from runtime_lock import NO_WINDOW


FAILURE_MESSAGES = {
    'auth': 'CLI 登录状态无效，请完成登录后再继续。',
    'quota': '服务报告额度不足或请求受限，请检查可用额度和重置时间。',
    'model_unavailable': '当前模型或推理强度不可用，请检查模型设置。',
    'timeout': '下游 CLI 调用超时。',
    'network': '无法连接模型服务，请检查网络或代理后恢复运行。',
    'permission': '下游 CLI 缺少执行这项操作所需的权限。',
    'session_missing': '该 CLI 已无法打开原会话。',
    'provider': '下游 CLI 启动失败或服务未返回有效结果。',
}


class PeerError(RuntimeError):
    """A shareable failure category without raw provider output or account details."""

    def __init__(self, category='provider'):
        self.category = category if category in FAILURE_MESSAGES else 'provider'
        super().__init__(f'[{self.category}] {FAILURE_MESSAGES[self.category]}')


def failure_category(*diagnostics):
    for item in diagnostics:
        if isinstance(item, PeerError) and item.category != 'provider':
            return item.category
        if isinstance(item, (TimeoutError, subprocess.TimeoutExpired)):
            return 'timeout'
        if isinstance(item, PermissionError):
            return 'permission'
    # Use diagnostics only for classification. Never return stderr, provider JSON or token values.
    detail = ' '.join(str(v) for v in diagnostics if v is not None and not isinstance(v, PeerError)).lower()
    detail = detail.replace('_', ' ').replace('-', ' ')
    if re.search(r'\beconnreset\b|\beconnrefused\b|socket connection was closed unexpectedly|'
                 r'connection reset by peer|\benotfound\b|tls handshake timeout', detail):
        return 'network'
    if re.search(r'error resuming session:\s*invalid session identifier|'
                 r'(session|thread|conversation|rollout).{0,65}(not found|does not exist|unknown|no longer exists)|'
                 r'(no|unknown|missing|could not find) (rollout|session|thread|conversation)|会话.{0,20}(不存在|未找到)', detail):
        return 'session_missing'
    if re.search(r'\b429\b|\b402\b|quota|rate limit|too many requests|usage limit|out of credits|'
                 r'insufficient (credits|balance|funds)|credit balance|payment required|额度|限流|余额不足|请求过于频繁', detail):
        return 'quota'
    if re.search(r'\b401\b|unauthenticated|unauthorized|not (logged|signed) in|not authenticated|'
                 r'authentication (required|failed)|login (required|expired)|log in|sign in|/login|'
                 r'(invalid|expired|revoked) (api key|token|credential)|token (has )?(expired|revoked)|'
                 r'未登录|重新登录|请.{0,4}登录|认证失败|登录已过期', detail):
        return 'auth'
    if re.search(r'model.{0,90}(not found|unavailable|not available|not supported|does not exist|'
                 r'not accessible|access denied)|unsupported (model|reasoning)|unknown model|invalid model|'
                 r'do not have access to (this |the )?model|reasoning effort.{0,70}(invalid|not supported)|'
                 r'模型.{0,30}(不可用|不存在|不支持|无权限)', detail):
        return 'model_unavailable'
    if re.search(r'\b408\b|\b504\b|timeout|timed out|deadline exceeded|超时', detail):
        return 'timeout'
    if re.search(r'\b403\b|forbidden|permission denied|access denied|insufficient permissions|'
                 r'operation not permitted|权限不足|无权限|拒绝访问', detail):
        return 'permission'
    return 'provider'


def _executable(peer):
    if peer == 'codex':
        variable = 'CODEX_BIN'
        candidates = ['codex', '/Applications/ChatGPT.app/Contents/Resources/'
                      'codex-cli/CodexCLI.app/Contents/MacOS/codex']
    elif peer == 'qoder':
        variable = 'QODER_BIN'
        candidates = ['qoderclicn', '~/.local/bin/qoderclicn',
                      '~/.qoder-cn/bin/qoderclicn/qoderclicn',
                      '~/.qodersec/bin/qoderclicn', 'qodercn']
    else:
        raise ValueError(f'未知 CLI：{peer}')

    override = os.environ.get(variable)
    for candidate in [override] if override else candidates:
        binary = shutil.which(os.path.expanduser(candidate))
        if binary:
            return str(Path(binary).resolve())
    raise PeerError()


def _atomic(path, data):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        temp = Path(out.name)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def safe_detail(message):
    """Redact common tokens, credentials, worktree paths and URL parameters."""
    text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', str(message))
    text = re.sub(r'(?i)(?:authorization|proxy-authorization|cookie|set-cookie)\s*[=:]\s*[^\n]+',
                  '[redacted header]', text)
    text = re.sub(r'(?i)\b(bearer|basic)\s+\S+', r'\1 [redacted]', text)
    text = re.sub(r'(?i)(\b[\w.-]*(?:token|secret|password|api[_-]?key|credential)[\w.-]*[\s"\x27]*[=:]\s*)'
                  r'(?:"[^"]*"|\x27[^\x27]*\x27|[^\s,;]+)', r'\1[redacted]', text)
    text = re.sub(r'(?i)(\b(?:api[ _-]?key|token|password|secret) (?:is|was|provided)[: ]+)\S+', r'\1[redacted]', text)
    text = re.sub(r'\b(?:sk-|gh[pousr]_|github_pat_|AKIA|AIza|eyJ)[A-Za-z0-9_./+=-]{8,}', '[redacted]', text)
    text = re.sub(r'(https?://)[^\s/@]+:[^\s/@]+@', r'\1[redacted]@', text)
    text = re.sub(r'(https?://[^\s?#]+)[?#][^\s]+', r'\1', text)
    text = re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}', '[email]', text)
    return text.replace(str(Path.home()), '~')[:1200]


def _session_id(value):
    try:
        parsed = uuid.UUID(str(value))
        return str(parsed)
    except (ValueError, TypeError, AttributeError):
        return None


@lru_cache(maxsize=8)
def _qoder_ephemeral_flag(executable):
    try:
        info = subprocess.run([executable, '--help'], stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=4, text=True, encoding='utf-8', errors='replace', creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return info.returncode == 0 and '--no-session-persistence' in info.stdout


@lru_cache(maxsize=8)
def _codex_has_mxc_preference(executable):
    try:
        result = subprocess.run([executable, "features", "list"], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=5, creationflags=NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and any(line.split()[:1] == ["prefer_mxc"]
                                          for line in result.stdout.splitlines())


def _command(peer, directory, model, effort, write, saved, session, resume):
    command = [_executable(peer)]
    if peer == 'codex':
        if os.name == 'nt' and _codex_has_mxc_preference(command[0]):
            command += ['-c', 'features.prefer_mxc=true']
        command += ['-a', 'never', 'exec', '--sandbox', 'workspace-write' if write else 'read-only',
                    '--cd', str(directory), '--json', '--skip-git-repo-check']
        if not saved:
            command += ['--ephemeral']
        if effort:
            command += ['-c', 'model_reasoning_effort=' + json.dumps(effort)]
        if model:
            command += ['--model', model]
        if resume:
            command += ['resume', session]
        return command + ['-']
    command += ['--cwd', str(directory), '--strict-mcp-config', '--mcp-config', '{"mcpServers":{}}',
                '--permission-mode', 'accept_edits' if write else 'dont_ask',
                '--tools', 'Read', 'Glob', 'Grep']
    if write:
        command += ['Write', 'Edit', 'Bash']
    if saved:
        command += ['--resume' if resume else '--session-id', session]
    elif _qoder_ephemeral_flag(command[0]):
        command += ['--no-session-persistence']
    else:
        # Older QoderCN builds lack ephemeral mode. A fresh UUID still isolates this call.
        command += ['--session-id', str(uuid.uuid4())]
    command += ['-p', '--output-format', 'json']
    if effort:
        command += ['--reasoning-effort', effort]
    if model:
        command += ['--model', model]
    return command


class _Output:
    def __init__(self, peer, on_id):
        self.peer, self.on_id = peer, on_id
        self.answer = self.error = self.parse_error = ''
        self.completed = False
        self.qoder_output = []
        self.invalid_line = ''

    def read(self, stream):
        try:
            with stream:
                for line in stream:
                    if self.peer == 'qoder':
                        self.qoder_output.append(line)
                    elif line.strip():
                        try:
                            event = json.loads(line)
                        except ValueError:
                            self.invalid_line = line[:1200]
                            raise
                        self.codex(event)
            if self.peer == 'qoder':
                raw = ''.join(self.qoder_output)
                try:
                    payload = json.loads(raw)
                except ValueError:
                    self.invalid_line = raw[:1200]
                    raise
                self.qoder(payload)
        except (AttributeError, ValueError, OSError, TypeError, RuntimeError) as exc:
            # Continue draining where possible. A malformed stream must not reach SUCCESS.
            self.parse_error = str(exc)

    def codex(self, event):
        kind = event.get('type')
        if kind == 'thread.started':
            self.on_id(event.get('thread_id'))
        elif kind == 'error':
            self.error = str(event.get('message') or event.get('error') or '')
        elif kind == 'turn.failed':
            self.error = str(event.get('error') or self.error)
            self.completed = False
        elif kind == 'item.completed':
            item = event.get('item') or {}
            if item.get('type') == 'agent_message':
                self.answer = item.get('text') or ''
        elif kind == 'turn.completed':
            self.completed = True

    def qoder(self, result):
        if (result.get('is_error') or result.get('error') or result.get('type') == 'error'
                or result.get('subtype') not in (None, 'success')):
            self.error = str(result.get('error') or result.get('errors') or result.get('result') or result.get('subtype'))
        elif result.get('type') in (None, 'result'):
            if result.get('session_id'):
                self.on_id(result['session_id'])
            self.answer = result.get('result')
            self.completed = True


def _stop(proc):
    if os.name == 'nt':
        # /T also stops compiler and test processes spawned by the CLI.
        subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'], capture_output=True, check=False,
                       creationflags=NO_WINDOW)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def _guard(parent_fd, timeout, command):
    """Hold the job lease and kill our CLI group if its Python worker is killed."""
    # This process is already the new process-group leader. Its child inherits
    # stdio, but never inherits the lease or the parent-liveness descriptor.
    process = subprocess.Popen(command)
    done_read, done_write = os.pipe()
    def notify():
        process.wait()
        try:
            os.write(done_write, b'1')
        except OSError:
            pass
    threading.Thread(target=notify, daemon=True).start()
    ready, _, _ = select.select([done_read, parent_fd], [], [], timeout + 2)
    if done_read in ready:
        return process.returncode if process.returncode >= 0 else 128 - process.returncode
    os.killpg(0, signal.SIGKILL)
    return 1


def start_cli(command, directory, stdin, timeout, lease_fd=None, *, dependency_paths=None):
    """Start a worker-owned CLI. Caller closes the liveness descriptor on completion."""
    flags = ({'start_new_session': True} if os.name != 'nt' else
             {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | NO_WINDOW})
    from operations import dependency_environment
    env = dependency_environment(dependency_paths)
    guard_read = guard_write = None
    if lease_fd is not None and os.name != 'nt':
        guard_read, guard_write = os.pipe()
        flags['pass_fds'] = (lease_fd, guard_read)
        # PYTHONPATH is for the requested tool. Protect the Python guard's own imports.
        command = [sys.executable, *(['-E'] if dependency_paths else []), '-B',
                   str(Path(__file__).resolve()), '--guard', str(guard_read),
                   str(timeout), *command]
    try:
        proc = subprocess.Popen(command, cwd=directory, stdin=stdin, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace', env=env, **flags)
        return proc, guard_write
    except BaseException:
        if guard_write is not None:
            os.close(guard_write)
        raise
    finally:
        if guard_read is not None:
            os.close(guard_read)


def run_peer(peer, prompt, cwd, *, model=None, effort=None, write=False, timeout=300,
             session_file=None, diagnostic_file=None, lease_fd=None, dependency_paths=None) -> str:
    """Run an ephemeral call or a persistent job with an exact, per-job native session ID."""
    if timeout <= 0 or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('需要非空提示和大于零的超时秒数。')
    directory = Path(cwd).resolve()
    path = Path(session_file) if session_file else None
    record = json.loads(path.read_text(encoding='utf-8')) if path and path.exists() else {}
    if record and record.get('peer') != peer:
        raise ValueError('工单的会话与执行方不一致')
    native_id = _session_id(record.get('id'))
    resume = bool(native_id)
    previous = record.get('attempt', 0)
    mode = 'resume' if resume else ('replay' if previous else 'new')
    if path and peer == 'qoder' and not native_id:
        native_id = str(uuid.uuid4())
    record.update(peer=peer, id=native_id, mode=mode, attempt=previous + 1)
    if path:
        _atomic(path, record)

    def on_id(value):
        received = _session_id(value)
        if not received:
            raise ValueError('CLI 提供了无效会话 ID')
        if record.get('id') and received != record['id']:
            raise ValueError('CLI 返回了其他会话的 ID，不能视为续跑成功')
        record['id'] = received
        if path:
            _atomic(path, record)

    if mode in ('resume', 'replay'):
        prompt = ('这是此前中断或需要修订的同一工单。先检查现有文件、已有修改与已完成步骤，'
                  '在现有进度上继续并返回完整的本次交付。\n' + prompt)
    command = _command(peer, directory, model, effort, write, bool(path), native_id, resume)
    output = _Output(peer, on_id)
    head, tail = [], []
    def read_stderr(pipe):
        with pipe:
            for line in pipe:
                if 'could not create PATH aliases' not in line:
                    message = line.strip()[:2000]
                    if len(head) < 4:
                        head.append(message)
                    else:
                        tail.append(message)
                        del tail[:-8]

    started = time.monotonic()
    try:
        with tempfile.TemporaryFile() as stdin:
            stdin.write(prompt.encode('utf-8'))
            stdin.seek(0)
            proc, guard_write = start_cli(command, directory, stdin, timeout, lease_fd,
                                          dependency_paths=dependency_paths)
    except OSError as exc:
        category = failure_category(exc)
        if diagnostic_file:
            _atomic(Path(diagnostic_file), {'category': category, 'message': safe_detail(exc), 'mode':mode})
        raise PeerError(category) from None
    readers = [threading.Thread(target=output.read, args=(proc.stdout,), daemon=True),
               threading.Thread(target=read_stderr, args=(proc.stderr,), daemon=True)]
    for reader in readers:
        reader.start()
    timeout_hit = False
    try:
        proc.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        _stop(proc)
        if isinstance(exc, KeyboardInterrupt):
            raise
        timeout_hit = True
    finally:
        if guard_write is not None:
            os.close(guard_write)
        for reader in readers:
            reader.join(timeout=2)
    if (not timeout_hit and proc.returncode == 0 and not output.parse_error and output.completed
            and isinstance(output.answer, str) and output.answer.strip()):
        return output.answer.strip()
    raw_error = output.invalid_line if proc.returncode else ''
    category = 'timeout' if timeout_hit else failure_category(output.error, raw_error, *head, *tail)
    if diagnostic_file:
        # Save only the diagnosed failure; successful user/model messages never enter the error log.
        detail = output.error or '\n'.join([*head, *tail]) or raw_error or output.parse_error or '工作进程未发出最终交付事件'
        _atomic(Path(diagnostic_file), {'category': category, 'exit_code': proc.returncode,
                'elapsed_seconds': round(time.monotonic()-started, 2), 'mode':mode,
                'attempt':record['attempt'], 'message':safe_detail(detail)})
    if path and resume and category == 'session_missing':
        record.update(id=None, missing_id=native_id)
        _atomic(path, record)
    raise PeerError(category)


if __name__ == '__main__' and sys.argv[1:2] == ['--guard']:
    sys.exit(_guard(int(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]))
