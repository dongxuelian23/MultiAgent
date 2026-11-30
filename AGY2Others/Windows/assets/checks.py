"""Run user-selected checks and independently verify the localization demo on disk."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import selectors
import shlex
import signal
import subprocess
import sys
import tempfile
import time

from runtime_lock import NO_WINDOW


TIMEOUT_SECONDS = 90
OUTPUT_BYTES = 8 * 1024
EXPECTED = {
    'en.json': {'queued': 'Queued', 'running': 'Running', 'done': 'Done'},
    'zh.json': {'queued': '排队中', 'running': '运行中', 'done': '已完成'},
}


def _stop_check(proc):
    if os.name == "nt":
        # Closing the launcher's job handle also terminates its descendants.
        proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def _start_windows_check(command, workspace, spool, shell, env):
    launcher = [sys.executable, "-E", "-B", "-u", str(Path(__file__).resolve()), "--windows-check"]
    with tempfile.TemporaryFile() as instructions:
        instructions.write(json.dumps({"command": command, "shell": shell}).encode("utf-8"))
        instructions.seek(0)
        return subprocess.Popen(launcher, cwd=workspace, stdin=instructions, stdout=spool,
                                stderr=subprocess.STDOUT, env=env,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | NO_WINDOW)


def _windows_check():
    from runtime_lock import contain_windows_worker

    request = json.load(sys.stdin.buffer)
    output = sys.stdout.buffer
    try:
        contain_windows_worker()
        proc = subprocess.Popen(request["command"], shell=request["shell"], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
    except OSError as exc:
        output.write(f"无法启动检查命令（{exc}）。".encode("utf-8"))
        return 127 if isinstance(exc, FileNotFoundError) else 126

    # Windows selectors cannot wait on subprocess pipes. This isolated launcher
    # drains to disk until the last writer closes, and can be killed on timeout.
    with proc.stdout as pipe:
        for block in iter(lambda: pipe.read1(65536), b""):
            output.write(block)
    return proc.wait()


def _wait_check(proc, spool, timeout):
    if proc.stdout is None:
        return proc.wait(timeout=timeout)
    # EOF, including the test's descendants, completes the check. Do not
    # report success while a child is still writing test output or files.
    end = time.monotonic() + timeout
    with proc.stdout as output, selectors.DefaultSelector() as selector:
        selector.register(output, selectors.EVENT_READ)
        while time.monotonic() < end and selector.select(max(0, end - time.monotonic())):
            block = os.read(output.fileno(), 65536)
            if not block:
                return proc.wait(timeout=max(0, end - time.monotonic()))
            spool.write(block)
    raise subprocess.TimeoutExpired(proc.args, timeout)


def _excerpt(stream, limit):
    size = stream.seek(0, os.SEEK_END)
    stream.seek(0)
    if size <= limit:
        return stream.read().decode("utf-8", errors="replace").strip()
    head_size = (limit + 1) // 2
    first = stream.read(head_size).decode("utf-8", errors="replace")
    stream.seek(size - (limit - head_size))
    last = stream.read().decode("utf-8", errors="replace")
    return f"{first}\n… 省略 {size - limit} 字节 …\n{last}".strip()


def run_checks(workspace, commands, *, timeout=TIMEOUT_SECONDS, output_bytes=OUTPUT_BYTES, log_dir=None,
               dependency_paths=None):
    """Run user-supplied commands with bounded model output and optional complete local logs."""
    if timeout <= 0 or output_bytes < 1:
        raise ValueError("测试超时与输出字节数必须大于零")
    from operations import dependency_environment
    env = dependency_environment(dependency_paths)
    results = []
    logs = Path(log_dir) if log_dir is not None else None
    if logs:
        logs.mkdir(mode=0o700, parents=True, exist_ok=True)
    for index, spec in enumerate(commands, 1):
        shell = isinstance(spec, dict) and spec.get("shell") is True
        command = spec.get("command") if isinstance(spec, dict) else spec
        if not isinstance(command, str) or not command.strip():
            raise ValueError("检查命令需要非空字符串")
        record = {"command": command}
        if shell:
            record["shell"] = True
        try:
            argv = command if shell or os.name == "nt" else shlex.split(command)
            if not argv:
                raise ValueError("命令为空")
        except ValueError as exc:
            results.append(dict(record, exit_code=2, output=f"无法解析检查命令（{exc}）。"))
            continue
        # Stream to disk so a verbose test cannot exhaust the coordinator's RAM.
        with tempfile.TemporaryFile(dir=logs) as spool:
            try:
                if os.name == "nt":
                    proc = _start_windows_check(argv, workspace, spool, shell, env)
                else:
                    proc = subprocess.Popen(argv, cwd=workspace, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, shell=shell, env=env, start_new_session=True)
            except OSError as exc:
                code = 127 if isinstance(exc, FileNotFoundError) else 126
                spool.write(f"无法启动检查命令（{exc}）。".encode())
            else:
                try:
                    code = _wait_check(proc, spool, timeout)
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                    _stop_check(proc)
                    if isinstance(exc, KeyboardInterrupt):
                        raise
                    code = 124
                    spool.seek(0, os.SEEK_END)
                    spool.write(f"\n检查超过 {timeout} 秒，已终止。".encode())
            spool.flush()
            output = _excerpt(spool, output_bytes)
            if logs:
                fingerprint = hashlib.sha256((str(shell) + command).encode()).hexdigest()[:12]
                target = logs / f"{index:03}-{fingerprint}.log"
                spool.seek(0)
                with tempfile.NamedTemporaryFile(dir=logs, delete=False) as out:
                    tmp = Path(out.name)
                    while True:
                        chunk = spool.read(65536)
                        if not chunk:
                            break
                        out.write(chunk)
                try:
                    tmp.replace(target)
                finally:
                    tmp.unlink(missing_ok=True)
                record["log"] = str(target)
            results.append(dict(record, exit_code=code, output=output))
    return results


def _unique_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f'发现重复键 {key[:80]!r}')
        values[key] = value
    return values


def demo_check(workspace):
    output = []
    result = {'command': 'demo_check(en.json, zh.json)', 'exit_code': 0, 'output': ''}
    try:
        paths = {p.name: p for p in Path(workspace).iterdir() if p.name in EXPECTED}
    except OSError:
        return {**result, 'exit_code': 1, 'output': '无法读取演示工作目录。'}
    for name, expected in EXPECTED.items():
        try:
            path = paths.get(name)
            if path is None or path.is_symlink() or not path.is_file():
                raise ValueError('缺少同名普通文件')
            data = json.loads(path.read_bytes().decode('utf-8'), object_pairs_hook=_unique_keys)
            if not isinstance(data, dict) or set(data) != set(expected):
                raise ValueError('顶层应为对象，且只包含 queued、running、done 三个键')
            wrong = [key for key, value in expected.items() if data[key] != value]
            if wrong:
                raise ValueError('以下键的值与需求不匹配：' + '、'.join(wrong))
            output.append(f'{name} 是 UTF-8 JSON，三个键均唯一，值为 ' + '、'.join(expected.values()) + '。')
        except UnicodeDecodeError:
            result['exit_code'] = 1
            output.append(f'{name} 不是有效的 UTF-8。')
        except (ValueError, OSError, RecursionError) as exc:
            result['exit_code'] = 1
            output.append(f'{name} 检查失败（{exc}）。')
    result['output'] = '\n'.join(output)
    return result


def verify_snapshot(snapshot_path, workspace):
    snapshot = json.loads(Path(snapshot_path).read_bytes().decode('utf-8'), object_pairs_hook=_unique_keys)
    if not isinstance(snapshot, dict) or 'sha256' not in snapshot:
        raise ValueError('快照缺少 SHA-256。')
    expected = snapshot.pop('sha256')
    digest = hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    if digest != expected:
        raise ValueError('快照摘要与内容不符。')
    files = snapshot.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('快照的文件列表为空或格式不正确。')
    root = Path(workspace).resolve(strict=True)
    for name, expected_text in files.items():
        path = Path(name)
        if (not name or path.is_absolute() or path.as_posix() != name or '..' in path.parts
                or not isinstance(expected_text, str)):
            raise ValueError('快照中存在无效的相对文件路径或内容。')
        target = root / path
        if target.resolve(strict=True) != target or not target.is_file():
            raise ValueError(f'{name} 应是工作目录内的普通文件。')
        if target.read_bytes().decode('utf-8') != expected_text:
            raise ValueError(f'{name} 的磁盘字节解码后与快照不符。')
    return f'已逐一核对 {len(files)} 个 UTF-8 文件，全部与快照一致，SHA-256 {digest}。'


if __name__ == '__main__':
    if os.name == "nt" and sys.argv[1:] == ["--windows-check"]:
        sys.exit(_windows_check())
    parser = argparse.ArgumentParser(description='只读复核工作目录中的验收快照。')
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('workspace', type=Path)
    args = parser.parse_args()
    try:
        print(verify_snapshot(args.snapshot, args.workspace))
    except (ValueError, OSError, RecursionError, RuntimeError) as error:
        parser.exit(1, f'快照核对失败（{error}）。\n')
