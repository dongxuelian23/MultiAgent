"""Read short-lived planning hints from CLI catalogs and reported rate limits."""

from concurrent.futures import ThreadPoolExecutor
import json
import queue
import re
import threading
import subprocess
import time

import gravity
import peers
from runtime_lock import NO_WINDOW


_MODEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:/-]{0,119}')
_TIMEOUT = 12


def _unknown():
    return {'models': 'unknown', 'remaining': 'unknown'}


def _model_ids(values):
    return list(dict.fromkeys(v for v in values if isinstance(v, str) and _MODEL.fullmatch(v)))


def _catalog(peer):
    if peer == 'agy':
        command = [gravity._executable(), 'models']
    else:
        command = [peers._executable('qoder'), '--list-models']
    completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, encoding='utf-8', errors='replace',
                               timeout=_TIMEOUT, check=True, creationflags=NO_WINDOW)
    result = _parse_catalog(peer, completed.stdout)
    if peer == "agy":
        try:
            help_output = subprocess.run([command[0], "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", timeout=3,
                                         creationflags=NO_WINDOW).stdout
            match = re.search(r"^\s*--effort\s+[^\n]*?\(([a-z]+(?:\|[a-z]+)+)\)", help_output, re.M)
            if match:
                result["efforts"] = {"*": match.group(1).split("|")}
        except (OSError, subprocess.SubprocessError):
            pass
    return result


def _parse_catalog(peer, output):
    # Prefer an actual JSON response if a newer CLI starts emitting one.
    models = []
    complete = False
    try:
        data = json.loads(output)
    except ValueError:
        data = None
    if isinstance(data, dict):
        data = data.get("models", data.get("data"))
    if isinstance(data, list):
        values = [item.get("id") or item.get("model") if isinstance(item, dict) else item for item in data]
        models = _model_ids(values)
        complete = bool(models) and len(models) == len(values)
    else:
        lines = [s.strip() for s in output.splitlines() if s.strip()]
        if peer == "agy":
            # Documented TSV. Ignore banners but mark a mixed/unrecognised listing partial.
            models = _model_ids(line.split("\t", 1)[0] for line in lines if "\t" in line)
            complete = bool(models) and len(models) == len(lines)
        else:
            start = next((i+1 for i, line in enumerate(lines) if line.upper() in ("MODEL","MODEL ID")), None)
            if start is not None:
                rows = lines[start:]
                models = _model_ids(rows)
                complete = bool(models) and len(models) == len(rows)
    info = _unknown()
    if models:
        info.update(models=models, catalog_complete=complete,
                    model_source="agy models" if peer == "agy" else "qoderclicn --list-models")
    else:
        info["catalog_status"] = "unrecognized output"
    return info


def _limit_windows(snapshot):
    windows = {}
    for name in ('primary', 'secondary'):
        value = snapshot.get(name)
        if not isinstance(value, dict):
            continue
        used = value.get('usedPercent')
        if type(used) not in (int, float) or not 0 <= used <= 100:
            continue
        reset = value.get('resetsAt')
        if isinstance(reset, int) and reset <= time.time():
            continue
        window = {'percent_remaining': 100 - used}
        if isinstance(reset, int):
            window['resets_at_unix'] = reset
        if isinstance(value.get('windowDurationMins'), int):
            window['window_minutes'] = value['windowDurationMins']
        windows[name] = window
    return windows


def _codex():
    # Keep stdin open until both reads complete. Closing after the requests can
    # shut the server down before a slower rate-limit request has returned.
    process = subprocess.Popen([peers._executable('codex'), 'app-server', '--listen', 'stdio://'],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               creationflags=NO_WINDOW)
    out = _unknown()
    deadline = time.monotonic() + _TIMEOUT
    pending = {2, 3}

    def send(message):
        process.stdin.write(json.dumps(message).encode() + b'\n')
        process.stdin.flush()

    try:
        send({'id': 1, 'method': 'initialize', 'params': {'clientInfo': {'name': 'agy-planning', 'version': '1'}}})
        replies = queue.Queue()
        def reader():
            try:
                for line in process.stdout:
                    try:
                        msg = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if isinstance(msg, dict) and msg.get("id") in (1, 2, 3):
                        replies.put(msg)
            finally:
                replies.put(None)
        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        models, efforts, cursors = [], {}, set()
        while pending and time.monotonic() < deadline:
            try:
                message = replies.get(timeout=max(0, deadline-time.monotonic()))
            except queue.Empty:
                break
            if message is None:
                break
            ident = message.get('id')
            result = message.get('result') or {}
            if not isinstance(result, dict):
                continue
            if ident == 1:
                if 'error' in message:
                    return out
                send({'method': 'initialized'})
                send({'id': 2, 'method': 'account/rateLimits/read', 'params': {}})
                send({'id': 3, 'method': 'model/list', 'params': {'limit': 100}})
            elif ident == 2:
                limits = result.get('rateLimitsByLimitId') or {}
                if not limits and isinstance(result.get('rateLimits'), dict):
                    primary = result['rateLimits']
                    limits = {primary.get('limitId') or 'codex': primary}
                balances = {}
                if not isinstance(limits, dict):
                    limits = {}
                for key, snapshot in limits.items():
                    if isinstance(key, str) and _MODEL.fullmatch(key) and isinstance(snapshot, dict):
                        windows = _limit_windows(snapshot)
                        if windows:
                            balances[key] = windows
                if balances:
                    out.update(remaining=balances, quota_source='account/rateLimits/read')
            elif ident == 3:
                rows = result.get('data')
                if not isinstance(rows, list):
                    pending.discard(ident)
                    continue
                for row in rows:
                    if not isinstance(row, dict) or row.get('hidden'):
                        continue
                    model = row.get('model') or row.get('id')
                    models.extend(_model_ids([model]))
                    levels = row.get('supportedReasoningEfforts')
                    if isinstance(model, str) and isinstance(levels, list):
                        available = _model_ids(v.get('reasoningEffort') if isinstance(v, dict) else v for v in levels)
                        if available:
                            efforts[model] = available
                cursor = result.get('nextCursor')
                if models:
                    out.update(models=_model_ids(models), model_source='model/list',
                               catalog_complete=not bool(cursor), efforts=efforts)
                if isinstance(cursor, str) and cursor and cursor not in cursors:
                    cursors.add(cursor)
                    send({'id': 3, 'method': 'model/list', 'params': {'limit': 100, 'cursor': cursor}})
                    continue
            pending.discard(ident)
    except (BrokenPipeError, ValueError, TypeError):
        pass
    finally:
        process.kill()
        process.wait()
        for pipe in (process.stdin, process.stdout):
            try:
                pipe.close()
            except BrokenPipeError:
                pass
    return out


def availability():
    """Get independent account snapshots, without starting inference or reading credentials."""
    result = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {'codex': executor.submit(_codex), 'qoder': executor.submit(_catalog, 'qoder'),
                   'agy': executor.submit(_catalog, 'agy')}
        for peer, future in futures.items():
            try:
                result[peer] = future.result()
            except (OSError, ValueError, peers.PeerError, subprocess.SubprocessError):
                result[peer] = dict(_unknown(), catalog_status="unavailable")
            result[peer]["checked_at_unix"] = int(time.time())
    return result


if __name__ == '__main__':
    print(json.dumps(availability(), ensure_ascii=False, indent=2))
