"""Deterministic AGY, Codex and Qoder CLI events for the workflow integration tests."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid


def flag(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def emit(value):
    print(json.dumps(value), flush=True)


def main(peer, args):
    if args == ["features", "list"] or args == ["--help"]:
        return
    prompt = flag(args, "-p") if peer == "agy" and "-p" in args else sys.stdin.buffer.read().decode("utf-8")
    if peer == "agy" and "--input-format" in args:
        prompt = json.loads(prompt)["message"]["content"]
    sid = flag(args, "--conversation") or flag(args, "--session-id") or flag(args, "--resume") or str(uuid.uuid4())
    if peer == "agy":
        emit({"event": "init", "conversation_id": sid})

    if peer == "agy" and prompt.startswith("以下是即时提交命令"):
        phase, answer = "dispatch", "已提交"
        for command in prompt.splitlines()[1:]:
            if os.name == "nt":
                argv = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
            else:
                argv = shlex.split(command)
            code = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
            emit({"event": "step_update", "step_update": {"step_type": "tool", "state": "DONE",
                  "tool_name": "run_command", "tool_info": {"parameters": {"CommandLine": command}, "exit_code": code}}})
    elif match := re.search(r"\n验收摘要 ([a-f0-9]{64})", prompt):
        phase = "judge"
        answer = json.dumps({"sha256": match[1], "verdict": "pass", "findings": ["交付已核对"]})
    elif peer == "agy" and "--json-schema" in args:
        schema_value = flag(args, "--json-schema")
        schema = json.loads(schema_value if schema_value.startswith("{") else Path(schema_value).read_text("utf-8"))
        if "blocked" in schema["properties"]:
            phase = "repair"
            answer = json.dumps({"tasks": [{"id": "value", "instructions": "Fix smoke check"}], "blocked": ""})
        else:
            phase = "plan"
            answer = json.dumps({"tasks": [{"id": "value", "instructions": "Write value.txt", "files": ["value.txt"],
                                            "peer": "codex", "effort": "medium", "depends_on": []}],
                                 "criteria": ["smoke check passes"]})
    elif peer == "agy":
        phase, answer = "text", "已核对需求。"
    elif flag(args, "--sandbox") == "workspace-write" or flag(args, "--permission-mode") == "accept_edits":
        phase, answer = "work", "交付 value.txt"
    else:
        phase, answer = "consult", "同意分工。"

    event = Path(os.environ["WORKFLOW_TEST_EVENTS"]) / (uuid.uuid4().hex + ".json")
    event.write_text(json.dumps([phase, peer]), encoding="utf-8")
    failures = json.loads(os.environ.get("WORKFLOW_TEST_FAILURES", "{}")).get(peer, {}).get(phase, {})
    error = failures.get(flag(args, "--model"), failures.get("*"))
    if error:
        if phase == "work":
            Path("value.txt").write_text("partial from " + peer, encoding="utf-8")
        emit({"type": "error", "error": error})
        sys.exit(1)
    if phase == "work":
        path = Path("value.txt")
        previous = path.read_text("utf-8") if path.is_file() else ""
        value = "ok" if "Fix smoke check" in prompt else "initial"
        path.write_text(previous + " continued by " + peer if previous.startswith("partial") else value, "utf-8")
    if peer == "agy":
        emit({"event": "result", "result": {"conversation_id": sid, "status": "SUCCESS", "response": answer}})
    elif peer == "codex":
        emit({"type": "thread.started", "thread_id": sid})
        emit({"type": "item.completed", "item": {"type": "agent_message", "text": answer}})
        emit({"type": "turn.completed"})
    else:
        emit({"type": "result", "session_id": sid, "result": answer})


if __name__ == "__main__":
    if sys.argv[1:] == ["--record"]:
        from unittest.mock import patch
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "assets"))
        import gravity

        def fake_invocation(argv, prompt, options):
            return invocation([argv[0], __file__, "agy", *argv[1:]], prompt, options)

        invocation = gravity._agy_invocation
        with patch.object(gravity, "_executable", return_value=sys.executable), \
             patch.object(gravity, "_agy_invocation", fake_invocation):
            sys.exit(gravity._checkpoint_worker(json.load(sys.stdin.buffer)))
    main(sys.argv[1], sys.argv[2:])
