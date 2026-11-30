"""Human decisions on a numbered plan, recorded under the coordinator's run lock."""

from json import JSONDecodeError
from pathlib import Path

from workflow import PEERS, check_plan, load, save


def published_plan(run):
    try:
        return load(run / "plan.json")
    except (FileNotFoundError, UnicodeDecodeError, JSONDecodeError):
        return None


def record_decision(run, approve, feedback):
    """Store the decision before starting a detached or foreground coordinator."""
    path = run / "plan-review.json"
    if not path.is_file():
        raise ValueError("尚无已展示的待审计划，请先启用 --plan-review 并查看计划版本。")
    gate = load(path)
    current = len(gate["versions"])
    if approve is not None:
        if approve != current or gate.get("pending_feedback"):
            raise ValueError(f"无法批准第 {approve} 版，请查看当前计划（第 {current} 版）及修订状态。")
        if published_plan(run) != gate["versions"][-1]["plan"]:
            raise ValueError("展示的计划与版本记录不一致。请先用 --resume 重新查看，再批准该版。")
        gate["approved_version"] = current
    else:
        number, text = feedback
        if gate.get("approved_version") or (run / "initial").exists():
            raise ValueError("此计划已经批准，无法在原运行中修改已放行的分工。")
        if number == current - 1 and current > 1 and gate["versions"][-1]["feedback"] == text:
            return  # A retry of an already recorded revision.
        if number != current:
            raise ValueError(f"意见针对第 {number} 版，当前是第 {current} 版，请先查看当前计划。")
        if gate.get("pending_feedback") not in (None, text):
            raise ValueError("这版计划已有正在处理的意见。用 --resume 完成本轮修订后可继续反馈。")
        gate["pending_feedback"] = text
    save(path, gate)


def with_feedback(state, versions):
    notes = [f"修订为第 {index} 版时用户提出：{entry['feedback']}"
             for index, entry in enumerate(versions, 1) if "feedback" in entry]
    if not notes:
        return state
    return dict(state, request=state["request"] + "\n用户对计划的反馈（后续意见可修订先前要求）：\n" + "\n".join(notes))


def show_plan(plan, version):
    print(f"第 {version} 版计划，等待你的确认。", flush=True)
    for task in plan["tasks"]:
        dependencies = "、".join(task["depends_on"]) or "无"
        print(f"- {task['id']}（{task['peer']}）：{task['instructions']}\n"
              f"  文件：{'、'.join(task['files'])}。依赖：{dependencies}。", flush=True)
    print("验收条件", flush=True)
    for criterion in plan["criteria"]:
        print(f"- {criterion}", flush=True)
    print(f"在 AGY 中回复「同意第 {version} 版」或提出修改意见。"
          f"命令行恢复时加 --approve-plan {version} 或 --plan-feedback {version} '你的意见'。", flush=True)


def review_before_work(run, state):
    from engine import plan, revise_plan

    path = run / "plan-review.json"
    public = published_plan(run)
    if path.exists():
        gate = load(path)
    else:
        if public is None:
            public = plan(run, state)
        else:
            check_plan(public, Path(state["workspace"]), state["demo"], [*PEERS, *state["providers"]], True)
        gate = {"versions": [{"plan": public}]}
        save(path, gate)
    versions = gate["versions"]
    feedback = gate.get("pending_feedback")
    if feedback:
        scope = run / "plan-revisions" / str(len(versions) + 1)
        revised = revise_plan(run, with_feedback(state, versions), scope, versions[-1]["plan"], feedback)
        versions.append({"plan": revised, "feedback": feedback})
        del gate["pending_feedback"]
        save(path, gate)
    # The journal owns the approved content. Restore the public copy if a crash
    # interrupted publication of a revision or it was edited independently.
    current = versions[-1]["plan"]
    if current != public:
        save(run / "plan.json", current)
    version = len(versions)
    if gate.get("approved_version") == version:
        return current, with_feedback(state, versions), None
    show_plan(current, version)
    waiting = {"status": "awaiting_plan_review", "version": version, "plan": str(run / "plan.json")}
    return current, state, waiting
