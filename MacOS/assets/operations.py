"""Local run storage, optional detached coordination, and user-selected diagnostics."""

from contextlib import ExitStack, contextmanager
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile


RUNTIME_DEFAULTS = {"agy_timeout": 480, "peer_timeout": 300, "check_timeout": 90, "check_output_bytes": 8192}
DEPENDENCY_VARIABLES = {"PYTHONPATH", "NODE_PATH", "CMAKE_PREFIX_PATH", "PKG_CONFIG_PATH"}


def background_process_options(*, new_group=False, share_console=False):
    """Hide background CLI windows while retaining each caller's process-group semantics."""
    if os.name != "nt":
        return {"start_new_session": True} if new_group else {}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if new_group else 0
    if share_console:
        # AGY's timeout handler sends CTRL_BREAK to its group in the recorder's console.
        # If Windows must create a console for this child (e.g. from a GUI), start it hidden.
        info = subprocess.STARTUPINFO()
        info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        info.wShowWindow = subprocess.SW_HIDE
        return {"creationflags": flags, "startupinfo": info}
    return {"creationflags": flags | subprocess.CREATE_NO_WINDOW}


def positive(raw):
    value = int(raw)
    if value < 1:
        raise ValueError("需要大于零的整数")
    return value


class CheckAction(argparse.Action):
    """Record mixed normal/shell checks in the order the user requested."""
    def __call__(self, parser, namespace, values, option_string=None):
        previous = getattr(namespace, self.dest, None) or []
        setattr(namespace, self.dest, [*previous, values])
        spec = {"command": values, "shell": True} if self.dest == "shell_check" else values
        ordered = getattr(namespace, "_ordered_checks", [])
        setattr(namespace, "_ordered_checks", [*ordered, spec])


def add_options(parser):
    parser.add_argument("--agy-timeout", type=positive, help="单次 AGY 调用超时（秒）")
    parser.add_argument("--peer-timeout", type=positive, help="单次执行方调用超时（秒）")
    parser.add_argument("--check-timeout", type=positive, help="每条验证命令的超时（秒）")
    parser.add_argument("--check-output-bytes", type=positive, help="传给验收方的每条输出首尾总字节数")
    parser.add_argument("--shell-check", action=CheckAction, default=[], help="以系统 shell 运行的验收命令，可重复")
    parser.add_argument("--runs-dir", type=Path, help="新运行目录的父目录，也可用 AGY_RUNS_DIR 指定")
    parser.add_argument("--detach", action="store_true", help="启动后台协调器，终端可以关闭")
    parser.add_argument("--archive", type=Path, metavar="RUN", help="为已结束的运行创建独立压缩归档")
    parser.add_argument("--compact", type=Path, metavar="RUN", help="校验归档后，释放已通过运行的隔离工作副本")
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--dependency-path", action="append", metavar="VAR=DIR",
                       help="给独立工作副本提供已有的外部依赖查找目录，可重复；支持 " +
                            "、".join(sorted(DEPENDENCY_VARIABLES)))
    paths.add_argument("--clear-dependency-paths", action="store_true", help="恢复时清空之前的依赖查找目录")
    parser.add_argument("--compact-on-pass", action=argparse.BooleanOptionalAction,
                        help="双验收通过后自动校验归档并释放隔离工作副本")


def _dependency_directories(paths):
    if not isinstance(paths, dict):
        raise ValueError("依赖目录配置需要按查找变量分组")
    for key, items in paths.items():
        if key not in DEPENDENCY_VARIABLES or not isinstance(items, list) or not items:
            raise ValueError(f"无效的依赖目录设置：{key}")
        for item in items:
            if not isinstance(item, str) or not item or os.pathsep in item:
                raise ValueError(f"{key} 需要独立的绝对目录")
            path = Path(item)
            if not path.is_absolute() or not path.is_dir() or path.resolve() != path:
                raise ValueError(f"{key} 的绝对依赖目录不存在或已经变化：{path}")
            yield key, path


def configure_resources(args, state, previous, run):
    """Keep selections on detached resume. Changed search paths require fresh acceptance."""
    if state.get("format") != 2:
        if args.dependency_path or args.clear_dependency_paths or args.compact_on_pass is not None:
            raise ValueError("依赖目录与自动清理适用于采用独立工作副本的新版运行")
        return
    work = Path(state["workspace"]).resolve()
    roots = (work, Path(run).resolve())
    prior_paths = state.get("dependency_paths", previous.get("dependency_paths", {}))
    selected = prior_paths
    if args.dependency_path or args.clear_dependency_paths:
        selected = {}
        for value in args.dependency_path or ():
            key, sep, item = value.partition("=")
            if not sep or key not in DEPENDENCY_VARIABLES or not item:
                raise ValueError("依赖目录需要 VAR=绝对目录，支持 " + "、".join(sorted(DEPENDENCY_VARIABLES)))
            directory = Path(item).expanduser()
            if not directory.is_absolute():
                raise ValueError(f"{key} 需要绝对目录：{directory}")
            directory = directory.resolve()
            if str(directory) not in selected.setdefault(key, []):
                selected[key].append(str(directory))
    for key, directory in _dependency_directories(selected):
        if any(directory == root or root in directory.parents or directory in root.parents for root in roots):
            raise ValueError(f"{key} 的目录必须与源码工作区和运行目录相互独立：{directory}")
    if selected != prior_paths:
        state["review_epoch"] = state.get("review_epoch", 0) + 1
    if selected or "dependency_paths" in state:
        state["dependency_paths"] = selected
    compact = args.compact_on_pass
    if compact is not None or previous.get("compact_on_pass"):
        state["compact_on_pass"] = compact if compact is not None else True


def dependency_environment(paths):
    """Return a tool process environment, preserving existing lookup paths after explicit entries."""
    if not paths:
        return None
    env = os.environ.copy()
    entries_by_key = {}
    for key, path in _dependency_directories(paths):
        entries_by_key.setdefault(key, []).append(str(path))
    for key, entries in entries_by_key.items():
        if env.get(key):
            entries.extend(env[key].split(os.pathsep))
        env[key] = os.pathsep.join(dict.fromkeys(entries))
    if "PYTHONPATH" in paths:
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@contextmanager
def readonly_worker_environment(job):
    """Keep scratch files of a detached, single-job worker outside its input checkout."""
    if job is None:
        yield
        return
    with tempfile.TemporaryDirectory(prefix="cli-tmp-", dir=job) as scratch:
        settings = dict(TMPDIR=scratch, TMP=scratch, TEMP=scratch, PYTHONDONTWRITEBYTECODE="1")
        previous = {key: os.environ.get(key) for key in settings}
        os.environ.update(settings)
        try:
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def runtime_options(args, previous=None):
    result = dict(RUNTIME_DEFAULTS, **(previous or {}))
    for name in RUNTIME_DEFAULTS:
        value = getattr(args, name, None)
        if value is not None:
            result[name] = positive(value)
    return result


def check_specs(args):
    ordered = getattr(args,"_ordered_checks", None)
    if ordered is not None and len(ordered) == len(args.check or []) + len(args.shell_check or []):
        return list(ordered)
    return [*(getattr(args, "check", None) or []),
            *({"command": c, "shell": True} for c in (getattr(args, "shell_check", None) or []))]


def new_run(args):
    custom = getattr(args, "runs_dir", None) or os.environ.get("AGY_RUNS_DIR")
    parent = Path(custom).expanduser() if custom else Path(__file__).resolve().parent / ".runs"
    parent = parent.resolve()
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not custom:
        try:
            with (parent / ".gitignore").open("x") as ignore:
                ignore.write("*\n")
        except FileExistsError:
            pass
    return Path(tempfile.mkdtemp(prefix="run-", dir=parent))


def detach_run(run, until, script):
    run = Path(run).resolve()
    log = run / "coordinator.log"
    # The redirected coordinator writes Unicode progress to our log even in a legacy locale.
    command = [sys.executable, "-X", "utf8", "-B", str(Path(script).resolve()), "--resume", str(run), "--until", until]
    flags = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
             if os.name == "nt" else {"start_new_session": True})
    with log.open("ab") as out:
        proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                close_fds=True, **flags)
    return proc.pid, log


def _sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(65536), b""):
        digest.update(block)
    return digest.digest()


def archive_run(run, output_dir=None):
    """Keep the original run. Publish only after verifying every archived regular file."""
    run = Path(run).resolve(strict=True)
    if not (run / "request.json").is_file() or not (run / "result.json").is_file():
        raise ValueError("归档需要包含 request.json 和最终 result.json 的运行目录")
    outdir = Path(output_dir).expanduser().resolve() if output_dir else run.parent / "archives"
    if outdir == run or run in outdir.parents:
        raise ValueError("归档目的地必须在运行目录之外")
    outdir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with _inactive_run(run):
        return _create_archive(run, outdir)


def coordinator_records(run, workspace, *, agy_locks=False):
    """Locate recorder locks or peer jobs in known coordinator scopes, outside project checkouts."""
    project = Path(workspace).resolve()

    def directories(parent, pattern):
        for path in parent.glob(pattern):
            if path != project and path.is_dir() and not _linked(path):
                yield path

    def scopes():
        # Text-only runs submitted work at the root and reviewed it under review-*/codex.
        yield run, ("consult-*", "task-*")
        for review in directories(run, "review-*"):
            yield review, ("codex",)
        for initial in directories(run, "initial"):
            yield initial, ("task-*",)
        for revisions in directories(run, "plan-revisions"):
            for revision in directories(revisions, "[0-9]*"):
                yield revision, ("consult-*",)
        for branch in directories(run, "accept-*"):
            for repair in directories(branch, "repair-*"):
                yield repair, ("task-*",)
            for review in directories(branch, "review-*"):
                yield review, ("*-judge-*",)

    for scope, patterns in scopes():
        if agy_locks:
            yield from scope.glob("*.agy-lock")
        else:
            for pattern in patterns:
                for directory in directories(scope, pattern):
                    if ((directory / "job.json").is_file() and (directory / "state.json").is_file()
                            and (directory / ".lock").exists()):
                        yield directory


@contextmanager
def _inactive_run(run):
    from runtime_lock import exclusive
    try:
        with ExitStack() as locks:
            def hold(path):
                if os.path.lexists(path) and _linked(path):
                    raise ValueError(f"锁文件不能是链接 {path.name}")
                handle = locks.enter_context(path.open("a"))
                locks.enter_context(exclusive(handle, blocking=False))
            hold(run / ".workflow.lock")
            request = json.loads((run / "request.json").read_text(encoding="utf-8"))
            workspace = request["workspace"]
            for path in sorted(coordinator_records(run, workspace, agy_locks=True)):
                hold(path)
            for directory in sorted(coordinator_records(run, workspace)):
                # On Windows submission and completion use distinct locks. Holding
                # both prevents a child from acquiring its lease mid-archive.
                for name in (".submission.lock", ".lock"):
                    path = directory / name
                    if path.exists():
                        if path.is_symlink():
                            raise ValueError(f"归档发现异常的工单锁文件 {path.name}")
                        hold(path)
            yield
    except BlockingIOError:
        raise ValueError("协调器、AGY 或执行工单仍在运行，请在完成后归档") from None


def _linked(path):
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) &
                                              getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _compaction_candidates(run):
    def record(name):
        path = run / name
        if not path.is_file() or _linked(path):
            raise ValueError(f"清理需要有效的本地运行记录 {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    request, progress, outcome = record("request.json"), record("progress.json"), record("result.json")
    if request.get("format") != 2 or progress.get("status") != "passed" or outcome.get("passed") is not True:
        raise ValueError("只能清理已经通过最终验收的新版运行")
    if not isinstance(request.get("workspace"),str) or not Path(request["workspace"]).is_absolute():
        raise ValueError("缺少实际交付目录，无法安全清理")
    actual = Path(request["workspace"]).resolve()
    jobs = run / "repo-tasks"
    objects = run / "repository.git" / "objects"
    if (not jobs.is_dir() or _linked(jobs) or not objects.is_dir() or _linked(objects.parent) or _linked(objects)):
        raise ValueError("缺少本次运行的普通工作副本目录或私有 Git 对象库")
    candidates, previous = [], None
    for job in sorted(jobs.iterdir()):
        if not job.is_dir() or _linked(job) or os.path.ismount(job):
            raise ValueError(f"清理目录树包含异常项目 {job.name}")
        checkout, stamp, marker = job/"workspace", job/"base.json", job/"compacted.json"
        if not os.path.lexists(checkout):
            if marker.is_file() and not _linked(marker):
                saved = Path(json.loads(marker.read_text(encoding="utf-8"))["archive"])
                if saved.is_file():
                    previous = saved
            continue
        if (not checkout.is_dir() or _linked(checkout) or os.path.ismount(checkout) or not stamp.is_file()
                or _linked(stamp) or os.path.lexists(marker) and _linked(marker)):
            raise ValueError(f"{job.name} 不是可清理的普通工作副本")
        if actual == checkout or actual in checkout.parents or checkout in actual.parents:
            raise ValueError(f"{job.name} 与真实工作区重叠，已停止清理")
        base = json.loads(stamp.read_text(encoding="utf-8"))
        if not isinstance(base, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base):
            raise ValueError(f"{job.name} 没有可恢复的 Git 基线")
        git_type = subprocess.run(["git","--git-dir", str(objects.parent),"cat-file","-t",base],
                                  capture_output=True, check=False, **background_process_options())
        if git_type.returncode or git_type.stdout.strip() != b"tree":
            raise ValueError(f"{job.name} 的基线树不在运行对象库中")
        manifest = _manifest(checkout)
        for inner, entry in manifest.items():
            item = job / inner
            if entry[0] == "link" or _linked(item) or (entry[0] == "dir" and os.path.ismount(item)):
                raise ValueError(f"{job.name} 的工作副本含链接或挂载路径，已保留")
        alternates = checkout / ".git/objects/info/alternates"
        if not alternates.is_file() or alternates.read_bytes().rstrip(b"\r\n") != os.fsencode(str(objects)):
            raise ValueError(f"{job.name} 的 Git 副本不属于此次运行")
        candidates.append((checkout, base, manifest))
    return candidates, previous


def compact_run(run):
    """Archive then release only generated, verified checkouts, under a continuous run lock."""
    given = Path(run)
    if _linked(given):
        raise ValueError("拒绝清理经链接指定的运行目录")
    run = given.resolve(strict=True)
    with _inactive_run(run):
        candidates, prior_archive = _compaction_candidates(run)
        if not candidates:
            return prior_archive, 0
        archives = run.parent / "archives"
        archives.mkdir(mode=0o700, parents=True, exist_ok=True)
        if _linked(archives):
            raise ValueError("归档根目录不能是链接")
        archive = _create_archive(run, archives)
        for checkout, base, expected in candidates:
            if (any(_linked(p) for p in (checkout, checkout.parent, checkout.parent.parent))
                    or checkout.resolve() != checkout or _manifest(checkout) != expected):
                raise ValueError(f"{checkout} 在归档后已经变化，保留工作副本")
            marker = checkout.parent / "compacted.json"
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=marker.parent, delete=False) as f:
                tmp = Path(f.name)
                json.dump({"base":base, "archive":str(archive)}, f, ensure_ascii=False)
            try:
                tmp.replace(marker)
            finally:
                tmp.unlink(missing_ok=True)
            shutil.rmtree(checkout)
        return archive, len(candidates)


def _manifest(run):
    content = {}
    pending = [run]
    while pending:
        path = pending.pop()
        info = path.lstat()
        mode = info.st_mode
        name = path.relative_to(run.parent).as_posix()
        if stat.S_ISDIR(mode):
            kind, link = "dir", None
            pending.extend(path.iterdir())
        elif stat.S_ISREG(mode):
            kind, link = "file", None
        elif stat.S_ISLNK(mode):
            kind, link = "link", os.readlink(path)
        else:
            raise ValueError(f"运行目录包含无法归档的特殊文件 {name}")
        content[name] = (kind, link, mode, info.st_size, info.st_mtime_ns, info.st_ino, info.st_dev)
    return content


def _create_archive(run, outdir):
    originals = _manifest(run)
    with tempfile.NamedTemporaryFile(prefix="."+run.name+"-", suffix=".tar.gz", dir=outdir, delete=False) as f:
        temp = Path(f.name)
    try:
        with tarfile.open(temp, "w:gz", dereference=False) as archive:
            archive.add(run, arcname=run.name)
        with tarfile.open(temp, "r:gz") as archive:
            seen = set()
            for member in archive:
                name = member.name
                if name in seen or name not in originals:
                    raise ValueError(f"归档文件清单发生变化 {name}")
                seen.add(name)
                kind, link, mode, *_ = originals[name]
                valid = ((kind == "dir" and member.isdir())
                         or (kind == "link" and member.issym() and member.linkname == link)
                         or (kind == "file" and (member.isfile() or member.islnk())))
                if not valid or stat.S_IMODE(mode) != member.mode:
                    raise ValueError(f"归档类型、权限或符号链接发生变化 {name}")
                if kind == "file":
                    source = run.parent / name
                    if source.is_symlink():
                        raise ValueError(f"归档期间文件被替换为链接 {name}")
                    with source.open("rb") as original, archive.extractfile(member) as saved:
                        if _sha(original) != _sha(saved):
                            raise ValueError(f"归档过程中内容发生变化 {name}")
            if seen != originals.keys() or _manifest(run) != originals:
                raise ValueError("归档期间运行目录发生变化，请在停止写入后重试")
        target = outdir / temp.name[1:]
        temp.replace(target)
        return target
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
