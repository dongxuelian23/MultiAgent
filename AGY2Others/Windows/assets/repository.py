"""Isolated project checkouts and recoverable three-way delivery of real files."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import subprocess
import tempfile
import sys
import unicodedata

from runtime_lock import NO_WINDOW, exclusive


class RepositoryError(RuntimeError):
    pass


class MissingCheckout(RepositoryError):
    pass


class ScopeExceeded(RepositoryError):
    def __init__(self, paths, tree, reason=""):
        self.paths, self.tree = paths, tree
        message = "工作者修改了分工以外的文件：" + "、".join(paths[:12])
        super().__init__(message + ("。" + reason if reason else ""))


def _env(**extra):
    # Git can be invoked from a hook/IDE with a different index or worktree set.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
               GIT_AUTHOR_NAME="AGY", GIT_AUTHOR_EMAIL="workflow@localhost",
               GIT_COMMITTER_NAME="AGY", GIT_COMMITTER_EMAIL="workflow@localhost")
    env.update(extra)
    return env


def _git(args, *, cwd=None, db=None, data=None, env=None, output=None):
    cmd = ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "core.fsmonitor=false"]
    if db is not None:
        cmd += ["--git-dir", str(db)]
    proc = subprocess.run([*cmd, *args], cwd=cwd, input=data, env=env or _env(),
                          stdout=subprocess.PIPE if output is None else output, stderr=subprocess.PIPE,
                          creationflags=NO_WINDOW)
    if proc.returncode:
        raise RepositoryError("Git 操作失败：" + proc.stderr.decode(errors="replace").strip()[-1000:])
    return proc.stdout


def _database(run):
    db = Path(run).resolve() / "repository.git"
    if not (db / "HEAD").exists():
        _git(["init", "--bare", "--quiet", str(db)])
    return db


def git_workspace(work):
    return subprocess.run(["git", "-C", str(work), "rev-parse", "--is-inside-work-tree"],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          env=_env(), creationflags=NO_WINDOW).stdout.strip() == b"true"


def _windows_name(name, allow_parent=False):
    path = PureWindowsPath(name)
    return (not path.drive and not path.root and "\\" not in name and ":" not in name
            and all((allow_parent and part == "..") or
                    (part == part.rstrip(". ") and not PureWindowsPath(part).is_reserved()
                     and not re.fullmatch(r"git~[0-9]+", part, re.I)) for part in path.parts))


def _safe_name(name):
    if not isinstance(name, str):
        raise RepositoryError("项目相对路径必须是字符串")
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or path.as_posix() != name
            or name == "." or "\x00" in name or ".." in path.parts
            or any(p.casefold() == ".git" for p in path.parts)
            or (os.name == "nt" and not _windows_name(name))):
        raise RepositoryError(f"无效的项目相对路径 {name!r}")
    return name


def _rooted(work, name):
    path = work / _safe_name(name)
    for parent in path.parents:
        if parent == work:
            break
        if parent.is_symlink():
            raise RepositoryError(f"拒绝通过符号链接目录读写 {name}")
    if os.name == "nt":
        parent = path.parent.resolve()
        if ((parent != work and work not in parent.parents)
                or any(p.casefold() == ".git" for p in parent.relative_to(work).parts)):
            raise RepositoryError(f"{name} 通过目录连接越出工作区")
    return path


def _relative_runtime(run, work):
    if run is None:
        return None
    run = Path(run).resolve()
    # A 'runs' artifact root contains multiple jobs. Other roots such as legacy
    # 'assets' also contain real program files; exclude just the active run there.
    root = run.parent if run.parent.name in {"runs", ".runs"} else run
    try:
        name = root.relative_to(work).as_posix()
    except ValueError:
        return None
    return None if name == "." else name


def _names(work, db, exclude=None, detached=False):
    args = ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    if exclude:
        args += ["--", ".", ":(exclude,literal)" + exclude,
                 ":(exclude,glob)" + exclude + "/**"]
    if not detached and git_workspace(work):
        # Respect the source repo's standard excludes (including a custom
        # global core.excludesFile). These discovery commands perform no writes.
        env = _env()
        env.pop("GIT_CONFIG_NOSYSTEM")
        env.pop("GIT_CONFIG_GLOBAL")
        raw = _git(args, cwd=work, env=env)
    else:
        raw = _git(["--work-tree", str(work), *args], cwd=work, db=db)
    names = set()
    for item in raw.split(b"\x00"):
        if item:
            # Untracked embedded Git repositories are reported as a directory.
            name = os.fsdecode(item)
            if not name.endswith("/"):
                names.add(_safe_name(name))
    return sorted(names)


def _git_path_oid(db, path):
    return _git(["hash-object", "-w", "--no-filters", "--", str(path)], db=db).strip().decode()


def _index_executables(work, *names):
    if os.name != "nt" or not git_workspace(work):
        return set()
    args = ["--no-optional-locks", "--literal-pathspecs", "ls-files", "--stage", "-z"]
    if names:
        args.extend(["--", *names])
    executables = set()
    for entry in _git(args, cwd=work).split(b"\x00"):
        metadata, _, name = entry.partition(b"\t")
        if metadata.startswith(b"100755 ") and metadata.endswith(b" 0"):
            executables.add(os.fsdecode(name))
    return executables


def _regular_mode(name, stat_mode, index_executables):
    # Windows stat synthesizes execute bits from the filename extension.
    executable = name in index_executables if os.name == "nt" else stat_mode & 0o111
    return "100755" if executable else "100644"


def _entry(work, name, db, index_executables=None):
    path = _rooted(work, name)
    try:
        attrs = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if stat.S_ISREG(attrs.st_mode):
        if index_executables is None:
            index_executables = _index_executables(work, name)
        mode = _regular_mode(name, attrs.st_mode, index_executables)
        return [mode, _git_path_oid(db, path)]
    if stat.S_ISLNK(attrs.st_mode):
        digest = _git(["hash-object", "-w", "--stdin"], data=os.fsencode(os.readlink(path)), db=db)
        return ["120000", digest.strip().decode()]
    if stat.S_ISDIR(attrs.st_mode):
        raise RepositoryError(f"{name} 是目录或 Git 子模块，无法作为普通文件合并")
    raise RepositoryError(f"不支持特殊设备文件 {name}")


def _snapshot(run, work, extra=()):
    work = Path(work).resolve()
    db = _database(run)
    exclude = _relative_runtime(run, work)
    # A workflow-owned project may live under an ignored run directory in a
    # real repo. Treat it as a standalone project until it has its own .git.
    detached = Path(run).resolve() in work.parents and not (work / ".git").exists()
    names = sorted(set(_names(work, db, exclude, detached)) | set(extra))
    index_executables = set() if detached else _index_executables(work)
    entries, regular = {}, []
    for name in names:
        if exclude and (name == exclude or name.startswith(exclude + "/")):
            continue
        try:
            path = _rooted(work, name)
            mode = path.lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            continue
        if stat.S_ISREG(mode):
            regular.append((name, _regular_mode(name, mode, index_executables)))
        elif stat.S_ISLNK(mode):
            entries[name] = _entry(work, name, db)
        elif stat.S_ISDIR(mode):
            # Native submodules have distinct object databases and lifecycles.
            if (path / ".git").exists():
                raise RepositoryError(f"项目包含 Git 子模块 {name}，请单独指定该子模块作为工作区")
        else:
            raise RepositoryError(f"不支持特殊设备文件 {name}")
    for start in range(0, len(regular), 64):
        group = regular[start:start + 64]
        digests = _git(["hash-object", "-w", "--no-filters", "--", *[n for n, _ in group]],
                       cwd=work, db=db).splitlines()
        if len(digests) != len(group):
            raise RepositoryError("生成项目快照时文件清单发生变化")
        for (name, mode), oid in zip(group, digests):
            entries[name] = [mode, oid.decode()]
    with tempfile.TemporaryDirectory(dir=db) as tmp:
        env = _env(GIT_INDEX_FILE=str(Path(tmp) / "index"))
        index = b"".join((mode + " " + oid + "\t").encode() + os.fsencode(name) + b"\0"
                         for name, (mode, oid) in sorted(entries.items()))
        _git(["update-index", "-z", "--index-info"], db=db, data=index, env=env)
        tree = _git(["write-tree"], db=db, env=env).strip().decode()
        _git(["update-ref", "refs/agy/snapshots/" + tree, tree], db=db)
        return tree


def capture(run, work):
    """Capture actual tracked and nonignored untracked bytes in a private Git database."""
    run, work = Path(run).resolve(), Path(work).resolve()
    scope_file = run / "repository-scope.json"
    if scope_file.is_file():
        scope = json.loads(scope_file.read_text(encoding="utf-8"))
        if scope["workspace"] == str(work):
            # A task can deliberately change ignore rules or deliver a named
            # ignored file. Once in scope it stays visible to later snapshots.
            names = set(_tree(_database(run), scope["initial"])) | set(scope["delivered"])
            return _snapshot(run, work, extra=names)
        return _snapshot(run, work)
    request = run / "request.json"
    if request.exists() and Path(json.loads(request.read_text(encoding="utf-8"))["workspace"]).resolve() != work:
        return _snapshot(run, work)
    tree = _snapshot(run, work)
    _save(scope_file, {"workspace": str(work), "initial": tree, "delivered": []})
    return tree


def _tree(db, oid):
    if not isinstance(oid, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", oid):
        raise RepositoryError("无效的项目快照标识")
    entries = {}
    for row in _git(["ls-tree", "-r", "-z", oid], db=db).split(b"\x00"):
        if row:
            header, name = row.split(b"\t", 1)
            mode, typ, obj = header.decode().split()
            if typ != "blob":
                raise RepositoryError("快照包含不支持的嵌套仓库")
            entries[_safe_name(os.fsdecode(name))] = [mode, obj]
    return entries


def _job(run, name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,180}", name):
        raise RepositoryError("无效的工作副本名称")
    path = Path(run).resolve() / "repo-tasks" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(data, f, ensure_ascii=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)
    _sync_directory(path.parent)


def _sync_directory(path):
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _blob(db, oid, dest):
    _git(["cat-file", "blob", oid], db=db, output=dest)


def _target(db, item):
    return os.fsdecode(_git(["cat-file", "blob", item[1]], db=db))


def _safe_links(db, entries):
    for name, item in entries.items():
        if item[0] != "120000":
            continue
        # Resolve links against the tree itself, including intermediate links.
        pending = list(PurePosixPath(name).parts)
        parts = []
        hops = 0
        while pending:
            piece = pending.pop(0)
            if piece == "..":
                if not parts:
                    raise RepositoryError(f"外部符号链接 {name}，无法隔离该工作副本")
                parts.pop()
                continue
            if piece in ("", "."):
                continue
            if piece.casefold() == ".git":
                raise RepositoryError(f"{name} 指向 Git 内部目录")
            parts.append(piece)
            pointed = entries.get("/".join(parts))
            if pointed and pointed[0] == "120000":
                hops += 1
                target = PurePosixPath(_target(db, pointed))
                if (target.is_absolute() or hops > 40 or
                        (os.name == "nt" and not _windows_name(str(target), allow_parent=True))):
                    raise RepositoryError(f"{name} 符号链接越界或形成循环")
                parts.pop()
                pending = list(target.parts) + pending


def _create_symlink(target, path, name):
    try:
        os.symlink(target, path)
    except OSError as error:
        if os.name == "nt" and getattr(error, "winerror", None) == 1314:
            raise RepositoryError(f"Windows 不允许创建符号链接 {name}（WinError 1314），请使用已具备创建权限的环境") from error
        raise


def checkout_task(run, name, base_oid, *, reset_review=False):
    """Return an isolated Git checkout initialized from this exact working tree."""
    job = _job(run, name)
    work, stamp = job / "workspace", job / "base.json"
    if reset_review:
        from operations import _linked
        if (not name.startswith("judge-") or job.resolve() != job or os.path.ismount(job)
                or os.path.ismount(work) or not stamp.is_file() or _linked(stamp)):
            raise RepositoryError("只能重置本次运行内有基线记录的验收工作副本")
    compacted = job / "compacted.json"
    if stamp.exists():
        if json.loads(stamp.read_text(encoding="utf-8")) != base_oid:
            raise RepositoryError(f"{name} 已有不同起点的工作副本")
        if compacted.exists():
            record = json.loads(compacted.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or record.get("base") != base_oid:
                raise RepositoryError(f"{name} 的压缩记录与工作副本起点不一致")
            if work.exists():
                # The compactor may have stopped halfway through removal. Keep
                # the remainder identifiable while reconstructing the pinned tree.
                partial = Path(tempfile.mkdtemp(prefix="interrupted-compaction-", dir=job))
                work.replace(partial / "workspace")
        elif not reset_review:
            if not (work / ".git").is_dir() or (name.startswith("judge-") and not _ordinary_checkout(work)):
                raise MissingCheckout(f"{name} 的工作副本缺失")
            return work
    db = _database(run)
    entries = _tree(db, base_oid)
    _safe_links(db, entries)
    with tempfile.TemporaryDirectory(dir=job) as tmp:
        checkout = Path(tmp) / "workspace"
        _git(["init", "--quiet", str(checkout)])
        objects = (checkout / ".git/objects/info/alternates")
        objects.write_bytes(os.fsencode(str(db / "objects")) + b"\n")
        commit = _git(["commit-tree", base_oid, "-m", "AGY task starting snapshot"], db=db).strip().decode()
        _git(["update-ref", "HEAD", commit], cwd=checkout)
        _git(["read-tree", base_oid], cwd=checkout)
        # Stream blobs directly: clean/smudge and checkout EOL conversions would
        # otherwise change the byte-identical starting point of the task.
        proc = subprocess.Popen(["git", "--git-dir", str(db), "cat-file", "--batch"], env=_env(),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=NO_WINDOW)
        try:
            for filename, (mode, oid) in entries.items():
                path = checkout / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                proc.stdin.write(oid.encode() + b"\n")
                proc.stdin.flush()
                header = proc.stdout.readline().split()
                if len(header) != 3 or header[1] != b"blob":
                    raise RepositoryError(f"{filename} 的快照对象损坏")
                remaining = int(header[2])
                if mode == "120000":
                    _create_symlink(os.fsdecode(proc.stdout.read(remaining)), path, filename)
                else:
                    with path.open("wb") as f:
                        while remaining:
                            block = proc.stdout.read(min(remaining, 1024 * 1024))
                            if not block:
                                raise RepositoryError("快照对象意外结束")
                            f.write(block)
                            remaining -= len(block)
                    path.chmod(0o755 if mode == "100755" else 0o644)
                if proc.stdout.read(1) != b"\n":
                    raise RepositoryError("快照对象尾部无效")
        finally:
            proc.stdin.close()
            proc.stdout.close()
            proc.wait()
        if reset_review:
            # Replace the whole isolated checkout, including ignored files and
            # Git metadata, using bytes from the coordinator's immutable tree.
            if os.path.lexists(work):
                work.replace(Path(tmp) / "discarded")
            checkout.replace(work)
        elif work.exists():
            # A previous interruption can occur after atomic rename, before the stamp.
            if _git(["rev-parse", "HEAD^{tree}"], cwd=work).strip().decode() != base_oid:
                raise RepositoryError(f"{name} 工作副本起点不一致")
        else:
            checkout.replace(work)
    _save(stamp, base_oid)
    if reset_review:
        (job / "review-permissions.json").unlink(missing_ok=True)
    if compacted.exists():
        compacted.replace(job / "restored-checkout.json")
    return work


def _review_entries(folder):
    """Walk without following symlinks, even if a reviewer replaced a directory."""
    pending = [folder]
    while pending:
        path = pending.pop()
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode):
            yield path, info
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())


@contextmanager
def protect_review_checkout(folder):
    if os.name == "nt":
        yield
        return
    journal = folder.parent / "review-permissions.json"
    if journal.exists():
        # A detached reviewer can outlive its coordinator. Keep the original
        # modes when resuming an already read-only checkout.
        saved = json.loads(journal.read_text(encoding="utf-8"))
    else:
        saved = {path.relative_to(folder).as_posix():
                 [info.st_dev, info.st_ino, stat.S_IMODE(info.st_mode)]
                 for path, info in _review_entries(folder) if info.st_mode & 0o222}
        _save(journal, saved)
    try:
        for path, info in _review_entries(folder):
            if info.st_mode & 0o222:
                path.chmod(stat.S_IMODE(info.st_mode) & ~0o222)
        yield
    finally:
        for path, info in _review_entries(folder):
            original = saved.get(path.relative_to(folder).as_posix())
            if original and (info.st_dev, info.st_ino) == tuple(original[:2]):
                path.chmod(original[2])
        journal.unlink()


def _ordinary_checkout(folder):
    from operations import _linked
    return all(path.is_dir() and not _linked(path) for path in (folder, folder / ".git"))


def verify_review_checkout(folder, tree):
    """Compare the checkout to raw Git blobs without updating an index or object store."""
    folder = Path(folder).absolute()
    if not _ordinary_checkout(folder):
        raise RepositoryError("验收工作副本缺少独立的 Git 目录")
    if _git(["rev-parse", "HEAD^{tree}"], cwd=folder).strip().decode() != tree:
        raise RepositoryError("验收工作副本与约定的 Git 树不匹配")
    entries = _tree(folder / ".git", tree)
    staged = _git(["--no-optional-locks", "diff-index", "--cached", "--no-renames",
                   "--name-only", "-z", tree, "--"], cwd=folder)
    if staged:
        raise RepositoryError("验收副本的 Git 索引已改变")

    # The tree contains exact filesystem bytes. Git's normal comparisons can
    # normalize line endings or call filters, so hash the Git blob header and
    # the original bytes directly, including the target bytes of symlinks.
    algorithm = "sha1" if len(tree) == 40 else "sha256"
    directories = {parent.as_posix() for name in entries for parent in PurePosixPath(name).parents}
    pending = [folder]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            if path == folder / ".git":
                continue
            name = path.relative_to(folder).as_posix()
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                if (name not in directories or getattr(info, "st_file_attributes", 0)
                        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
                    raise RepositoryError(f"验收副本包含计划外目录或目录连接 {name}")
                pending.append(path)
                continue
            entry = entries.pop(name, None)
            if entry is None:
                raise RepositoryError(f"验收副本有额外文件 {name}")
            mode, expected = entry
            if stat.S_ISLNK(info.st_mode) and mode == "120000":
                target = os.fsencode(os.readlink(path))
                digest = hashlib.new(algorithm, f"blob {len(target)}\0".encode())
                digest.update(target)
            elif stat.S_ISREG(info.st_mode) and mode in ("100644", "100755"):
                # Windows records Git's executable bit in the index verified above.
                if os.name != "nt" and mode != _regular_mode(name, info.st_mode, ()):
                    raise RepositoryError(f"验收副本的可执行权限已改变 {name}")
                digest = hashlib.new(algorithm, f"blob {info.st_size}\0".encode())
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
            else:
                raise RepositoryError(f"验收副本的文件类型已改变 {name}")
            if digest.hexdigest() != expected:
                raise RepositoryError(f"验收副本的文件内容已改变 {name}")
    if entries:
        raise RepositoryError(f"验收副本缺少文件 {next(iter(entries))}")


def review_checkout_intact(run, folder, tree):
    try:
        verify_review_checkout(folder, tree)
    except (OSError, ValueError, RepositoryError):
        return False
    return True


def _changed(before, after):
    return sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))


def _patch(db, base, result, target, paths=()):
    f = tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False)
    temp = Path(f.name)
    try:
        with f:
            _git(["--literal-pathspecs", "diff", "--no-ext-diff", "--no-textconv", "--binary", "--full-index",
                  "--no-renames", base, result, "--", *paths], db=db, output=f)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def collect_task(run, name, base_oid, allowed_files):
    job = _job(run, name)
    db = _database(run)
    allowed = set(map(_safe_name, allowed_files))
    work = checkout_task(run, name, base_oid)
    result = _snapshot(run, work, extra=allowed)
    old, new = _tree(db, base_oid), _tree(db, result)
    _safe_links(db, new)
    unexpected = [n for n in _changed(old, new) if n not in allowed]
    if unexpected:
        raise ScopeExceeded(unexpected, result)
    _patch(db, base_oid, result, job / "changes.patch")
    _save(job / "result.json", {"base": base_oid, "tree": result, "paths": _changed(old, new)})
    return result


def path_key(path):
    return tuple(unicodedata.normalize("NFC", p).casefold() for p in PurePosixPath(path).parts)


def paths_overlap(key, other):
    return key[:len(other)] == other or other[:len(key)] == key


def expansion_evidence(run, work, name, base_oid, outside, assigned):
    """Check additional exact file names against live user data and the original assignments."""
    db = _database(run)
    base, result = _tree(db, base_oid), _tree(db, outside.tree)
    runtime = _relative_runtime(run, work)

    reserved = {path_key(p) for p in assigned}
    if runtime:
        reserved.add(path_key(runtime))
    for path in outside.paths:
        key = path_key(path)
        if any(paths_overlap(key, r) for r in reserved):
            raise ScopeExceeded(outside.paths, outside.tree, f"{path} 与已分工路径或运行目录重叠")
        reserved.add(key)
        previous, proposed = base.get(path), result.get(path)
        if not proposed or proposed[0] == "120000" or previous and previous[0] == "120000":
            raise ScopeExceeded(outside.paths, outside.tree, f"{path} 涉及删除或符号链接")
    _check_expanded_base(run, work, db, base, outside)
    patch = _job(run, name) / ("scope-" + outside.tree + ".patch")
    _patch(db, base_oid, outside.tree, patch, outside.paths)
    return patch


def _check_expanded_base(run, work, db, base, outside):
    initial = _tree(db, json.loads((run / "initial-tree.json").read_text(encoding="utf-8")))
    index_executables = _index_executables(work)
    for path in outside.paths:
        if initial.get(path) != base.get(path) or _entry(work, path, db, index_executables) != base.get(path):
            raise ScopeExceeded(outside.paths, outside.tree, f"{path} 存在工作区变更")
    if git_workspace(work):
        if _index_omits_changes(work, outside.paths):
            raise ScopeExceeded(outside.paths, outside.tree, "Git 索引的 assume-unchanged/skip-worktree 标记隐藏了工作区状态")
        dirty = _git(["--no-optional-locks", "--literal-pathspecs", "status", "--porcelain=v1", "-z",
                      "--untracked-files=all", "--", *outside.paths], cwd=work)
        if dirty:
            raise ScopeExceeded(outside.paths, outside.tree, "待追加的文件存在未提交的用户改动")


def _index_omits_changes(work, paths):
    flags = _git(["--no-optional-locks", "--literal-pathspecs", "ls-files", "-v", "-z", "--", *paths], cwd=work)
    return any(entry and (entry[:1].islower() or entry.startswith(b"S ")) for entry in flags.split(b"\x00"))


def _merged(db, directory, name, base, mine, theirs):
    if mine == theirs or theirs == base:
        return mine
    if mine == base:
        return theirs
    if not all(item and item[0].startswith("100") for item in (base, mine, theirs)):
        raise RepositoryError(f"{name} 的创建、删除、链接或重命名与当前工作区冲突")
    mode = theirs[0] if mine[0] == base[0] else mine[0]
    if mine[1] == base[1] or mine[1] == theirs[1]:
        return [mode, theirs[1]]
    if theirs[1] == base[1]:
        return [mode, mine[1]]
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        paths = [Path(tmp) / side for side in ("current", "base", "worker")]
        for p, item in zip(paths, (mine, base, theirs)):
            with p.open("wb") as f:
                _blob(db, item[1], f)
        merged = Path(tmp) / "merged"
        with merged.open("wb") as out:
            proc = subprocess.run(["git", "merge-file", "-p", *map(str, paths)],
                                  stdout=out, stderr=subprocess.PIPE, env=_env(), creationflags=NO_WINDOW)
        if proc.returncode:
            raise RepositoryError(f"{name} 存在重叠修改或二进制冲突，原文件已保留")
        return [mode, _git_path_oid(db, merged)]


def _live_link(work, name, db, new):
    # Ignored directories do not appear in the tree but may be live symlinks.
    link = _target(db, new)
    resolved = (_rooted(work, name).parent / link).resolve()
    if ((resolved != work and work not in resolved.parents)
            or any(part.casefold() == ".git" for part in resolved.relative_to(work).parts)):
        raise RepositoryError(f"{name} 符号链接的磁盘目标越出工作区")
    return link


def _publish(work, name, db, job, expected, new):
    path = _rooted(work, name)
    current = _entry(work, name, db)
    if current == new:
        return
    if current != expected:
        raise RepositoryError(f"{name} 在交付准备后被修改，请检查合并冲突")
    if new is None:
        path.unlink()
        _sync_directory(path.parent)
        return
    created_dirs = []
    parent = path.parent
    while not parent.exists():
        created_dirs.append(parent)
        parent = parent.parent
    path.parent.mkdir(exist_ok=True, parents=True)
    for directory in reversed(created_dirs):
        _sync_directory(directory.parent)
    # Keeping interrupted staging writes inside the run also prevents stray
    # untracked files in the user's project. Atomic rename requires one volume.
    staging = job if job.stat().st_dev == path.parent.stat().st_dev else path.parent
    with tempfile.TemporaryDirectory(dir=staging, prefix=".agy-publish-") as tmp:
        p = Path(tmp) / "content"
        if new[0] == "120000":
            _create_symlink(_live_link(work, name, db, new), p, name)
        else:
            permissions = ((path.stat().st_mode & 0o777) if current and current[0].startswith("100")
                           else 0o600)
            with p.open("wb") as out:
                _blob(db, new[1], out)
                # Git tracks one executable bit and drops ACL/permission detail.
                # Never grant execute to a role with no read access to this file.
                execute = (permissions & 0o444) >> 2
                p.chmod((permissions | execute) if new[0] == "100755" else (permissions & ~0o111))
                out.flush()
                os.fsync(out.fileno())
        if expected is None:
            if os.name == "nt":
                os.rename(p, path)  # Windows atomically rejects an existing destination.
            else:
                os.link(p, path, follow_symlinks=False)
        else:
            if _entry(work, name, db) != expected:
                raise RepositoryError(f"{name} 在写入前被修改")
            os.replace(p, path)
        _sync_directory(path.parent)


@contextmanager
def _publication_lock(work):
    work = Path(work).resolve(strict=True)
    info = work.stat()
    key = f"{info.st_dev}:{info.st_ino}" if info.st_ino else os.path.normcase(str(work))
    owner = str(os.getuid()) if hasattr(os, "getuid") else "user"
    directory = Path(tempfile.gettempdir()) / ("agy-publication-locks-" + owner)
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or (hasattr(os, "getuid") and directory.stat().st_uid != os.getuid()):
        raise RepositoryError("工作区发布锁目录的所有者或路径异常")
    path = directory / hashlib.sha256(key.encode()).hexdigest()
    with path.open("a") as handle, exclusive(handle):
        yield


def _conflict(run, work, job, filename, base_oid, tree_oid, base, mine, theirs, error, journal=False):
    info = {"path": filename, "workspace": str(work), "job": job.name,
            "base_tree": base_oid, "task_tree": tree_oid, "base": base, "current": mine, "worker": theirs}
    if journal:
        info["origin"] = "pending-publication"
    signature = hashlib.sha256(json.dumps(info, ensure_ascii=True, sort_keys=True).encode()).hexdigest()
    directory = job / "conflicts" / signature
    directory.mkdir(parents=True, exist_ok=True)
    _save(directory / "conflict.json", info)
    db = _database(run)
    decision = directory / "decision.json"
    if decision.exists():
        selected = json.loads(decision.read_text(encoding="utf-8"))
        if selected.get("conflict") != signature:
            raise RepositoryError("人工解决记录与当前的冲突版本不一致")
        item = selected["result"]
        if item is not None:
            if (not isinstance(item, list) or len(item) != 2 or item[0] not in ("100644", "100755", "120000")
                    or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", item[1])
                    or _git(["cat-file", "-t", item[1]], db=db).strip() != b"blob"):
                raise RepositoryError("人工解决结果不再是有效的文件对象")
        return item
    for side in ("base", "current", "worker"):
        ref = info[side]
        if ref:
            with (directory / side).open("wb") as out:
                _blob(db, ref[1], out)
    raise RepositoryError(f"{error}。三份版本和冲突说明见 {directory}。可用 "
                          f"repository.py resolve \"{directory}\" --from-file <合并好的文件>，再恢复任务。")


def resolve(conflict_dir, choice, source=None):
    """Record a scoped, explicit decision. Publishing remains the workflow's responsibility."""
    directory = Path(conflict_dir).resolve(strict=True)
    info = json.loads((directory / "conflict.json").read_text(encoding="utf-8"))
    if directory.parent.name != "conflicts" or directory.parents[2].name != "repo-tasks":
        raise RepositoryError("不是工单生成的冲突材料目录")
    run = directory.parents[3]
    job = _job(run, info["job"])
    signature = hashlib.sha256(json.dumps(info, ensure_ascii=True, sort_keys=True).encode()).hexdigest()
    if directory != job / "conflicts" / signature:
        raise RepositoryError("冲突材料的签名或工单归属不一致")
    db = _database(run)
    work = Path(info["workspace"]).resolve(strict=True)
    name = _safe_name(info["path"])
    shipped = json.loads((job / "result.json").read_text(encoding="utf-8"))
    if (shipped["base"] != info["base_tree"] or shipped["tree"] != info["task_tree"]
            or name not in shipped["paths"]):
        raise RepositoryError("冲突不属于该工单的已收集变更")
    with _publication_lock(work):
        if info.get("origin") == "pending-publication":
            progress = json.loads((job / "apply.json").read_text(encoding="utf-8"))
            entry = progress["files"].get(name, {})
            if (name in progress["applied"] or (progress["base"], progress["tree"]) != (shipped["base"], shipped["tree"])
                    or entry.get("was") != info["base"] or entry.get("new") != info["worker"]):
                raise RepositoryError("待交付文件的合并记录已改变，请刷新冲突材料")
        elif (_tree(db, shipped["base"]).get(name) != info["base"]
              or _tree(db, shipped["tree"]).get(name) != info["worker"]):
            raise RepositoryError("冲突材料与工单原始版本不一致")
        if _entry(work, name, db) != info["current"]:
            raise RepositoryError("当前文件已改变，请恢复任务获取新版冲突材料")
        if choice == "from-file":
            path = Path(source)
            if path.is_symlink() or not path.is_file():
                raise RepositoryError("解决文件必须是普通文件")
            mode = _regular_mode(name, path.stat().st_mode, _index_executables(work, name))
            value = [mode, _git_path_oid(db, path.resolve())]
        elif choice == "keep-current":
            value = info["current"]
        elif choice == "take-worker":
            value = info["worker"]
        elif choice == "delete":
            value = None
        else:
            raise RepositoryError("未知的人工解决方式")
        if value:
            _git(["update-ref", "refs/agy/resolutions/" + signature, value[1]], db=db)
        _save(directory / "decision.json", {"conflict": signature, "result": value, "choice": choice})


def apply_task(run, work, name, base_oid, result_oid, *, expanded=()):
    """Serialize publication across runs sharing the workspace, including resume."""
    with _publication_lock(work):
        if expanded and not (_job(run, name) / "apply.json").exists():
            db = _database(run)
            _check_expanded_base(run, work, db, _tree(db, base_oid), ScopeExceeded(expanded, result_oid))
        return _apply_locked(run, work, name, base_oid, result_oid, expanded)


def _apply_locked(run, work, name, base_oid, result_oid, expanded=()):
    job = _job(run, name)
    db = _database(run)
    work = Path(work).resolve()
    index_executables = _index_executables(work)
    journal = job / "apply.json"
    if journal.exists():
        record = json.loads(journal.read_text(encoding="utf-8"))
        if (record["base"], record["tree"]) != (base_oid, result_oid):
            raise RepositoryError(f"{name} 的交付记录属于另一版变更")
    else:
        base, result = _tree(db, base_oid), _tree(db, result_oid)
        edits = {}
        for filename in _changed(base, result):
            mine = _entry(work, filename, db, index_executables)
            if filename in expanded and mine != base.get(filename):
                raise RepositoryError(f"{filename} 在核验追加范围后发生变化，请保留用户修改并重新核对")
            try:
                new = _merged(db, job, filename, base.get(filename), mine, result.get(filename))
            except RepositoryError as error:
                new = _conflict(run, work, job, filename, base_oid, result_oid,
                                base.get(filename), mine, result.get(filename), error)
            edits[filename] = {"was": mine, "new": new}
        if any(e["new"] and e["new"][0] == "120000" for e in edits.values()):
            resulting = _tree(db, capture(run, work))
            for n, edit in edits.items():
                if edit["new"]:
                    resulting[n] = edit["new"]
                else:
                    resulting.pop(n, None)
            _safe_links(db, resulting)
        record = {"base": base_oid, "tree": result_oid, "files": edits, "applied": []}
        _save(journal, record)
    pending = set(record["files"]) - set(record["applied"])
    remaining_grants = [p for p in expanded if p in pending and
                        _entry(work, p, db, index_executables) != record["files"][p]["new"]]
    if remaining_grants and git_workspace(work):
        if _index_omits_changes(work, remaining_grants):
            raise RepositoryError("追加文件的 Git 索引标记隐藏了工作区改动，请先核实该文件")
        staged = _git(["--no-optional-locks", "--literal-pathspecs", "diff", "--cached",
                       "--name-only", "-z", "--", *remaining_grants], cwd=work)
        if staged:
            raise RepositoryError("待发布的追加文件已有 Git 暂存改动，请先处理暂存状态后恢复")
    for filename, edit in record["files"].items():
        current = _entry(work, filename, db, index_executables)
        if filename in record["applied"]:
            if current != edit["new"]:
                if not pending and filename not in record.get("post_delivery", {}):
                    raise RepositoryError(f"{filename} 在交付后已改变，保留用户的修改")
                # Already delivered files belong to the live project. Preserve
                # later edits while recovering the *other* files in this unit.
                record.setdefault("post_delivery", {})[filename] = current
                _save(journal, record)
        elif current not in (edit["was"], edit["new"]):
            try:
                if filename in expanded:
                    raise RepositoryError(f"{filename} 在范围审批后被修改，需要明确选择合并版本")
                merged = _merged(db, job, filename, edit["was"], current, edit["new"])
            except RepositoryError as error:
                merged = _conflict(run, work, job, filename, base_oid, result_oid,
                                   edit["was"], current, edit["new"], error, journal=True)
            edit.update(was=current, new=merged)
            _save(journal, record)
        if filename in pending and edit["new"]:
            mode = edit["new"][0]
            if mode == "120000":
                _live_link(work, filename, db, edit["new"])
            elif os.name == "nt" and mode != _regular_mode(filename, 0, index_executables):
                raise RepositoryError(f"{filename} 的交付需要 Git 文件模式 {mode}。请先在目标项目的 Git 索引中设置该模式再恢复。")
    scope_file = Path(run) / "repository-scope.json"
    if scope_file.is_file():
        scope = json.loads(scope_file.read_text(encoding="utf-8"))
        if scope["workspace"] == str(work):
            tracked = sorted(set(scope["delivered"]) | record["files"].keys())
            if tracked != scope["delivered"]:
                _save(scope_file, dict(scope, delivered=tracked))
    for filename, edit in record["files"].items():
        if filename not in record["applied"]:
            _publish(work, filename, db, job, edit["was"], edit["new"])
            record["applied"].append(filename)
            _save(journal, record)
    return list(record["files"])


def project_context(work, run=None):
    work = Path(work).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        db = _database(tmp)
        files = _names(work, db, _relative_runtime(run, work))
    priority = {"package.json", "pyproject.toml", "Cargo.toml", "go.mod", "pom.xml", "README.md",
                "Makefile", "requirements.txt", "AGENTS.md"}
    manifests = sorted((n for n in files if Path(n).name in priority), key=lambda n: (n.count("/"), n))
    snippets = {}
    for name in manifests[:4]:
        p = _rooted(work, name)
        if not p.is_symlink() and p.is_file():
            with p.open("rb") as f:
                snippets[name] = f.read(800).decode("utf-8", errors="replace")
    return json.dumps({"file_count": len(files), "sample_paths": files[:65], "manifests": manifests[:35],
                       "manifest_excerpts": snippets}, ensure_ascii=False)[:9000]


def review_evidence(run, work, initial_oid, current_oid, planned_paths):
    """A bounded prompt summary whose full manifest, diff and immutable trees stay on disk."""
    db = _database(run)
    before, after = _tree(db, initial_oid), _tree(db, current_oid)
    paths = _changed(before, after)
    allowed = set(planned_paths)
    outside = [p for p in paths if p not in allowed]
    directory = Path(run).resolve() / "repo-evidence" / (initial_oid + "-" + current_oid)
    directory.mkdir(parents=True, exist_ok=True)
    manifest, patch = directory / "manifest.json", directory / "changes.patch"
    _save(manifest, {"base_tree": initial_oid, "tree": current_oid,
                     "changes": [{"path": n, "before": before.get(n), "after": after.get(n),
                                  "planned": n in allowed} for n in paths]})
    _patch(db, initial_oid, current_oid, patch)
    with patch.open("rb") as f:
        excerpt = f.read(1800).decode("utf-8", errors="replace")
    return {"base_tree": initial_oid, "tree": current_oid, "changed_count": len(paths),
            "paths": paths[:30], "unplanned_count": len(outside), "unplanned_paths": outside[:15],
            "manifest": str(manifest), "patch": str(patch), "diff_excerpt": excerpt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理原生交付的三方合并冲突。")
    sub = parser.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser("resolve", help="保存人工决定，继续 --resume 时交付")
    cmd.add_argument("conflict_dir", type=Path)
    choices = cmd.add_mutually_exclusive_group(required=True)
    choices.add_argument("--from-file", type=Path)
    for flag in ("keep-current", "take-worker", "delete"):
        choices.add_argument("--" + flag, action="store_const", const=flag, dest="choice")
    args = parser.parse_args()
    try:
        resolve(args.conflict_dir, "from-file" if args.from_file else args.choice, args.from_file)
        print("已记录人工解决决定。恢复原运行后，程序将再次核对版本并交付。")
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
