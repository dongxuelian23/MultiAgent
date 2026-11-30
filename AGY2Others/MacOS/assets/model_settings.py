"""Read user choices from the editable Markdown table or a JSON override."""

import json
import re


PHASES = {"讨论": "plan", "实际运行": "work", "最后检查": "review"}
PEERS = {"agy": "agy", "codex": "codex", "qodercn": "qoder", "qoder": "qoder"}
HEADER = {"阶段", "执行方", "模型", "思考程度"}
HEADER_ALIASES = {"模型ID": "模型", "推理强度": "思考程度", "思考强度": "思考程度"}
FALLBACK = "候补模型"
TABLE_START = "<!-- agy:models:start -->"
TABLE_END = "<!-- agy:models:end -->"


def _cells(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [value.strip().strip("`").strip() for value in line.split("|")]


def _table_region(path, lines):
    # Blank out fenced examples without changing the source line numbers in errors.
    fence = None
    for i, line in enumerate(lines):
        opening = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence is not None:
            if opening and opening[1].startswith(fence) and not opening[2].strip():
                fence = None
            lines[i] = ""
        elif opening:
            fence = opening[1]
            lines[i] = ""
        elif line.startswith(("    ", "\t")):
            lines[i] = ""
    starts = [i for i, line in enumerate(lines) if line.strip() == TABLE_START]
    ends = [i for i, line in enumerate(lines) if line.strip() == TABLE_END]
    if starts or ends:
        if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
            raise ValueError(f"{path} 的模型表起止注释须各出现一次，并依次放在表格前后")
        return starts[0] + 1, ends[0], True

    # Older guides can have a titled section or just one configuration table.
    for i, line in enumerate(lines):
        if re.fullmatch(r" {0,3}##[ \t]+模型设置(?:[ \t]+#+)?[ \t]*", line):
            end = next((n for n in range(i + 1, len(lines))
                        if re.match(r"^ {0,3}#{1,2}(?:\s|$)", lines[n])), len(lines))
            return i + 1, end, True
    return 0, len(lines), False


def _table(path, peers):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    first, end, scoped = _table_region(path, lines)
    tables = []
    for i in range(first, end - 1):
        line = lines[i]
        if "|" not in line:
            continue
        # Markdown emphasis and visual spacing in column labels carry no configuration meaning.
        cols = ["".join(cell.strip("*_` ").split()) for cell in _cells(line)]
        cols = [HEADER_ALIASES.get(col, col) for col in cols]
        rule = _cells(lines[i + 1])
        separator = bool(rule) and all(re.fullmatch(r":?-+:?", v) for v in rule)
        if scoped and separator and not HEADER.issubset(cols):
            raise ValueError(f"{path} 第 {i+1} 行的模型表缺少列：{'、'.join(sorted(HEADER - set(cols)))}")
        if HEADER.issubset(cols):
            if len(cols) != len(set(cols)) or set(cols) - (HEADER | {FALLBACK}):
                raise ValueError(f"{path} 第 {i+1} 行有重复或无法识别的模型配置列")
            if len(rule) != len(cols) or not separator:
                raise ValueError(f"{path} 第 {i+2} 行需要 Markdown 表格分隔线")
            tables.append((i+2, cols))
            if scoped:
                break
    if len(tables) != 1:
        raise ValueError(f"{path} 需要一张带有阶段、执行方、模型、思考程度列的模型配置表")
    start, cols = tables[0]
    data = {}
    i = start
    while i < end:
        if not lines[i].strip():
            # Editors sometimes insert a blank line between data rows. A second
            # table or a paragraph after this one still belongs to the guide.
            while i < end and not lines[i].strip():
                i += 1
            if i == end:
                break
            following = _cells(lines[i])
            starts_new_table = (i + 1 < end and "|" in lines[i + 1] and
                                all(re.fullmatch(r":?-+:?", c) for c in _cells(lines[i + 1])))
            if starts_new_table or (not lines[i].lstrip().startswith("|") and len(following) != len(cols)):
                break
        if "|" not in lines[i]:
            break
        values = _cells(lines[i])
        if len(values) != len(cols):
            raise ValueError(f"{path} 第 {i+1} 行的配置列数不匹配")
        row = dict(zip(cols, values))
        phase = PHASES.get(row["阶段"])
        peer = peers.get(row["执行方"].lower())
        if phase is None or peer is None:
            raise ValueError(f"{path} 第 {i+1} 行的阶段或执行方无效")
        phase_data = data.setdefault(phase, {})
        if peer in phase_data:
            raise ValueError(f"{path} 第 {i+1} 行重复设置了 {row['阶段']} / {row['执行方']}")
        options = {"model": row["模型"], "effort": row["思考程度"]}
        if row.get(FALLBACK, "") not in ("", "自动"):
            options["fallback_models"] = [m.strip() for m in re.split(r"[,，、]", row[FALLBACK])]
        phase_data[peer] = options
        i += 1
    if not data and any(line.strip() == TABLE_START for line in lines):
        raise ValueError(f"{path} 第 {start} 行之后未找到模型设置行；如需自动选择，可在模型栏填「自动」")
    return data


def load_models(guide, override=None, providers=()):
    """Leave blank settings unset. Registered provider IDs may also appear as table rows."""
    peers = dict(PEERS)
    peers.update((p.lower(), p) for p in providers)
    if override is None:
        data = _table(guide, peers)
    else:
        try:
            data = json.loads(override.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{override} 第 {exc.lineno} 行第 {exc.colno} 列的模型 JSON 无效") from exc
    if not isinstance(data, dict):
        raise ValueError("模型设置需要按 plan、work、review 分组")
    result = {}
    for phase, options_by_peer in data.items():
        if phase not in PHASES.values() or not isinstance(options_by_peer, dict):
            raise ValueError(f"模型设置中的阶段无效：{phase}")
        for peer, options in options_by_peer.items():
            if peer not in peers.values() or not isinstance(options, dict):
                raise ValueError(f"模型设置中的执行方或参数无效：{phase}.{peer}")
            if set(options) - {"model", "effort", "fallback_models"}:
                raise ValueError(f"{phase}.{peer} 中有无法识别的设置")
            chosen = {}
            for key in ("model", "effort"):
                value = options.get(key)
                if value is None:
                    continue
                if not isinstance(value, str):
                    raise ValueError(f"{phase}.{peer}.{key} 需要填写文字")
                if value.strip() not in ("", "自动"):
                    chosen[key] = value.strip()
            if "fallback_models" in options:
                backups = options["fallback_models"]
                if not isinstance(backups, list) or not all(isinstance(v, str) and v.strip() for v in backups):
                    raise ValueError(f"{phase}.{peer}.fallback_models 需要模型名称列表")
                chosen["fallback_models"] = list(dict.fromkeys(v.strip() for v in backups))
            if chosen:
                result.setdefault(phase, {})[peer] = chosen
    return result


def disabled_workers(state):
    if state.get("work_order_version") != 2:
        return set()
    # AGY coordinates work. This setting controls the peers who receive implementation tickets.
    return {peer for peer, options in state.get("models", {}).get("work", {}).items()
            if peer != "agy" and options.get("model") == "不使用"}


def _catalog_id(value, peer, effort, models):
    if value in models:
        return value
    display = re.sub(r"[\s-]+", "-", value.casefold())
    matches = [model for model in models if model.casefold() == display]
    if not matches and peer == "agy" and effort:
        # AGY lists a separate Gemini model ID for each reasoning level.
        family = rf"gemini-[0-9]+(?:\.[0-9]+)*-{re.escape(display)}-{re.escape(effort)}"
        matches = [model for model in models if re.fullmatch(family, model, re.IGNORECASE)]
    return matches[0] if len(matches) == 1 else value


def resolve_models(settings, limits, *, disabled_work_peers=(), allow_display_names=True):
    """Resolve built-in display spellings against the CLI catalogs before dispatch."""
    if not allow_display_names:
        validate_models(settings, limits, disabled_work_peers=disabled_work_peers)
        return settings
    resolved = {}
    for stage, providers in settings.items():
        resolved[stage] = {}
        for peer, options in providers.items():
            chosen = dict(options)
            resolved[stage][peer] = chosen
            if peer not in PEERS.values() or (stage == "work" and peer in disabled_work_peers):
                continue
            effort = (options.get("effort") or "").casefold()
            if effort == "extra high":
                effort = "xhigh"
            if effort in ("low", "medium", "high", "xhigh", "max", "ultra"):
                chosen["effort"] = effort
            catalog = limits.get(peer) or {}
            models = catalog.get("models")
            if not catalog.get("catalog_complete") or not isinstance(models, list):
                continue
            if options.get("model"):
                chosen["model"] = _catalog_id(options["model"], peer, effort, models)
            if "fallback_models" in options:
                chosen["fallback_models"] = list(dict.fromkeys(
                    _catalog_id(model, peer, effort, models) for model in options["fallback_models"]))
    validate_models(resolved, limits, disabled_work_peers=disabled_work_peers)
    return resolved


def validate_models(settings, limits, *, disabled_work_peers=()):
    """Reject a mismatch only when a current probe returned a complete catalog or effort list."""
    for stage, providers in settings.items():
        for peer, options in providers.items():
            if stage == "work" and peer in disabled_work_peers:
                continue
            info = limits.get(peer) or {}
            models = info.get("models")
            effort = options.get("effort")
            efforts = info.get("efforts", {})
            generic = efforts.get("*")
            if effort and generic and effort not in generic:
                raise ValueError(f"{stage}.{peer} 的思考程度 {effort!r} 无效，可用值 {', '.join(generic)}")
            candidates = [options.get("model"), *options.get("fallback_models", [])]
            rejected = []
            for model in candidates:
                if not model:
                    # A provider-assigned default is viable unless the CLI declared its effort invalid.
                    break
                if info.get("catalog_complete") and isinstance(models, list) and model not in models:
                    rejected.append(f"模型 {model!r} 不在当前 CLI 的可用清单")
                    continue
                levels = efforts.get(model)
                if effort and levels and effort not in levels:
                    rejected.append(f"模型 {model!r} 支持的思考程度为 {', '.join(levels)}")
                    continue
                break
            else:
                raise ValueError(f"{stage}.{peer} 没有适用的模型：{'；'.join(rejected)}")
