"""Evidence-first planning and grading for bounded paper reproduction tasks."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from internal.attachments import ParsedArtifact
from internal.sandbox import SANDBOX_MAX_COMMAND_CHARS, SandboxPolicySnapshot


_CODE_URL = re.compile(
    r"https?://(?:www\.)?(?:github\.com|gitlab\.com|codeberg\.org)/[^\s<>()\[\]{}\"']+",
    re.I,
)
_URL = re.compile(r"https?://[^\s<>()\[\]{}\"']+", re.I)
_DOI = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Z0-9]+\b", re.I)
_METRIC = re.compile(
    r"\b(accuracy|precision|recall|f1(?:-score)?|mrr|ndcg|map|auc|"
    r"psnr|ssim|bleu|rouge(?:-[12l])?|perplexity|loss)\b"
    r"[^0-9]{0,30}(-?\d+(?:\.\d+)?)\s*(%)?",
    re.I,
)
_VERSION = re.compile(
    r"\b(python|pytorch|torch|tensorflow|cuda|cudnn|numpy|scipy|transformers)"
    r"\s*(?:version|v|==|>=|=)?\s*(\d+(?:\.\d+){0,3})\b",
    re.I,
)
_COMMAND_PREFIXES = (
    "python ",
    "python3 ",
    "pip ",
    "pip3 ",
    "conda ",
    "bash ",
    "sh ",
    "torchrun ",
    "accelerate ",
)


@dataclass
class PaperAnalysis:
    filename: str
    sha256: str
    parser: str
    title: str
    text_chars: int
    code_urls: List[str] = field(default_factory=list)
    dataset_urls: List[str] = field(default_factory=list)
    dois: List[str] = field(default_factory=list)
    mentioned_commands: List[str] = field(default_factory=list)
    environment: Dict[str, str] = field(default_factory=dict)
    expected_metrics: Dict[str, float] = field(default_factory=dict)
    metric_units: Dict[str, str] = field(default_factory=dict)
    evidence_locators: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReproductionPlan:
    status: str
    checks: List[Dict[str, Any]]
    commands: List[str]
    expected_metrics: Dict[str, float]
    tolerance: float
    execution_policy: Dict[str, Any]
    limitations: List[str]

    @property
    def executable(self) -> bool:
        return self.status == "ready"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def analyze_paper(artifact: ParsedArtifact) -> PaperAnalysis:
    text = str(artifact.text or "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = next((line for line in lines if 4 <= len(line) <= 240), artifact.filename)
    all_urls = _dedupe(_clean_url(item) for item in _URL.findall(text))
    code_urls = _dedupe(_clean_url(item) for item in _CODE_URL.findall(text))
    dataset_urls = [
        url for url in all_urls
        if any(marker in url.casefold() for marker in (
            "kaggle.com", "huggingface.co/datasets", "zenodo.org", "figshare.com",
            "data.", "/dataset", "/datasets",
        ))
    ]
    commands = []
    for line in lines:
        candidate = line.lstrip("$> ").strip()
        lowered = candidate.casefold()
        positions = [lowered.find(prefix) for prefix in _COMMAND_PREFIXES if lowered.find(prefix) >= 0]
        if positions:
            command = candidate[min(positions):][:SANDBOX_MAX_COMMAND_CHARS]
            if not re.match(r"(?i)^python\s+\d+(?:\.\d+)*\b", command):
                commands.append(command)

    metrics: Dict[str, float] = {}
    metric_units: Dict[str, str] = {}
    for name, raw_value, percent in _METRIC.findall(text):
        key = name.casefold().replace("-score", "")
        value = float(raw_value)
        metrics[key] = value
        metric_units[key] = "%" if percent else "absolute"

    environment: Dict[str, str] = {}
    for name, version in _VERSION.findall(text):
        environment[name.casefold()] = version

    locators: Dict[str, List[Dict[str, Any]]] = {
        "code": [],
        "dataset": [],
        "metric": [],
        "environment": [],
    }
    for element in artifact.elements:
        body = str(element.text or "")
        locator = dict(element.locator)
        if _CODE_URL.search(body):
            locators["code"].append(locator)
        if any(url in body for url in dataset_urls):
            locators["dataset"].append(locator)
        if _METRIC.search(body):
            locators["metric"].append(locator)
        if _VERSION.search(body):
            locators["environment"].append(locator)

    warnings = list(artifact.warnings)
    if not code_urls:
        warnings.append("论文文本中未找到可验证的代码仓库地址")
    if not dataset_urls:
        warnings.append("论文文本中未找到明确的数据集地址")
    if not metrics:
        warnings.append("论文文本中未抽取到可用于结果对比的量化指标")
    return PaperAnalysis(
        filename=artifact.filename,
        sha256=artifact.sha256,
        parser=artifact.parser,
        title=title,
        text_chars=len(text),
        code_urls=code_urls,
        dataset_urls=dataset_urls,
        dois=_dedupe(_DOI.findall(text)),
        mentioned_commands=_dedupe(commands)[:20],
        environment=environment,
        expected_metrics=metrics,
        metric_units=metric_units,
        evidence_locators={key: value[:20] for key, value in locators.items()},
        warnings=_dedupe(warnings),
    )


def build_reproduction_plan(
    analysis: PaperAnalysis,
    *,
    commands: Sequence[str] = (),
    expected_metrics: Mapping[str, Any] | None = None,
    confirm_execution: bool = False,
    tolerance: float = 0.05,
    execution_policy: Mapping[str, Any] | None = None,
) -> ReproductionPlan:
    cleaned_commands = _clean_commands(commands)
    expected = _normalize_metrics(expected_metrics or analysis.expected_metrics)
    checks = [
        _check("source_text", analysis.text_chars >= 200, "论文正文可读取"),
        _check("code_reference", bool(analysis.code_urls), "存在可验证的代码仓库地址"),
        _check("expected_metrics", bool(expected), "存在可比较的目标指标"),
        _check("user_commands", bool(cleaned_commands), "用户提供了待执行命令"),
        _check("explicit_approval", bool(confirm_execution), "用户确认执行受限沙箱命令"),
    ]
    hard_blocked = not checks[0]["passed"] or not checks[1]["passed"]
    if hard_blocked:
        status = "blocked"
    elif not expected or not cleaned_commands:
        status = "needs_input"
    elif not confirm_execution:
        status = "approval_required"
    else:
        status = "ready"
    sandbox_policy = SandboxPolicySnapshot.from_obj().to_dict()
    sandbox_policy.update(dict(execution_policy or {}))
    policy = {
        "command_source": "user_supplied_only",
        "paper_extracted_commands_auto_execute": False,
        "network": "disabled" if sandbox_policy["network_disabled"] else "enabled",
        "filesystem": "read_only_root" if sandbox_policy["read_only_rootfs"] else "writable_root",
        "max_commands": 3,
        "max_command_chars": int(sandbox_policy["max_command_chars"]),
        "max_timeout_seconds_per_command": int(sandbox_policy["timeout_s"]),
        "max_output_chars": int(sandbox_policy["max_output"]),
        "memory_mb": int(sandbox_policy["memory_mb"]),
        "cpu_percent": int(sandbox_policy["cpu_percent"]),
        "max_pids": int(sandbox_policy["max_pids"]),
        "backend": str(sandbox_policy["backend"]),
        "requires_explicit_approval": True,
    }
    return ReproductionPlan(
        status=status,
        checks=checks,
        commands=cleaned_commands,
        expected_metrics=expected,
        tolerance=max(0.0, min(float(tolerance or 0.05), 1.0)),
        execution_policy=policy,
        limitations=[
            "当前工作流不会自动克隆或执行论文中出现的仓库与命令。",
            "需要用户提供已审查的最小执行命令；GPU、私有数据和许可证依赖需单独配置。",
            "指标对比只能验证给定输出，不能替代对训练过程、随机种子和统计显著性的人工复核。",
        ],
    )


def parse_observed_metrics(stdout: str) -> Dict[str, float]:
    lines = [line.strip() for line in str(stdout or "").splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return _normalize_metrics(value)
    return {}


def compare_metrics(
    expected: Mapping[str, Any],
    observed: Mapping[str, Any],
    *,
    tolerance: float = 0.05,
) -> Dict[str, Any]:
    expected_values = _normalize_metrics(expected)
    observed_values = _normalize_metrics(observed)
    rows = []
    all_passed = bool(expected_values)
    for key, target in sorted(expected_values.items()):
        actual = observed_values.get(key)
        if actual is None:
            rows.append({"metric": key, "expected": target, "observed": None, "passed": False, "error": None})
            all_passed = False
            continue
        scale = max(abs(target), 1e-12)
        relative_error = abs(actual - target) / scale
        passed = math.isfinite(actual) and relative_error <= max(0.0, float(tolerance))
        rows.append({
            "metric": key,
            "expected": target,
            "observed": actual,
            "passed": passed,
            "error": round(relative_error, 8),
        })
        all_passed = all_passed and passed
    return {
        "passed": all_passed,
        "tolerance": max(0.0, float(tolerance)),
        "metrics": rows,
        "missing_observed": sorted(set(expected_values) - set(observed_values)),
        "unexpected_observed": sorted(set(observed_values) - set(expected_values)),
    }


def render_reproduction_report(
    analysis: PaperAnalysis,
    plan: ReproductionPlan,
    *,
    executions: Iterable[Mapping[str, Any]] = (),
    comparison: Mapping[str, Any] | None = None,
) -> str:
    checks = "\n".join(
        f"- [{'x' if row['passed'] else ' '}] {row['label']}"
        for row in plan.checks
    )
    commands = "\n".join(f"{index}. `{command}`" for index, command in enumerate(plan.commands, 1)) or "未提供"
    execution_rows = list(executions)
    execution_text = "\n".join(
        f"- 命令 {index}: exit={row.get('exit_code')} backend={row.get('backend')} duration={row.get('duration_ms')}ms"
        for index, row in enumerate(execution_rows, 1)
    ) or "未执行"
    metric_rows = []
    for row in (comparison or {}).get("metrics", []) if isinstance(comparison, Mapping) else []:
        metric_rows.append(
            f"| {row.get('metric')} | {row.get('expected')} | {row.get('observed')} | "
            f"{'通过' if row.get('passed') else '未通过'} |"
        )
    metrics = (
        "| 指标 | 论文/用户目标 | 观测值 | 结论 |\n| --- | ---: | ---: | --- |\n"
        + "\n".join(metric_rows)
        if metric_rows else "暂无可比较结果"
    )
    return f"""# 论文复现审计报告

## 来源

- 文件：`{analysis.filename}`
- 标题：{analysis.title}
- SHA-256：`{analysis.sha256}`
- 解析器：`{analysis.parser}`

## Readiness

- 状态：`{plan.status}`
{checks}

代码仓库：{", ".join(analysis.code_urls) or "未发现"}

数据集：{", ".join(analysis.dataset_urls) or "未发现"}

## 用户审查后的执行命令

{commands}

## 沙箱执行

{execution_text}

## 指标对比

{metrics}

## 边界

{chr(10).join(f"- {item}" for item in plan.limitations)}
"""


def _check(name: str, passed: bool, label: str) -> Dict[str, Any]:
    return {"name": name, "passed": bool(passed), "label": label}


def _clean_commands(commands: Sequence[str]) -> List[str]:
    values = []
    for raw in commands or ():
        command = re.sub(r"\s+", " ", str(raw or "")).strip()
        if not command:
            continue
        if len(command) > SANDBOX_MAX_COMMAND_CHARS:
            raise ValueError(f"单条复现命令不能超过 {SANDBOX_MAX_COMMAND_CHARS} 字符")
        values.append(command)
    values = _dedupe(values)
    if len(values) > 3:
        raise ValueError("单次复现最多允许 3 条用户审查后的命令")
    return values


def _normalize_metrics(value: Mapping[str, Any]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for raw_key, raw_value in (value or {}).items():
        key = str(raw_key or "").strip().casefold()
        if not key or isinstance(raw_value, bool):
            continue
        try:
            number = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result[key] = number
    return result


def _clean_url(value: str) -> str:
    return str(value or "").rstrip(".,;:)")


def _dedupe(values: Iterable[Any]) -> List[Any]:
    result = []
    seen = set()
    for value in values:
        if value in ("", None):
            continue
        key = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result
