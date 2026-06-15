from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml


@dataclass(frozen=True)
class WorkflowSpec:
    """人工预设的做题流程：只描述步骤和字段，不承载具体标注判分规则。"""

    path: Path
    data: dict[str, Any]
    manual_path: Path | None = None
    manual_text: str = ""
    source_manual_path: Path | None = None
    source_manual_text: str = ""
    rules_path: Path | None = None
    rules_text: str = ""
    reason_style_path: Path | None = None
    reason_style_text: str = ""
    personal_reason_style_path: Path | None = None
    personal_reason_style_text: str = ""
    learned_patterns_path: Path | None = None
    learned_patterns_text: str = ""

    @property
    def task_type(self) -> str:
        return str(self.data.get("task_type") or self.path.stem)

    def requires_evidence_before_answer(self) -> bool:
        """判断流程里是否声明：填写结论/理由前必须先检查产物证据。"""
        for step in self.data.get("steps") or []:
            if not isinstance(step, dict):
                continue
            action = str(step.get("action") or "")
            if action in {"inspect_artifacts", "open_model_compare"}:
                if step.get("required_before_answer", True):
                    return True
            if step.get("required_before_answer") is True:
                return True
        return False

    def requires_detailed_comparison_before_answer(self) -> bool:
        """判断流程里是否声明：填写结论/理由前必须先完成逐项比较。"""
        for step in self.data.get("steps") or []:
            if not isinstance(step, dict):
                continue
            if str(step.get("action") or "") == "record_visual_comparison":
                return bool(step.get("required_before_answer", True))
        return False

    def allows_auto_submit(self) -> bool | None:
        """读取流程配置里的提交策略；None 表示不覆盖命令行默认值。"""
        submit = self.data.get("submit") or {}
        if not isinstance(submit, dict) or "allow_auto_submit" not in submit:
            return None
        return bool(submit.get("allow_auto_submit"))

    def reason_length_limits(self, field_text: str | None = None) -> tuple[int, int] | None:
        """从理由风格文件里读取字段对应的长度硬约束。"""
        if not self.reason_style_text:
            return None
        normalized_field = _normalize_inline_text(field_text or "")
        if _looks_like_discard_reason_field(normalized_field):
            limits = _extract_reason_max_limit(self.reason_style_text, ("废弃原因", "废弃理由", "废弃说明"))
            if limits:
                return limits
        if any(word in normalized_field for word in ("总体备注", "总体判断", "备注")):
            limits = _extract_reason_length_limit(self.reason_style_text, ("总体备注",))
            if limits:
                return limits
        if any(
            word in normalized_field
            for word in (
                "单个维度",
                "维度理由",
                "布局与信息层级",
                "布局主次",
                "色彩与排版",
                "配色",
                "图像",
                "图标",
                "素材质量",
                "一致性",
                "细节精致",
            )
        ):
            limits = _extract_reason_length_limit(self.reason_style_text, ("单个维度理由", "维度理由"))
            if limits:
                return limits
        return _extract_reason_length_limit(
            self.reason_style_text,
            ("总体备注", "单个维度理由", "维度理由"),
        ) or _extract_any_length_limit(self.reason_style_text)

    def reason_discouraged_terms(self) -> tuple[str, ...]:
        """读取风格文件“尽量少用/禁用词/禁止写法”部分，作为理由填写前的硬拦截词。"""
        sections = [
            _markdown_section(self.reason_style_text, "尽量少用"),
            _markdown_section(self.reason_style_text, "禁用词硬约束"),
            _markdown_section(self.reason_style_text, "禁止写法"),
        ]
        text = "\n".join(section for section in sections if section)
        terms = [term.strip() for term in re.findall(r"[“\"]([^”\"]+)[”\"]", text)]
        return tuple(dict.fromkeys(term for term in terms if term))

    def manual_forbidden_reason_terms(self) -> tuple[str, ...]:
        """把手册里可机械判断的硬规则转成填写前拦截词。"""
        manual = self.effective_rules_text()
        terms: list[str] = []
        if "不考虑功能交互" in manual or "不考虑功能完整性" in manual:
            terms.extend(
                [
                    "功能",
                    "交互",
                    "功能交互",
                    "功能完整",
                    "交互体验",
                    "功能体验",
                    "功能可用",
                    "可用性",
                    "操作流畅",
                    "流程顺畅",
                ]
            )
        if "脱离截图臆测功能" in manual:
            terms.extend(["功能是否可用", "功能实现", "点击后", "使用起来"])
        return tuple(dict.fromkeys(terms))

    def effective_rules_text(self) -> str:
        """兼容旧 manual 字段；新配置优先使用 LLM 拆出的 rules 文件。"""
        return self.rules_text or self.manual_text

    def to_prompt_text(self) -> str:
        """把流程配置压缩成给 LLM 的操作路线。"""
        lines = [
            f"配置文件: {self.path}",
            f"任务类型: {self.task_type}",
            "硬约束: YAML 只规定做题步骤和字段顺序；具体如何评分、选择结论、填写理由，必须严格遵守外部标注手册、理由风格文件和当前页面证据。",
        ]

        source_manual = str(self.data.get("source_manual") or "")
        if source_manual:
            lines.append(f"外部原始手册: {source_manual}")
            if self.source_manual_text:
                lines.append("原始手册摘要（仅作溯源，实际执行优先看规则文件）:")
                lines.append(_clip(self.source_manual_text, 1800))

        rules = str(self.data.get("rules") or self.data.get("manual") or "")
        if rules:
            lines.append(f"规则文件（硬约束）: {rules}")
            if self.effective_rules_text():
                lines.append("规则硬约束内容:")
                lines.append(_clip(self.effective_rules_text(), 5000))
            else:
                lines.append("规则状态: 已预留位置，等待从外部手册生成。")

        reason_style = str(self.data.get("reason_style") or "")
        if reason_style:
            lines.append(f"理由风格文件（硬约束）: {reason_style}")
            if self.reason_style_text:
                lines.append("理由风格硬约束:")
                lines.append(_clip(self.reason_style_text, 2500))
            else:
                lines.append("理由风格状态: 已预留位置，等待补充。")

        personal_reason_style = str(self.data.get("personal_reason_style") or "")
        if personal_reason_style:
            lines.append(f"个人理由风格画像: {personal_reason_style}")
            if self.personal_reason_style_text and "尚未导入历史理由样本" not in self.personal_reason_style_text:
                lines.append("个人表达习惯（必须在不违反手册和理由风格硬约束的前提下模仿）:")
                lines.append(_clip(self.personal_reason_style_text, 2500))
            else:
                lines.append("个人理由风格画像状态: 已预留位置；导入历史理由后会自动生成。")

        learned_patterns = str(self.data.get("learned_patterns") or "")
        if learned_patterns:
            lines.append(f"用户纠偏经验: {learned_patterns}")
            if self.learned_patterns_text:
                lines.append("用户纠偏经验（可复用观察重点，不覆盖官方规则）:")
                lines.append(_clip(self.learned_patterns_text, 2500))
            else:
                lines.append("用户纠偏经验状态: 暂无已保存经验。")

        steps = self.data.get("steps") or []
        if steps:
            lines.append("必须按顺序执行的做题步骤:")
            for index, step in enumerate(steps, start=1):
                if not isinstance(step, dict):
                    lines.append(f"{index}. {step}")
                    continue
                pieces = [
                    f"{index}. {step.get('name') or step.get('id') or '未命名步骤'}",
                    f"action={step.get('action')}",
                ]
                for key in ("label", "tool", "target", "reason_field"):
                    if step.get(key):
                        pieces.append(f"{key}={step.get(key)}")
                if step.get("required_before_answer"):
                    pieces.append("required_before_answer=true")
                if step.get("fields"):
                    pieces.append("fields=" + json.dumps(step.get("fields"), ensure_ascii=False))
                if step.get("dimensions"):
                    pieces.append("dimensions=" + json.dumps(step.get("dimensions"), ensure_ascii=False))
                if step.get("options"):
                    pieces.append("options=" + json.dumps(step.get("options"), ensure_ascii=False))
                if step.get("instruction"):
                    pieces.append(f"instruction={step.get('instruction')}")
                lines.append("；".join(str(piece) for piece in pieces if piece))

        submit = self.data.get("submit") or {}
        if isinstance(submit, dict):
            allow_submit = submit.get("allow_auto_submit")
            if allow_submit is not None:
                lines.append(f"提交策略: allow_auto_submit={bool(allow_submit)}")
            if submit.get("instruction"):
                lines.append(f"提交说明: {submit.get('instruction')}")
        return "\n".join(lines)


class WorkflowSpecStore:
    """自动发现并加载匹配当前 URL 的人工流程 YAML。"""

    def __init__(self, root: str | Path = "workflows") -> None:
        self.root = Path(root)

    def load_for_url(self, url: str) -> WorkflowSpec | None:
        if not self.root.exists():
            return None

        candidates: list[tuple[int, WorkflowSpec]] = []
        for path in sorted([*self.root.glob("*.yaml"), *self.root.glob("*.yml")]):
            if ".generated." in path.name:
                continue
            spec = self._load_file(path)
            score = _match_score(spec.data.get("match"), url)
            if score > 0:
                candidates.append((score, spec))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def _load_file(self, path: Path) -> WorkflowSpec:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"流程配置必须是 YAML 对象: {path}")

        manual_path, manual_text = self._load_relative_text(path, data.get("manual"))
        source_manual_path, source_manual_text = self._load_relative_text(path, data.get("source_manual"))
        rules_path, rules_text = self._load_relative_text(path, data.get("rules"))
        reason_style_path, reason_style_text = self._load_relative_text(path, data.get("reason_style"))
        personal_reason_style_path, personal_reason_style_text = self._load_relative_text(
            path,
            data.get("personal_reason_style"),
        )
        learned_patterns_path, learned_patterns_text = self._load_relative_text(path, data.get("learned_patterns"))

        return WorkflowSpec(
            path=path.resolve(),
            data=data,
            manual_path=manual_path,
            manual_text=manual_text,
            source_manual_path=source_manual_path,
            source_manual_text=source_manual_text,
            rules_path=rules_path,
            rules_text=rules_text,
            reason_style_path=reason_style_path,
            reason_style_text=reason_style_text,
            personal_reason_style_path=personal_reason_style_path,
            personal_reason_style_text=personal_reason_style_text,
            learned_patterns_path=learned_patterns_path,
            learned_patterns_text=learned_patterns_text,
        )

    @staticmethod
    def _load_relative_text(path: Path, value: Any) -> tuple[Path | None, str]:
        if not value:
            return None, ""
        target_path = (path.parent / str(value)).resolve()
        if not target_path.exists():
            target_path = (Path.cwd() / str(value)).resolve()
        if target_path.exists():
            return target_path, target_path.read_text(encoding="utf-8")
        return target_path, ""


def _match_score(match: Any, url: str) -> int:
    if not isinstance(match, dict):
        return 0

    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    checks = [
        ("domains", parsed.netloc),
        ("template_ids", _first(query.get("templateID"))),
        ("template_types", _first(query.get("templateType"))),
        ("orgs", _first(query.get("org"))),
    ]

    score = 0
    for key, value in checks:
        expected = match.get(key)
        if expected is None:
            continue
        values = [str(item) for item in expected] if isinstance(expected, list) else [str(expected)]
        if str(value) not in values:
            return 0
        score += 1
    return score


def _first(values: list[str] | None) -> str:
    return values[0] if values else ""


def _normalize_inline_text(value: str) -> str:
    return re.sub(r"\s+", "", value).lower()


def _looks_like_discard_reason_field(normalized_field: str) -> bool:
    return "废弃" in normalized_field and any(
        word in normalized_field
        for word in ("原因", "理由", "说明", "备注", "textarea")
    )


def _extract_reason_length_limit(text: str, labels: tuple[str, ...]) -> tuple[int, int] | None:
    for label in labels:
        pattern = (
            rf"{re.escape(label)}[^：:\n]*[：:]\s*"
            r"(\d+)\s*[-~—–至到]\s*(\d+)\s*(?:个)?\s*(?:非空)?(?:字符|字)"
        )
        match = re.search(pattern, text)
        if match:
            return _normalize_limits(match.group(1), match.group(2))
    return None


def _extract_reason_max_limit(text: str, labels: tuple[str, ...]) -> tuple[int, int] | None:
    for label in labels:
        pattern = rf"{re.escape(label)}[^：:\n]*[：:]\s*(\d+)\s*(?:个)?\s*(?:非空)?(?:字符|字)?以内"
        match = re.search(pattern, text)
        if match:
            return 1, int(match.group(1))
    return None


def _extract_any_length_limit(text: str) -> tuple[int, int] | None:
    match = re.search(
        r"(\d+)\s*[-~—–至到]\s*(\d+)\s*(?:个)?\s*(?:非空)?(?:字符|字)",
        text,
    )
    if not match:
        return None
    return _normalize_limits(match.group(1), match.group(2))


def _normalize_limits(lower_text: str, upper_text: str) -> tuple[int, int]:
    lower, upper = int(lower_text), int(upper_text)
    if lower > upper:
        lower, upper = upper, lower
    return lower, upper


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n...（手册内容较长，已截断）"


def _markdown_section(text: str, heading: str) -> str:
    if not text:
        return ""
    match = re.search(rf"^##\s*{re.escape(heading)}\s*$", text, flags=re.MULTILINE)
    if not match:
        return ""
    start = match.end()
    next_heading = re.search(r"^##\s+", text[start:], flags=re.MULTILINE)
    end = start + next_heading.start() if next_heading else len(text)
    return text[start:end]
