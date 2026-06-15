from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from browse_agent.config import AgentConfig
from browse_agent.llm import OpenAICompatibleChatClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从外部标注手册生成规则文件、理由风格文件和队列流程 YAML。"
    )
    parser.add_argument("--input", required=True, help="外部标注手册文件，支持 md/txt/docx。")
    parser.add_argument("--task-type", required=True, help="任务类型 ID，例如 coding_aesthetic_pairwise_singleimage。")
    parser.add_argument("--domain", action="append", default=[], help="匹配域名，可重复传入。")
    parser.add_argument("--template-id", action="append", default=[], help="匹配 templateID，可重复传入。")
    parser.add_argument("--template-type", action="append", default=[], help="匹配 templateType，可重复传入。")
    parser.add_argument("--org", action="append", default=[], help="匹配 org，可重复传入。")
    parser.add_argument("--manual-dir", default="manuals/generated", help="生成 Markdown 资产的根目录。")
    parser.add_argument("--workflow-dir", default="workflows", help="生成 workflow YAML 的目录。")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的生成文件。")
    parser.add_argument("--dry-run", action="store_true", help="只打印生成内容，不写入文件。")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source_path = Path(args.input)
    source_text = load_manual_text(source_path)
    if len(source_text.strip()) < 200:
        print("外部手册内容太少，无法稳定生成规则文件。")
        return 2

    config = AgentConfig.from_env(max_tokens=2600, temperature=0.1, use_vision=False)
    client = OpenAICompatibleChatClient(
        api_key=config.api_key,
        base_url=config.base_url,
        model_id=config.model_id,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )

    task_type = normalize_task_type(args.task_type)
    generated_root = Path(args.manual_dir) / task_type
    paths = {
        "source_manual": generated_root / "source_manual.md",
        "rules": generated_root / "rules.md",
        "reason_style": generated_root / "reason_style.md",
        "workflow": Path(args.workflow_dir) / f"{task_type}.generated.yaml",
    }
    if not args.overwrite and any(path.exists() for path in paths.values()):
        existing = "\n".join(str(path) for path in paths.values() if path.exists())
        print("以下文件已存在；如需覆盖请加 --overwrite：")
        print(existing)
        return 3

    rules = generate_rules(client, task_type=task_type, source_text=source_text)
    reason_style = generate_reason_style(client, task_type=task_type, source_text=source_text)
    workflow = build_workflow_yaml(
        task_type=task_type,
        source_manual=paths["source_manual"],
        rules=paths["rules"],
        reason_style=paths["reason_style"],
        domains=args.domain,
        template_ids=args.template_id,
        template_types=args.template_type,
        orgs=args.org,
    )
    source_manual = render_source_manual(source_text, source_path=source_path)

    if args.dry_run:
        print("# source_manual.md\n")
        print(source_manual)
        print("\n# rules.md\n")
        print(rules)
        print("\n# reason_style.md\n")
        print(reason_style)
        print("\n# workflow.yaml\n")
        print(workflow)
        return 0

    generated_root.mkdir(parents=True, exist_ok=True)
    paths["workflow"].parent.mkdir(parents=True, exist_ok=True)
    paths["source_manual"].write_text(source_manual, encoding="utf-8")
    paths["rules"].write_text(rules, encoding="utf-8")
    paths["reason_style"].write_text(reason_style, encoding="utf-8")
    paths["workflow"].write_text(workflow, encoding="utf-8")

    print("已生成外部手册资产：")
    for name, path in paths.items():
        print(f"- {name}: {path}")
    print("检查生成内容后，可把 workflow YAML 的匹配条件补全或改名为正式队列配置。")
    return 0


def load_manual_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8-sig")
    if suffix == ".docx":
        return "\n".join(_load_docx_paragraphs(path))
    raise ValueError(f"暂不支持的手册格式: {path.suffix}")


def _load_docx_paragraphs(path: Path) -> list[str]:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ET.fromstring(xml)
    paragraphs: list[str] = []
    for paragraph in root.findall(".//w:p", ns):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", ns)).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def generate_rules(client: OpenAICompatibleChatClient, *, task_type: str, source_text: str) -> str:
    prompt = f"""
请把下面的外部标注手册提炼成“规则文件 rules.md”。

任务类型：{task_type}

要求：
- 输出 Markdown，不要包裹代码块。
- 只写可执行的标注规则，不写网页操作步骤。
- 保留硬性规则、废弃/无效规则、选项含义、评分/比较维度、常见依据、禁止事项和高频易错点。
- 如果原手册里有“不得 AI 自动打分”这类权限/作业管理要求，不要写进规则文件。
- 规则要能直接给 LLM 作为硬约束使用。
- “常见依据”只能作为判断方向，必须注明不能直接照抄到原因字段，原因必须结合当前截图具体细节改写。
- 理由填写规则必须区分“选项结论”和“原因字段”：原因字段只写可见依据，不写最终选择，不要要求“先指出胜出方/平局判断”。

请使用以下结构：

# {task_type} 标注规则

## 任务目标

## 标注流程

## 废弃/无效规则

## 选项含义

## 判断维度

## 常见判断依据

## 理由填写规则

## 禁止事项

## 高频易错点

外部手册：
{clip_source(source_text)}
""".strip()
    return with_generated_header(client.complete([{"role": "user", "content": prompt}]).text)


def generate_reason_style(client: OpenAICompatibleChatClient, *, task_type: str, source_text: str) -> str:
    prompt = f"""
请根据下面的外部标注手册生成“理由风格文件 reason_style.md”。

任务类型：{task_type}

要求：
- 输出 Markdown，不要包裹代码块。
- 这个文件只控制原因/理由怎么写，不写判分规则。
- 提炼长度要求、口吻要求、禁用词、禁止写法和示例。
- 如果手册没有明确长度，给出保守默认：总体备注 20-25 个非空字符，单个维度理由 20-25 个非空字符。
- 原因字段只写原因和可见依据，不写最终选择或结论。
- 禁止“这题相当”“我选 A/B”“我偏 A/B”“A 更美/B 更美”“基本相当”等结论表达出现在原因字段。
- 手册里的常见依据只能作为判断方向，原因必须改写成当前截图中的具体可见细节，不要直接照抄。

请使用以下结构：

# 理由填写风格

## 总体风格

## 长度硬约束

## 禁用词硬约束

## 禁止写法

## 示例

外部手册：
{clip_source(source_text)}
""".strip()
    return with_generated_header(client.complete([{"role": "user", "content": prompt}]).text)


def build_workflow_yaml(
    *,
    task_type: str,
    source_manual: Path,
    rules: Path,
    reason_style: Path,
    domains: list[str],
    template_ids: list[str],
    template_types: list[str],
    orgs: list[str],
) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# Generated by tools/generate_manual_assets.py at {generated_at}",
        f"task_type: {task_type}",
        "",
        "match:",
    ]
    match_lines: list[str] = []
    match_lines.extend(_yaml_list("domains", domains, indent=2))
    match_lines.extend(_yaml_list("template_ids", template_ids, indent=2))
    match_lines.extend(_yaml_list("template_types", template_types, indent=2))
    match_lines.extend(_yaml_list("orgs", orgs, indent=2))
    if not match_lines:
        match_lines.append("  # TODO: 补充 domains/template_ids/template_types/orgs 后主流程才能自动匹配此队列。")
    lines.extend(match_lines)
    lines.extend(
        [
            "",
            f"source_manual: {source_manual.as_posix()}",
            f"rules: {rules.as_posix()}",
            f"reason_style: {reason_style.as_posix()}",
            f"personal_reason_style: manuals/{task_type}/personal_reason_style.md",
            "",
            "steps:",
            "  - id: read_prompt",
            "    name: 阅读并确认 Prompt",
            "    action: confirm_prompt_if_needed",
            "    instruction: 如果页面要求阅读 Prompt，先展开/阅读并确认；如果运行记忆已确认，不要重复点击。",
            "",
            "  - id: inspect_artifacts",
            "    name: 查看产物证据",
            "    action: inspect_artifacts",
            "    required_before_answer: true",
            "    instruction: 在选择结论或填写理由前，先查看页面提供的预览、链接、对比、详情或运行结果等真实产物证据。",
            "",
            "  - id: fill_required_fields",
            "    name: 按规则文件填写所有必填项",
            "    action: fill_fields_with_rules",
            "    instruction: 根据规则文件和当前证据选择选项、填写原因；原因必须严格遵守理由风格文件。",
            "",
            "  - id: finish",
            "    name: 停止并等待人工复核",
            "    action: finish_for_human_review",
            "    instruction: 字段填写完成后默认不要提交，使用 Finish 说明等待人工复核。",
            "",
            "submit:",
            "  allow_auto_submit: false",
            "  instruction: 默认禁止点击“提交”或“继续下一题”；由人工复核后手动提交。",
        ]
    )
    return "\n".join(lines) + "\n"


def render_source_manual(source_text: str, *, source_path: Path) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        "<!--\n"
        "此文件由 tools/generate_manual_assets.py 从外部手册转存。\n"
        f"来源: {source_path}\n"
        f"生成时间: {generated_at}\n"
        "请不要在这里手工写运行规则；规则请写入 rules.md，理由风格请写入 reason_style.md。\n"
        "-->\n\n"
        + source_text.strip()
        + "\n"
    )


def _yaml_list(key: str, values: list[str], *, indent: int = 0) -> list[str]:
    if not values:
        return []
    prefix = " " * indent
    item_prefix = " " * (indent + 2)
    lines = [f"{prefix}{key}:"]
    lines.extend(f"{item_prefix}- {value!r}" for value in values)
    return lines


def clip_source(text: str, limit: int = 14000) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n\n...（原始手册较长，已截断）"


def with_generated_header(text: str) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    text = strip_fence(text).strip()
    return (
        "<!--\n"
        "此文件由 tools/generate_manual_assets.py 基于外部标注手册生成。\n"
        f"生成时间: {generated_at}\n"
        "请人工复核后再用于正式队列。\n"
        "-->\n\n"
        + text
        + "\n"
    )


def strip_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:markdown|md|yaml|yml)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped


def normalize_task_type(value: str) -> str:
    normalized = re.sub(r"[^0-9A-Za-z_\-]+", "_", value.strip())
    normalized = normalized.strip("_-")
    if not normalized:
        raise ValueError("task_type 不能为空")
    return normalized


if __name__ == "__main__":
    raise SystemExit(main())
