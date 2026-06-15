from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from browse_agent.config import AgentConfig
from browse_agent.llm import OpenAICompatibleChatClient


DEFAULT_OUTPUT = Path("manuals/coding_aesthetic_pairwise_singleimage/personal_reason_style.md")
COMMON_COLUMNS = (
    "reason",
    "reasons",
    "理由",
    "总体备注",
    "备注",
    "维度理由",
    "dimension_reason",
    "comment",
    "comments",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从你的历史标注理由中生成个人理由风格画像。"
    )
    parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        help="历史理由样本文件，支持 txt/md/csv/jsonl/docx；可一次传多个文件。",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="生成的个人风格画像 Markdown。")
    parser.add_argument("--column", help="CSV/JSONL 中存放理由文本的列名或字段名。")
    parser.add_argument("--max-samples", type=int, default=200, help="最多读取多少条理由样本。")
    parser.add_argument("--max-chars", type=int, default=12000, help="发送给 LLM 的样本文本最大字符数。")
    parser.add_argument("--dry-run", action="store_true", help="只打印生成结果，不写入文件。")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    input_paths = [Path(item) for item in args.input]
    samples = load_reason_samples(
        input_paths,
        column=args.column,
        max_samples=args.max_samples,
        max_chars=args.max_chars,
    )
    if len(samples) < 5:
        print(f"可用理由样本太少：{len(samples)} 条。建议至少准备 20 条以上。")
        return 2

    config = AgentConfig.from_env(max_tokens=1800, temperature=0.2, use_vision=False)
    client = OpenAICompatibleChatClient(
        api_key=config.api_key,
        base_url=config.base_url,
        model_id=config.model_id,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    profile = generate_style_profile(client, samples)
    output_text = render_profile(profile, input_paths=input_paths, sample_count=len(samples))

    if args.dry_run:
        print(output_text)
        return 0

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(output_text, encoding="utf-8")
    print(f"已生成个人理由风格画像: {output_path}")
    print("主流程会通过 workflows/*.yaml 自动加载这个文件，不需要额外启动参数。")
    return 0


def load_reason_samples(
    paths: list[Path],
    *,
    column: str | None,
    max_samples: int,
    max_chars: int,
) -> list[str]:
    samples: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)

        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            raw_samples = _load_text_lines(path)
        elif suffix == ".csv":
            raw_samples = _load_csv(path, column=column)
        elif suffix == ".jsonl":
            raw_samples = _load_jsonl(path, column=column)
        elif suffix == ".docx":
            raw_samples = _load_docx(path)
        else:
            raise ValueError(f"暂不支持的样本格式: {path.suffix}")

        for sample in raw_samples:
            normalized = _normalize_reason(sample)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            samples.append(normalized)
            total_chars += len(normalized)
            if len(samples) >= max_samples or total_chars >= max_chars:
                return samples
    return samples


def _load_text_lines(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [line for line in lines if line.strip() and not line.strip().startswith("#")]


def _load_csv(path: Path, *, column: str | None) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            return []
        target = column or _first_existing(reader.fieldnames, COMMON_COLUMNS)
        rows = list(reader)
    if target:
        return [str(row.get(target) or "") for row in rows]
    return [
        str(value)
        for row in rows
        for value in row.values()
        if value
    ]


def _load_jsonl(path: Path, *, column: str | None) -> list[str]:
    samples: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            continue
        target = column or _first_existing(record.keys(), COMMON_COLUMNS)
        if target:
            samples.append(str(record.get(target) or ""))
    return samples


def _load_docx(path: Path) -> list[str]:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ET.fromstring(xml)
    samples: list[str] = []
    for paragraph in root.findall(".//w:p", ns):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", ns)).strip()
        if text:
            samples.append(text)
    return samples


def _first_existing(keys: Any, candidates: tuple[str, ...]) -> str | None:
    key_set = {str(key) for key in keys}
    for candidate in candidates:
        if candidate in key_set:
            return candidate
    return None


def _normalize_reason(text: str) -> str:
    text = re.sub(r"^\s*(?:[-*]|[0-9]+[.)、])\s*", "", str(text).strip())
    text = re.sub(r"\s+", " ", text)
    if len(text) < 6:
        return ""
    return text


def generate_style_profile(client: OpenAICompatibleChatClient, samples: list[str]) -> str:
    sample_block = "\n".join(f"{index}. {sample}" for index, sample in enumerate(samples, start=1))
    messages = [
        {
            "role": "system",
            "content": (
                "你是数据标注理由写作风格分析器。你只总结写作习惯，不判断标注对错，"
                "也不要复刻任何一条原始样本。"
            ),
        },
        {
            "role": "user",
            "content": f"""
请根据下面这些历史标注理由，总结“这个标注员”的理由写作风格画像。

要求：
- 输出 Markdown。
- 不要生成新的标注答案。
- 不要复制原句，只总结表达习惯。
- 不要修改外部标注手册、基础理由风格文件里的硬约束。
- 这些样本可能来自不同标注队列，只总结语气、句式、取证方式和详略习惯，不要把具体任务规则迁移到其他队列。
- 如果样本里有明显违规的长句、套话或离题表达，请归到“不要模仿”。
- 风格画像要能指导 LLM 写出更像这个人的短理由。

请严格使用以下结构：

# 个人理由风格画像

## 核心口吻
- ...

## 常用表达习惯
- ...

## 常用句式
- 胜负明显时：...
- 基本相当时：...
- 某个维度理由：...

## 常用具体依据
- ...

## 不要模仿
- ...

## 生成时约束
- 在不违反标注手册和理由风格硬约束的前提下，优先模仿上述口吻。
- 不要直接复用历史理由原句。
- 如果当前队列的标注手册与样本任务不同，只迁移语气、详略和句式，不迁移样本里的具体判分维度。

历史理由样本：
{sample_block}
""".strip(),
        },
    ]
    return client.complete(messages).text.strip()


def render_profile(profile: str, *, input_paths: list[Path], sample_count: int) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sources = "\n".join(f"- {path}" for path in input_paths)
    header = (
        "<!--\n"
        "此文件由 tools/build_reason_style_profile.py 自动生成。\n"
        f"样本来源:\n{sources}\n"
        f"样本数量: {sample_count}\n"
        f"生成时间: {generated_at}\n"
        "只控制个人表达习惯，不覆盖标注手册和基础理由风格硬约束。\n"
        "-->\n\n"
    )
    return header + profile.strip() + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
