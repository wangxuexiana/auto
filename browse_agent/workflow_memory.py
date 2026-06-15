from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


@dataclass
class WorkflowMemory:
    """同一标注队列的页面操作记忆，只保存流程和稳定控件，不保存具体题目的答案。"""

    path: Path
    data: dict[str, Any]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = _now()
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add_hint(self, hint: str) -> None:
        _add_unique(self.data.setdefault("hints", []), hint, limit=24)

    def add_stable_action(self, purpose: str, tool: str, args: dict[str, Any]) -> None:
        actions = self.data.setdefault("stable_actions", [])
        record = {"purpose": purpose, "tool": tool, "args": args}
        key = json.dumps(record, ensure_ascii=False, sort_keys=True)
        existing = {
            json.dumps(item, ensure_ascii=False, sort_keys=True)
            for item in actions
            if isinstance(item, dict)
        }
        if key not in existing:
            actions.append(record)
        del actions[24:]

    def add_avoid(self, avoid: str) -> None:
        _add_unique(self.data.setdefault("avoid", []), avoid, limit=20)

    def to_prompt_text(self) -> str:
        hints = self.data.get("hints") or []
        actions = self.data.get("stable_actions") or []
        avoid = self.data.get("avoid") or []
        if not hints and not actions and not avoid:
            return ""

        lines = [
            f"队列键: {self.data.get('queue_key', '')}",
            "这些是之前同队列页面已经验证过的流程记忆，优先参考它们，避免重新摸索页面结构。",
            "证据检查要求: 如果页面提供预览、网站链接、并排对比、视频播放、详情页或运行结果等入口，先 inspect_artifacts 查看真实产物，再填写结论/评分/理由。",
            "逐项比较要求: 对 A/B pairwise 任务，查看证据后先用 record_visual_comparison 逐项记录布局、色彩、素材、细节四个维度差异，再判断这些差异是否足以影响整体美观结论；逐项比较不代表必须强行分胜负。",
            "理由表达风格: 写得像人工复核意见，短句、自然、具体；允许使用标点，但标点种类只能是逗号，句末不要加句号；少用“整体美观度/视觉冲击力/信息层级较弱”等模板词，多写“更抓眼/重点更清楚/有点挤/页面有点平”等直接观感。",
            "理由内容要求: 可以复用控件 selector，但不能复用上一题文字；每题都按当前截图重新判断和改写。",
        ]
        if hints:
            lines.append("流程要点:")
            lines.extend(f"- {hint}" for hint in hints[:12])
        if actions:
            lines.append("稳定工具用法:")
            for item in actions[:12]:
                args = json.dumps(item.get("args", {}), ensure_ascii=False)
                lines.append(f"- {item.get('purpose')}: {item.get('tool')} {args}")
        if avoid:
            lines.append("已知应避免:")
            lines.extend(f"- {item}" for item in avoid[:8])
        return "\n".join(lines)


class WorkflowMemoryStore:
    """按 URL 中的 templateID/templateType 维护队列级流程记忆。"""

    def __init__(self, root: str | Path = "memory/workflows") -> None:
        self.root = Path(root)

    def key_for_url(self, url: str) -> str:
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        template_id = _first(query.get("templateID"))
        template_type = _first(query.get("templateType"))
        org = _first(query.get("org"))
        if template_id:
            pieces = [parsed.netloc, f"template-{template_id}"]
            if template_type:
                pieces.append(f"type-{template_type}")
            if org:
                pieces.append(_slug(org))
            return "__".join(_slug(piece) for piece in pieces if piece)

        path = re.sub(r"/task-v2/[^/]+", "/task-v2/{task}", parsed.path)
        return _slug(f"{parsed.netloc}{path}") or "default"

    def path_for_url(self, url: str) -> Path:
        return self.root / f"{self.key_for_url(url)}.json"

    def load(self, url: str) -> WorkflowMemory:
        path = self.path_for_url(url)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            data = {
                "queue_key": self.key_for_url(url),
                "source_url": url,
                "created_at": _now(),
                "updated_at": _now(),
                "hints": [],
                "stable_actions": [],
                "avoid": [],
            }
        return WorkflowMemory(path=path, data=data)

    def reset(self, url: str) -> None:
        path = self.path_for_url(url)
        if path.exists():
            path.unlink()

    def learn_from_trace(self, url: str, trace_path: str | Path) -> WorkflowMemory:
        memory = self.load(url)
        trace = Path(trace_path)
        if not trace.exists():
            return memory

        for line in trace.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            action = record.get("action")
            tool_result = str(record.get("tool_result") or "")
            if isinstance(action, dict) and tool_result:
                self.learn_from_step(memory, action, tool_result, save=False)
        memory.save()
        return memory

    def learn_from_step(
        self,
        memory: WorkflowMemory,
        action: dict[str, Any],
        tool_result: str,
        *,
        save: bool = True,
    ) -> None:
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        tool = str(action.get("tool") or "")
        text = str(args.get("text") or "")
        selector = str(args.get("selector") or "")
        label = str(args.get("label") or "")
        normalized_text = _normalize(text or selector or label)
        is_error = tool_result.startswith("工具错误")

        if "已阻止自动提交" in tool_result:
            memory.add_avoid("默认不要点击“提交/继续下一题”；填写完成后 Finish，等待人工复核。")
        if "已阻止直接标注" in tool_result:
            memory.add_hint("本队列填写判断前必须先检查页面提供的产物/证据入口；不要只看缩略图或外层标注页。")
            memory.add_stable_action("查看当前题产物/证据入口", "inspect_artifacts", {})
        if "已阻止直接判断/填写理由" in tool_result:
            memory.add_hint("查看证据后必须先逐项比较 A/B 的布局、色彩、素材、细节，再填写总体判断和理由。")
            memory.add_stable_action(
                "记录 A/B 四维度逐项比较",
                "record_visual_comparison",
                {
                    "page_purpose": "<按当前题截图判断页面用途>",
                    "layout": "<比较 A/B 布局与信息层级的具体差异>",
                    "color_typography": "<比较 A/B 色彩与排版的具体差异>",
                    "image_material": "<比较 A/B 图像图标素材的具体差异>",
                    "consistency_detail": "<比较 A/B 一致性与细节的具体差异>",
                    "same_decision_check": "<结论检查：说明差异是否足以影响整体判断，不足时可选基本相当>",
                },
            )
        if is_error:
            if "请选择页面用途" in text or "ant-select-selection-placeholder" in selector:
                memory.add_avoid("不要直接 click_text/click 占位文字“请选择页面用途”，Ant Select 会被内部 input 拦截。")
            if save:
                memory.save()
            return

        if "我已阅读prompt" in normalized_text:
            memory.add_hint("进入题目后阅读确认只需要点击一次“我已阅读 Prompt”；后续残留提示不要重复点击。")
            memory.add_stable_action("确认已阅读 Prompt", tool, dict(args))

        if tool in {"inspect_artifacts", "open_model_compare"}:
            memory.add_hint("本队列在写任何判断/理由前，先打开产物/证据入口查看真实内容，再回到表单填写。")
            memory.add_stable_action("查看当前题产物/证据入口", "inspect_artifacts", {})

        if tool == "record_visual_comparison":
            memory.add_hint("本队列打开证据后先逐项比较四个视觉维度，再判断差异是否足以影响整体结论；不要漏看细节，也不要强行分胜负。")

        if selector == "#rc_select_0":
            memory.add_hint("Step 1.5 页面用途是 Ant Select；通用 label 工具失败时，可点击 #rc_select_0 打开下拉。")
            memory.add_stable_action("打开 Step 1.5 页面用途下拉", "click", {"selector": "#rc_select_0"})

        if tool == "open_field_by_label" and "页面用途" in label:
            memory.add_stable_action("打开 Step 1.5 页面用途下拉", tool, dict(args))

        if tool == "select_option_by_text":
            memory.add_hint("页面用途下拉打开后，用 select_option_by_text 选择当前题最符合的用途；不要把上一题选项当固定答案。")

        if tool == "choose_radio_by_label":
            safe_args = dict(args)
            if "option" in safe_args:
                safe_args["option"] = "<按当前题判断选择 A 更美/基本相当/B 更美>"
            memory.add_stable_action(f"选择选项组：{label}", tool, safe_args)

        if tool in {"fill", "fill_field_by_label"}:
            purpose = _purpose_for_fill(selector, label)
            if purpose:
                safe_args = dict(args)
                if "text" in safe_args:
                    safe_args["text"] = "<按当前题截图重新生成理由，不要复用历史文本>"
                memory.add_stable_action(purpose, tool, safe_args)
                memory.add_hint("文本理由字段可直接用已验证 selector/label 填写，内容仍需按当前题截图重新判断。")

        if save:
            memory.save()


def _purpose_for_fill(selector: str, label: str) -> str | None:
    combined = selector + " " + label
    if "总体备注" in combined:
        return "填写 Step 2 总体备注"
    if "布局主次" in combined or "布局" in label:
        return "填写 Step 3 布局与信息层级理由"
    if "配色、字体" in combined or "色彩" in label:
        return "填写 Step 3 色彩与排版理由"
    if "素材完整性" in combined or "素材" in label or "图像" in label:
        return "填写 Step 3 图像、图标与素材质量理由"
    if "一致性" in combined:
        return "填写 Step 3 一致性与细节精致度理由"
    if selector or label:
        return f"填写字段：{label or selector}"
    return None


def _first(values: list[str] | None) -> str:
    return values[0] if values else ""


def _slug(value: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_.-]+", "-", value).strip("-")
    return slug[:120]


def _normalize(value: str) -> str:
    return re.sub(r"\s+", "", value).lower()


def _add_unique(items: list[str], value: str, *, limit: int) -> None:
    if value not in items:
        items.append(value)
    del items[limit:]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
