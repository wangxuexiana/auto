from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .models import CorrectionRecord, CorrectionRequest


class CorrectionStore:
    """把人工纠偏保存成 jsonl，并把可复用经验追加到队列 learned_patterns。"""

    def __init__(
        self,
        *,
        root: str | Path = "memory/corrections",
        manuals_root: str | Path = "manuals",
    ) -> None:
        self.root = Path(root)
        self.manuals_root = Path(manuals_root)

    def save(self, request: CorrectionRequest) -> CorrectionRecord:
        created_at = datetime.now(timezone.utc)
        record_id = uuid.uuid4().hex
        learned_rule = request.learned_rule.strip() or request.feedback.strip()
        jsonl_path = self.root / f"{request.task_type}.jsonl"
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        learned_patterns_path: Path | None = None
        if request.scope == "reusable":
            learned_patterns_path = self.manuals_root / request.task_type / "learned_patterns.md"
            self._append_learned_pattern(
                learned_patterns_path,
                created_at=created_at,
                feedback=request.feedback,
                learned_rule=learned_rule,
            )

        payload = {
            "id": record_id,
            "created_at": created_at.isoformat(),
            "task_type": request.task_type,
            "feedback": request.feedback,
            "original_answer": request.original_answer,
            "revised_answer": request.revised_answer,
            "learned_rule": learned_rule,
            "scope": request.scope,
            "learned_patterns_path": str(learned_patterns_path) if learned_patterns_path else None,
            "applied_to_run_id": None,
            "apply_result": None,
        }
        with jsonl_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

        return CorrectionRecord(
            id=record_id,
            created_at=created_at,
            task_type=request.task_type,
            feedback=request.feedback,
            original_answer=request.original_answer,
            revised_answer=request.revised_answer,
            learned_rule=learned_rule,
            scope=request.scope,
            jsonl_path=str(jsonl_path),
            learned_patterns_path=str(learned_patterns_path) if learned_patterns_path else None,
            applied_to_run_id=None,
            apply_result=None,
        )

    @staticmethod
    def _append_learned_pattern(
        path: Path,
        *,
        created_at: datetime,
        feedback: str,
        learned_rule: str,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(
                "# 用户纠偏经验\n\n"
                "这个文件记录人工复核后确认可复用的判断经验。它只补充观察重点和常见误判，不覆盖官方标注规则。\n\n"
                "## 当前经验\n\n",
                encoding="utf-8",
            )
        entry = (
            f"\n- {learned_rule.strip()}\n"
            f"  - 来源纠偏：{feedback.strip()}\n"
            f"  - 记录时间：{created_at.astimezone().strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        with path.open("a", encoding="utf-8") as file:
            file.write(entry)
